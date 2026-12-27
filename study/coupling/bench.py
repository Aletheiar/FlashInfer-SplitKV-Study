"""Single-layer paged decode benchmark. Run in a fresh output directory.
CUDA graph replay uses fixed inputs and a fixed plan for each condition.
"""
from pathlib import Path
import itertools, random, statistics, time, csv, json, platform
import torch
import flashinfer as fi

P,H,G,D=16,32,8,128
DT=torch.float16
SYNC=torch.cuda.synchronize
SHAPES={'4-4-4-4':[4]*4,'7-3-3-3':[7,3,3,3],'10-2-2-2':[10,2,2,2],
        '13-1-1-1':[13,1,1,1],'1x1':[1],'1x4':[4],'1x16':[16],
        '1x32':[32],'16x1':[1]*16}
MODES=['off','auto',512,1024,2048,4096,8192]
INNER,ROUNDS=32,21
def inputs(sizes):
    return paged_inputs([x*1024 for x in sizes])

def paged_inputs(lens, shuffle=False, seed=1214):
    """Lengths count tokens. Unused tail slots contain a large finite sentinel."""
    assert min(lens)>0
    pages=[(x+P-1)//P for x in lens]
    ptr=[0]+list(itertools.accumulate(pages))
    last=[(n-1)%P+1 for n in lens]
    order=list(range(sum(pages)))
    if shuffle:
        random.Random(seed).shuffle(order)
    q=torch.randn(len(lens),H,D,device='cuda',dtype=DT)
    logical=torch.randn(sum(pages),2,P,G,D,device='cuda',dtype=DT)
    for end,count in zip(ptr[1:],last):
        if count<P:
            logical[end-1,:,count:]=1000.
    def ids(x):return torch.tensor(x,dtype=torch.int32,device='cuda')
    plan=(ids(ptr),ids(order),ids(last),H,G,D,P)
    kv=logical
    if shuffle:
        kv=torch.empty_like(logical)
        kv.index_copy_(0,plan[1].long(),logical)
    return q,kv,plan

def reference(q,kv,plan):
    """Gather via the page table, truncate the tail, then compute dense FP32 attention."""
    H,G,D,P=plan[3:]
    ans=[]
    for i,(a,b) in enumerate(itertools.pairwise(plan[0].tolist())):
        n=(b-a-1)*P+int(plan[2][i])
        ordered=kv.index_select(0,plan[1][a:b].long())
        k,v=[x.reshape(-1,G,D)[:n].permute(1,0,2).float() for x in ordered.unbind(1)]
        s=torch.bmm(q[i].float().reshape(G,H//G,D),k.transpose(1,2))/D**0.5
        ans.append(torch.bmm(s.softmax(-1),v).reshape(H,D))
    return torch.stack(ans)
def prepare(mode,q,kv,args,ref):
    buf=torch.empty(128*1024**2,dtype=torch.uint8,device='cuda')
    w=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
    kw=dict(q_data_type=DT,kv_data_type=DT,disable_split_kv=mode=='off',
            fixed_split_size=mode//P if isinstance(mode,int) else None)
    w.plan(*args,**kw)
    out=torch.empty_like(q)
    for _ in range(8): w.run(q,kv,out=out)
    SYNC()
    # Wall-clock planning, including device synchronization, for a warmed wrapper.
    plans=[]
    for i in range(13):
        start=time.perf_counter_ns()
        w.plan(*args,**kw)
        SYNC()
        plans.append((time.perf_counter_ns()-start)/1000)
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(INNER): w.run(q,kv,out=out)
    for _ in range(5): graph.replay()
    SYNC()
    diff=(out.float()-ref).abs()
    assert torch.isfinite(out).all() and diff.max().item()<0.002, diff.max()
    # Version-specific diagnostics from PrefillPlanInfo::ToVector() in scheduler.cuh.
    info=list(map(int,w._plan_info))
    assert len(info)==15 and not info[13]
    chunk=w._int_workspace_buffer[info[9]:info[9]+4].view(torch.int32).item() if info[-1] else 0
    print(mode, 'err',diff.max().item(),'plan',info,'chunk',chunk,flush=True)
    return dict(w=w,buf=buf,out=out,g=graph,plans=plans,us=[],err=diff.max().item(),
                rmse=diff.square().mean().sqrt().item(),info=info,chunk=chunk)
def measure(state):
    a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(4): state['g'].replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/(4*INNER)
def quantile(x,p):return sorted(x)[round((len(x)-1)*p)]
def trial(shape,mode_order,rng,wr,raw):
    q,kv,args=inputs(SHAPES[shape])
    ref=reference(q,kv,args)
    states={m:prepare(m,q,kv,args,ref) for m in mode_order}
    for _ in range(4):
        for st in states.values(): measure(st)
    for r in range(ROUNDS):
        order=list(mode_order)
        rng.shuffle(order)
        for m in order: states[m]['us'].append(measure(states[m]))
    baseline=statistics.median(states['off']['us'])
    for m in mode_order:
        x=states[m]
        med=statistics.median(x['us'])
        wr.writerow([shape,m,med,quantile(x['us'],.25),quantile(x['us'],.75),baseline/med,
                     statistics.median(x['plans']),x['err'],x['rmse'],x['info'][0],x['chunk']])
        raw.append(dict(shape=shape,mode=m,times_us=x['us'],plan_us=x['plans'],info=x['info']))
    SYNC()
def main():
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',default='rerun')
    parser.add_argument('--test',action='store_true')
    opt=parser.parse_args()
    folder=Path(opt.out)
    folder.mkdir(parents=True,exist_ok=False)
    torch.manual_seed(1214)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=random.Random(1214)
    env={'torch':torch.__version__,'cuda':torch.version.cuda,'flashinfer':fi.__version__,
         'gpu':torch.cuda.get_device_name(),'sm_count':torch.cuda.get_device_properties(0).multi_processor_count,
         'python':platform.python_version(),'os':platform.platform(),'inner':INNER,'rounds':ROUNDS}
    print(env,flush=True)
    (folder/'env.json').write_text(json.dumps(env,indent=2))
    raw=[]
    with (folder/'summary.csv').open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow('shape mode median_us q1_us q3_us speedup plan_us max_abs rmse tiles chunk_tokens'.split())
        for key in (['13-1-1-1'] if opt.test else SHAPES):
            print('Shape',key,flush=True)
            trial(key,MODES,rng,wr,raw)
            (folder/'samples.json').write_text(json.dumps(raw,indent=2))
            f.flush()
            torch.cuda.empty_cache()
if __name__=='__main__':main()
