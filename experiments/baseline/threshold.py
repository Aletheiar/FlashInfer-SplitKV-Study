"""Section 2. Compare extending a sequence vs opening one at fixed total length."""
import argparse, json, platform, random
from itertools import accumulate
from pathlib import Path
from statistics import median
import torch, triton
from bench import paged_inputs, reference, SYNC, fi, DT
from math import ceil

ROUNDS=21
WARM=4
INNER=8


def capture(run):
    for _ in range(3): run()
    SYNC()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(INNER): run()
    graph.replay()
    SYNC()
    return graph


def interleave(graphs,seed):
    times={k:[] for k in graphs}
    order=[]
    keys=list(graphs)
    rng=random.Random(seed)
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(WARM+ROUNDS):
        rng.shuffle(keys)
        if i>=WARM: order.append(keys.copy())
        for k in keys:
            a.record()
            graphs[k].replay()
            b.record()
            b.synchronize()
            if i>=WARM: times[k].append(a.elapsed_time(b)*1000/INNER)
    return dict(times=times,order=order)


def main(name,worker,seeds):
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    dest=ap.parse_args().out
    dest.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32=False
    dev=torch.cuda.get_device_properties(0)
    assert dev.multi_processor_count==36
    env=dict(study=name,gpu=dev.name,sm=36,L2=dev.L2_cache_size,torch=torch.__version__,
             flashinfer=fi.__version__,triton=triton.__version__,cuda=torch.version.cuda,
             python=platform.python_version(),inner=INNER,rounds=ROUNDS,warmup=WARM)
    (dest/'env.json').write_text(json.dumps(env,indent=2))
    data=[]
    for seed in seeds:
        data.append(worker(seed))
        (dest/'samples.json').write_text(json.dumps(data,indent=1,allow_nan=False))
        torch.cuda.empty_cache()


def err(out,ref):
    x = (out.float()-ref).abs()
    assert torch.isfinite(x).all() and x.max().item()<.002
    return x.max().item()

def automatic(lengths,page=16,sms=36,kvheads=8):
    # v0.7.6.post1 scheduler.cuh, one packed query tile per request.
    assert min(lengths)>0
    budget=2*sms//kvheads
    lo,hi=max(128//page,1),ceil(max(lengths)/page)
    while lo<hi:
        mid=(lo+hi)//2
        if sum(ceil(n/(page*mid)) for n in lengths)>budget:lo=mid+1
        else:hi=mid
    return lo*page,sum(ceil(n/(lo*page)) for n in lengths)
SEEDS=(361,659,1103)
NAMES=('extend','new','plus2k','freeze','extend1k','new1k')


def base(k,n):
    a,b=divmod((16-k)*64,n-1)
    return [k*1024]+[16*(a+(i<b)) for i in range(n-1)]


def measure(seed,k,n):
    torch.manual_seed(seed)
    old=base(k,n)
    cap=automatic(old)[0]
    q,kv,args=paged_inputs(old+[2048],True,seed)
    pool=[kv]+[kv.clone() for _ in range(3)]
    keep,meta,graphs={},{},{}
    def ids(seq):return torch.tensor(seq,dtype=torch.int32,device='cuda')
    def prepare(name,lens,fixed):
        ptr=[0]+list(accumulate((v+15)//16 for v in lens))
        plan=(ids(ptr),args[1][:ptr[-1]],ids([(v-1)%16+1 for v in lens]),*args[3:])
        query=q[:len(lens)]
        ref=reference(query,kv,plan)
        buf=torch.empty(16*1024**2,dtype=torch.uint8,device='cuda')
        w=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',backend='fa2',use_tensor_cores=True)
        w.plan(*plan,q_data_type=DT,kv_data_type=DT,fixed_split_size=fixed//16 if fixed else None)
        out=torch.empty_like(query)
        def run():
            for x in pool:w.run(query,x,out=out)
        graphs[name]=capture(run)
        info=list(map(int,w._plan_info))
        actual=w._int_workspace_buffer[info[9]:info[9]+4].view(torch.int32).item() if info[-1] else 0
        keep[name]=(w,plan,out,ref,buf)
        meta[name]=dict(lengths=lens,info=info,cap=actual,max_abs=err(out,ref))
    ext=old[:-1]+[old[-1]+1]
    plus=old[:-1]+[old[-1]+2048]
    for name,lens,fix in zip(NAMES,[ext,old+[1],plus,old+[1],ext,old+[1]],[None,None,None,cap,1024,1024]):
        prepare(name,lens,fix)
    results=interleave(graphs,seed+n+k*100)
    for key,(_,_,out,ref,_) in keep.items():
        out.fill_(float('nan'))
        graphs[key].replay()
        assert err(out,ref)==meta[key]['max_abs']
        results['times'][key]=[t/4 for t in results['times'][key]]
    print(seed,k,n,{name:round(median(t),1) for name,t in results['times'].items()},flush=True)
    return dict(k=k,n=n,meta=meta,**results)


def trial(seed):
    order=[(k,n) for k in (4,13) for n in (7,8,9,10)]
    random.Random(seed).shuffle(order)
    return dict(seed=seed,groups=[measure(seed,k,n) for k,n in order])


if __name__=='__main__': main('threshold',trial,SEEDS)
