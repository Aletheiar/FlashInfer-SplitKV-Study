"""Equal-length decode, shared prefixes. GPU timing includes runtime ordering for 'sort'."""
from pathlib import Path
import argparse, json, random, platform
from statistics import median

N = 256
GAPS = [1,4,8,16,32,64]
SEEDS = [3323, 5507, 7393]
LENGTHS = [512,1024,1536,2048]
ROUNDS = 17
INNER = 2


def order(gap):
    # Canonical row id = 4 * prefix family + branch.
    return [4*(a+i)+j for a in range(0,N//4,gap) for j in range(4) for i in range(gap)]


def settings(seed):
    lengths = LENGTHS.copy()
    random.Random(seed).shuffle(lengths)
    return lengths


def measure(seed, length, sweep=False):
    import torch
    from bench import fi, DT, reference
    from extra import err
    torch.manual_seed(seed)
    device='cuda'
    p=length//16
    shared=7*p//8 if sweep else 3*p//4
    q=torch.randn(N,32,128,device=device,dtype=DT)
    kv=torch.randn(N*p,2,16,8,128,device=device,dtype=DT)
    pages=torch.randperm(N*p,device=device,dtype=torch.int32).reshape(N,p)
    alias=pages.clone()
    # Construct equal-content, independent physical copies as a negative control.
    for a in range(0,N,4):
        src=pages[a,:shared].long()
        for i in range(a+1,a+4):
            alias[i,:shared]=pages[a,:shared]
            kv.index_copy_(0,pages[i,:shared].long(),kv.index_select(0,src))
            assert torch.equal(kv.index_select(0,src),kv.index_select(0,pages[i,:shared].long()))
    assert alias.unique().numel()==N*p-(3*N//4)*shared
    ptr=torch.arange(N+1,device=device,dtype=torch.int32)*p
    tail=torch.full((N,),16,device=device,dtype=torch.int32)
    ref=reference(q,kv,(ptr,pages.flatten(),tail,32,8,128,16))
    incoming=torch.randperm(N,device=device)
    answer=torch.empty_like(q)
    meta,graphs,live={},{},[]
    def variant(layout,kind):
        if sweep:
            h=int(layout)*p//8
            ids=torch.cat([alias[:,:h],pages[:,h:]],dim=1)
            assert ids.unique().numel()==N*p-(3*N//4)*h
        else:
            ids=pages if layout=='copy' else alias
        dynamic=str(kind).startswith('sort')
        if kind in ('rand','sort'):
            rows=incoming
        else:
            gap=int(str(kind).removeprefix('sort'))
            rows=torch.tensor(order(gap),device=device)
        labels=rows//4
        x=q.index_select(0,rows)
        table=ids.index_select(0,rows)
        dest=torch.empty_like(x)
        buf=torch.empty(8*1024**2,dtype=torch.uint8,device=device)
        w=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
        planned=table.clone()
        w.plan(ptr,planned.flatten(),tail,32,8,128,16,q_data_type=DT,kv_data_type=DT)
        info=list(map(int,w._plan_info))
        assert info[0]==N and not info[-1]
        def run():
            if dynamic:
                # These operations, including sorting, are inside the captured graph.
                ix=torch.argsort(labels,stable=True)
                torch.index_select(table,0,ix,out=planned)
                y=w.run(x.index_select(0,ix),kv)
                dest.index_copy_(0,ix,y)
            else:
                w.run(x,kv,out=dest)
        run()
        torch.cuda.synchronize()
        graph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            run()
        graph.replay()
        torch.cuda.synchronize()
        name=layout+'/'+str(kind)
        graphs[name]=graph
        live.append((run,rows,dest,name,planned))
        meta[name]=dict(info=info,us=[])
    for layout in (list(map(str,range(8))) if sweep else ('share','copy')):
        if sweep:
            kinds=[48,'sort48']
        elif N==256:
            kinds=(GAPS if layout=='share' else [1,64])+['rand','sort']
        else:
            kinds=[1]+[v for gap in (GAPS if layout=='share' else [48]) for v in (gap,'sort'+str(gap))]
        for kind in kinds:
            variant(layout,kind)
    def check():
        worst=0.
        for run,rows,out,name,planned in live:
            out.fill_(float('nan'))
            graphs[name].replay()
            current=out.index_select(0,torch.argsort(rows))
            if name==('0/48' if sweep else 'share/1'):
                answer.copy_(current)
            assert torch.equal(current,answer),name
            meta[name]['max_abs']=err(current,ref)
            worst=max(worst,meta[name]['max_abs'])
        return worst
    before=check()
    torch.cuda.synchronize()
    start,end=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    rng=random.Random(seed+length)
    keys=list(graphs)
    rounds=[]
    for i in range(ROUNDS+3):
        rng.shuffle(keys)
        if i>=3:rounds.append(keys.copy())
        for name in keys:
            start.record()
            for _ in range(INNER):graphs[name].replay()
            end.record()
            end.synchronize()
            if i>=3:meta[name]['us'].append(start.elapsed_time(end)*1000/INNER)
    assert check()==before
    print(seed,length,{k:round(median(v['us'])) for k,v in meta.items()},flush=True)
    return dict(seed=seed,length=length,shared_pages=shared,incoming=incoming.tolist(),
                meta=meta,order=rounds,bitwise_equal=True)


def main():
    import torch
    from bench import fi
    global N,SEEDS,GAPS,LENGTHS
    ap=argparse.ArgumentParser()
    ap.add_argument('--holdout',action='store_true')
    ap.add_argument('--sweep',action='store_true')
    ap.add_argument('--out',type=Path,required=True)
    options=ap.parse_args()
    if options.holdout:
        N,SEEDS,GAPS,LENGTHS=192,[8219,9341,10601],[12,24,48],[768,1280,1792,2560]
    if options.sweep:
        assert not options.holdout
        N,SEEDS,LENGTHS=192,[12203,13577,14267],[2560]
    folder=options.out
    folder.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32=False
    dev=torch.cuda.get_device_properties(0)
    env=dict(gpu=dev.name,sm=dev.multi_processor_count,L2=dev.L2_cache_size,torch=torch.__version__,
             flashinfer=fi.__version__,cuda=torch.version.cuda,python=platform.python_version(),
             inner=INNER,rounds=ROUNDS,warmup=3)
    (folder/'env.json').write_text(json.dumps(env,indent=2))
    records=[]
    for seed in SEEDS:
        for length in settings(seed):
            records.append(measure(seed,length,options.sweep))
            (folder/'samples.json').write_text(json.dumps(records,indent=1,allow_nan=False))
            torch.cuda.empty_cache()

if __name__=='__main__':main()
