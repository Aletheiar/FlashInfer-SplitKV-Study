"""Keep the same batch and compare equal-size groups with correct and shifted labels."""
import torch
import random
from statistics import median
from bench import fi,DT,reference
from extra import err
from limits import capture,interleave,main

SEEDS=(1433,2039,2423)
SHIFTS={1:[0,12,24,36],2:[0,0,16,32],3:[0,0,0,24],4:[0,0,0,0]}


def study(seed,length):
    torch.manual_seed(seed)
    n,p=192,length//16
    h=p*3//4
    q=torch.randn(n,32,128,device='cuda',dtype=DT)
    kv=torch.randn(n*p,2,16,8,128,device='cuda',dtype=DT)
    ids=torch.randperm(n*p,device='cuda',dtype=torch.int32).reshape(n,p)
    shared=ids.clone()
    for a in range(0,n,4):
        master=ids[a,:h].long()
        for b in range(a+1,a+4):
            kv.index_copy_(0,ids[b,:h].long(),kv.index_select(0,master))
            shared[b,:h]=ids[a,:h]
            assert torch.equal(kv.index_select(0,master),kv.index_select(0,ids[b,:h].long()))
    ptr=torch.arange(n+1,device='cuda',dtype=torch.int32)*p
    tail=torch.full((n,),16,device='cuda',dtype=torch.int32)
    incoming=torch.randperm(n,device='cuda')
    x=q.index_select(0,incoming)
    ref=reference(q,kv,(ptr,ids.flatten(),tail,32,8,128,16)).index_select(0,incoming)
    graphs,meta,keep={},{},{}
    def prepare(layout,key):
        table=(ids if layout=='copy' else shared).index_select(0,incoming)
        labels=(incoming//4+torch.tensor(SHIFTS[key or 4],device='cuda')[incoming%4])%48
        assert torch.all(torch.bincount(labels)==4)
        pages=table.clone()
        dest=torch.empty_like(x)
        y=torch.empty_like(x)
        temp=torch.empty_like(x)
        buf=torch.empty(8*1024**2,dtype=torch.uint8,device='cuda')
        w=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
        w.plan(ptr,pages.flatten(),tail,32,8,128,16,q_data_type=DT,kv_data_type=DT)
        def run():
            if key:
                ix=torch.argsort(labels,stable=True)
                torch.index_select(table,0,ix,out=pages)
                torch.index_select(x,0,ix,out=temp)
                w.run(temp,kv,out=y)
                dest.index_copy_(0,ix,y)
            else:
                w.run(x,kv,out=dest)
        name=f'{layout}/{key}'
        graphs[name]=capture(run)
        meta[name]=dict(max_abs=err(dest,ref),info=list(map(int,w._plan_info)))
        keep[name]=(run,dest,buf)
    for layout in ['shared','copy']:
        for key in range(5):prepare(layout,key)
    results=interleave(graphs,seed+length)
    for name,(_,out,_) in keep.items():
        out.fill_(float('nan'))
        graphs[name].replay()
        assert err(out,ref)==meta[name]['max_abs']
        assert torch.equal(out,keep['shared/0'][1])
    print(seed,length,{k:round(median(t)) for k,t in results['times'].items()},flush=True)
    return dict(length=length,meta=meta,incoming=incoming.tolist(),equal=True,**results)


def trial(seed):
    lengths=[512,2048]
    random.Random(seed).shuffle(lengths)
    return dict(seed=seed,groups=[study(seed,l) for l in lengths])


if __name__=='__main__':main('neighbors',trial,SEEDS)
