"""Is the extra attention row costly, or is its effect on the plan costly?"""
from itertools import accumulate
from statistics import median
import random
import torch
from bench import paged_inputs,reference,fi,DT
from extra import err
from limits import interleave,capture,main
from model import automatic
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
