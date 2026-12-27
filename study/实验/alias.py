"""Counterfactual: two long rows, identical logical data, different physical overlap."""
import sys, probe
mode=sys.argv[1]
hashes=probe.enable(mode)
from common import *
def test(seed,H,d,L):
    n=72//H
    lens=[192]*n
    lens[0]=lens[d]=L
    torch.manual_seed(seed)
    ptr=[0]
    for l in lens:ptr.append(ptr[-1]+l//16)
    q=torch.randn(n,4*H,128,device='cuda',dtype=DT)
    kv=torch.randn(ptr[-1],2,16,H,128,device='cuda',dtype=DT)
    ids=lambda v:torch.tensor(v,device='cuda',dtype=torch.int32)
    pages=torch.randperm(ptr[-1],device='cuda',dtype=torch.int32)
    h=L//16
    # Four logical pages per basis page: two adjacent and their counterparts in the far half.
    src=pages[:h]
    whole=src[:h//2:2].repeat_interleave(2).repeat(2)
    kv.index_copy_(0,src.long(),kv.index_select(0,whole.long()))
    kv.index_copy_(0,pages[ptr[d]:ptr[d]+h].long(),kv.index_select(0,src.long()))
    args=(ids(ptr),pages,ids([16]*n),4*H,H,128,16)
    ref=reference(q,kv,args)
    q,t=probe.padded(q,72)
    pool=[kv]+[kv.clone() for _ in range(3)]
    def pre(k):
        torch.as_strided(q.view(torch.int32),(1,),(1,),storage_offset=1048575).fill_(int(k.split('/')[1]))
    calls,keep,meta={},{},{}
    equal=None
    for frac in ("A","X","S","F"):
        page=pages.clone()
        if frac=='X':page[ptr[d]:ptr[d]+h]=src
        for i in (0,ptr[d]):
            if frac=='S':page[i:i+h]=pages[i:i+h:2].repeat_interleave(2)
            if frac=='F':page[i:i+h]=pages[i:i+h//2].repeat(2)
            assert torch.equal(kv.index_select(0,page[i:i+h].long()),kv.index_select(0,src.long()))
        union=torch.cat([page[:h],page[ptr[d]:ptr[d]+h]]).unique().numel()
        assert union==h*(2 if frac=='A' else 1)
        if frac!='X':assert page[:h].unique().numel()+page[ptr[d]:ptr[d]+h].unique().numel()==union
        a=(args[0],page,*args[2:])
        w=plan(a,off=True)
        assert w.m['info'][0]==n
        out=torch.empty_like(q)
        def run():
            for z in pool:w.run(q,z,out=out)
        g=graph(run,3)
        for k in [0,d,2]:
            key=f'{frac}/{k}'
            pre(key)
            out.fill_(float('nan'))
            g.replay()
            if equal is None:equal=out.clone()
            assert torch.equal(out,equal)
            meta[key]=dict(pages=union,err=error(out,ref),plan=w.m)
            calls[key]=g
        keep[frac]=(a,w,out)
    rec=measure(calls,seed+H*100+d+L,12,rounds=21,pre=pre)
    print(seed,H,d,L,[round(med(v)) for v in rec['us'].values()],flush=True)
    return dict(seed=seed,H=H,d=d,L=L,lens=lens,equal=True,meta=meta,**rec)
if __name__=='__main__':
    path=start(sys.argv[2],mode=mode,**hashes)
    for s in [10709,12161,14029]:
        cases=[(h,d,l) for h in (8,12) for d in (1,3) for l in (4096,16384)]
        random.Random(s).shuffle(cases)
        for h,d,l in cases:save(path,test(s,h,d,l))
