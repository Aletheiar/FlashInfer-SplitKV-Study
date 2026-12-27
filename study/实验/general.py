"""Counterfactual: two long rows, identical logical data, different physical overlap."""
import sys, probe
mode=sys.argv[1]
hashes=probe.enable(mode)
from common import *
def test(seed,H,M,L):
    n=72//H
    lens=[192]*n
    lens[:M]=[L]*M
    assert 2*M<=n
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
    whole=src[:1].repeat(h)
    kv.index_copy_(0,src.long(),kv.index_select(0,whole.long()))
    for i in range(1,M):
        ix=pages[ptr[i]:ptr[i]+h]
        kv.index_copy_(0,ix.long(),kv.index_select(0,ix[:1].repeat(h).long()))
    args=(ids(ptr),pages,ids([16]*n),4*H,H,128,16)
    ref=reference(q,kv,args)
    q,t=probe.padded(q,72)
    pool=[kv]+[kv.clone() for _ in range(3)]
    def pre(k):
        torch.as_strided(q.view(torch.int32),(1,),(1,),storage_offset=1048575).fill_(int(k.split('/')[1]))
    calls,keep,meta={},{},{}
    equal=None
    buf=torch.empty(32*1024**2,device="cuda",dtype=torch.uint8)
    for frac in ("A",16,1280,1536,1920,2560,3072,3840,5120,7680,15360):
        page=pages.clone()
        for i in ptr[:M]:
            if frac!='A':
                a=frac//16
                page[i:i+h]=pages[i:i+h:2].reshape(-1,a).repeat(1,2).flatten()
            assert torch.equal(kv.index_select(0,page[i:i+h].long()),kv.index_select(0,pages[i:i+h].long()))
        union=page[:M*h].unique().numel()
        assert union==M*h//(1+(frac!='A'))
        a=(args[0],page,*args[2:])
        w=plan(a,off=True,buf=buf)
        assert w.m['info'][0]==n
        out=torch.empty_like(q)
        def run():
            for z in pool:w.run(q,z,out=out)
        g=graph(run,1)
        for k in [M]:
            key=f'{frac}/{k}'
            pre(key)
            out.fill_(float('nan'))
            g.replay()
            if equal is None:equal=out.clone()
            assert torch.equal(out,equal)
            meta[key]=dict(pages=union,err=error(out,ref),plan=w.m)
            calls[key]=g
        keep[frac]=(a,w,out)
    rec=measure(calls,seed+H*100+M+L,4,rounds=15,pre=pre)
    print(seed,H,M,L,[round(med(v)) for v in rec['us'].values()],flush=True)
    return dict(seed=seed,H=H,M=M,L=L,lens=lens,equal=True,meta=meta,**rec)
if __name__=='__main__':
    path=start(sys.argv[2],mode=mode,**hashes)
    for s in [18517,20431,22973]:
        cases=[(h,d,30720) for h,d in [(8,1),(12,1),(18,1),(4,3),(8,3),(12,3),(4,4),(6,4),(8,4)]]
        random.Random(s).shuffle(cases)
        for h,d,l in cases:save(path,test(s,h,d,l))
