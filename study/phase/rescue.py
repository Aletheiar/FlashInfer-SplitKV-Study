import probe
hashes=probe.enable('hmove')
from common import *
from step import build
def run(seed,r):
    h=4
    n=19-r
    q,kv,args,lens=build(seed,h,1536*r,n,pos=0,tail=0)
    refpages=args[1][:192*r].view(r,192)
    src=refpages[:,:96:4].repeat_interleave(4,1).repeat(1,2)
    kv.index_copy_(0,refpages.flatten().long(),kv.index_select(0,src.flatten().long()))
    ref=reference(q,kv,args)
    q,tr=probe.padded(q,72)
    pool=[kv]+[kv.clone() for _ in range(3)]
    def pre(key):
        torch.as_strided(q.view(torch.int32),(1,),(1,),storage_offset=1048575).fill_(int(key.split('/')[1]))
    y=torch.empty_like(q)
    base=None
    calls,meta,keep={},{},{}
    for mode,idx in [('copy',refpages),('two',refpages[:,::2].repeat_interleave(2,1)),('four',refpages[:,::4].repeat_interleave(4,1)),('far',refpages[:,:96].repeat(1,2))]:
        table=args[1].clone()
        table[:192*r]=idx.flatten()
        assert torch.equal(kv.index_select(0,refpages.flatten().long()),kv.index_select(0,idx.flatten().long()))
        a=(args[0],table,*args[2:])
        w=plan(a)
        assert w.m['info'][0]==18 and w.m['cap']==3072
        def func():
            for v in pool:w.run(q,v,out=y)
        g=graph(func,1)
        keep[mode]=(a,w)
        for s in [0,r-1,r,r+1]:
            key=f'{mode}/{s}'
            pre(key)
            y.fill_(float('nan'))
            g.replay()
            if base is None:base=y.clone()
            assert torch.equal(y,base)
            meta[key]=dict(err=error(y,ref),unique=idx.unique().numel())
            calls[key]=g
    rec=measure(calls,seed+r,4,rounds=25,pre=pre)
    return dict(seed=seed,H=h,r=r,lens=lens,meta=meta,**rec)
if __name__=='__main__':
    d=start(sys.argv[1],**hashes)
    for seed in [113011,114013,115021,116041,117017]:
        cases=[4,5,6]
        random.Random(seed).shuffle(cases)
        for m in cases:save(d,run(seed,m))
