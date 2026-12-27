import sys,probe
trace=sys.argv[1]=='observe'
hashes=probe.enable('htrack' if trace else 'hmove')
from common import *
from step import build
def run(seed,h,r):
    t=72//h
    n=t-r+1
    pos=random.Random(seed+r).randrange(n)
    q,kv,args,lens=build(seed,h,1536*r,n,pos=pos,tail=7)
    ref=reference(q,kv,args)
    q,tr=probe.padded(q,72)
    w=plan(args)
    assert w.m['info'][0]==t and w.m['cap']==(3072 if r>1 else 0)
    pool=[kv]+[kv.clone() for i in range(3)]
    def pre(key):
        torch.as_strided(q.view(torch.int32),(1,),(1,),storage_offset=1048575).fill_(int(key.split('/')[1]))
    y=torch.empty_like(q)
    base=None
    calls,meta,bs={},{},{}
    for mode in (['same'] if trace else ['same','rotate']):
        def func():
            for v in ([kv] if trace else [kv]*4 if mode=='same' else pool):w.run(q,v,out=y)
        g=graph(func,1)
        for s in range(7):
            key=f'{mode}/{s}'
            pre(key)
            y.fill_(float('nan'))
            g.replay()
            if base is None:base=y.clone()
            assert torch.equal(y,base)
            meta[key]=dict(err=error(y,ref),pred=h//2*max(0,r-s))
            calls[key]=g
            if trace:
                bs[key]=[]
                for i in range(4):
                    tr.fill_(-1)
                    g.replay()
                    assert tr.min()>=0
                    bs[key].append(tr.tolist())
    rec=dict(blocks=bs) if trace else measure(calls,seed+h+r,4,rounds=25,pre=pre)
    return dict(seed=seed,H=h,r=r,pos=pos,lens=lens,plan=w.m,meta=meta,**rec)
if __name__=='__main__':
    d=start(sys.argv[2],**hashes)
    for seed in ([100019] if trace else [101009,102013,103043,104003,105031]):
        specs=[(h,r) for h in (2,4) for r in range(1,6)]
        random.Random(seed).shuffle(specs)
        for spec in specs:save(d,run(seed,*spec))
