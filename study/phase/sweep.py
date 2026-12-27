import sys,probe
trace=sys.argv[1]=='locations'
hashes=probe.enable() if trace else {}
from common import *
from step import build
from predict import collisions
def run(seed,H,T,C,E,cold):
    q,kv,args,lens=build(seed,H,C,T-1,E=E,short=128)
    ref=reference(q,kv,args)
    if trace:q,tr=probe.padded(q,H*T)
    pool=[kv]+[kv.clone() for _ in range(3)] if cold else [kv]*4
    buf=torch.empty(48*1024**2,device='cuda',dtype=torch.uint8)
    calls,meta,keep={}, {},{}
    out=torch.empty_like(q)
    for i in range(T-1):
        name=str(i)
        w=plan(args,C,buf=buf)
        assert w.m['info'][0]==T
        idx=list(range(2,i+2))+[0,1]+list(range(i+2,T))
        for v in w.views:v.copy_(v[torch.tensor(idx,device='cuda')])
        assert torch.all(w.views[0][i:i+2]==0)
        def invoke():
            for z in pool[:1 if trace else 4]:w.run(q,z,out=out)
        g=graph(invoke,1)
        out.fill_(float('nan'))
        g.replay()
        if i==0:base=out.clone()
        assert torch.equal(base,out)
        calls[name]=g
        keep[name]=w
        meta[name]=dict(err=error(out,ref),pairs=collisions(H,T,[i,i+1]),idx=idx)
    if trace:
        rec=dict(blocks={})
        for name,g in calls.items():
            rec['blocks'][name]=[]
            for j in range(3):
                tr.fill_(-1)
                g.replay()
                assert tr.min()>=0
                rec['blocks'][name].append(tr.tolist())
    else:
        rec=measure(calls,seed+C+T,4,rounds=21)
        print(seed,H,T,C,E,cold,[round(med(v)) for v in rec['us'].values()],flush=True)
    return dict(seed=seed,H=H,C=C,T=T,E=E,cold=cold,lens=lens,meta=meta,**rec)
if __name__=='__main__':
    folder=start(sys.argv[2],**hashes)
    for s in ([81929] if trace else [82129,83641,84313,85817,86531]):
        specs=[(h,t,c,e,cold) for h,t in [(4,12),(4,17),(5,10),(6,11)] for c,e in [(5120,128),(9216,64)] for cold in ([False] if trace else [True,False])]
        random.Random(s).shuffle(specs)
        for spec in specs:save(folder,run(s,*spec))

