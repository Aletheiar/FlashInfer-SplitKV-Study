import sys
import probe
mode=sys.argv[1]
hashes=probe.enable(mode) if mode!='stock' else {}
from common import *

def test(seed,n,x,l,steps):
    lens=[384]*(n-1)
    lens.insert(x,l)
    torch.manual_seed(seed)
    q,kv,args=paged_inputs(lens,True,seed)
    ref=reference(q,kv,args)
    q,t=probe.padded(q,n*8)
    pool=[kv]+[kv.clone() for i in range(3)]
    w=plan(args,off=True)
    assert w.m['info'][0]==n and not w.m['cap']
    out=torch.empty_like(q)
    def run():
        for z in pool:w.run(q,z,out=out)
    def change(k):
        assert int(k)<n
        torch.as_strided(q.view(torch.int32),(1,),(1,),storage_offset=1048575).fill_(int(k))
    change(0)
    g=graph(run,4)
    equal=out.clone()
    err=error(out,ref)
    meta={}
    for k in steps:
        change(k)
        out.fill_(float('nan'))
        g.replay()
        assert torch.equal(equal,out) and error(out,ref)==err
        traces=[]
        if mode in ('trace','track'):
            for _ in range(12):
                t.fill_(-1)
                w.run(q,kv,out=out)
                z=t.cpu()
                assert z.min()>=0 and z[:,2].gt(z[:,1]).all()
                assert z[:,3].tolist()==[(i+(k if h>=4 else 0))%n for h in range(8) for i in range(n)]
                z[:,1:3]-=z[:,1].min()
                traces.append(z.tolist())
        meta[str(k)]=traces
    rec=measure({str(k):g for k in steps},seed+n+x,16,pre=change)
    print(seed,n,x,{k:round(med(v),1) for k,v in rec['us'].items()},
          [med(len({a[0] for a in t if a[3]==x}) for t in ts) for ts in meta.values() if ts],flush=True)
    return dict(seed=seed,n=n,x=x,lens=lens,plan=w.m,err=err,traces=meta,**rec)
if __name__=='__main__':
    path=start(sys.argv[2],mode=mode,**hashes)
    for s in ([711,955,1701] if mode in ('move','stock') else [711]):
        cases=[(n,0) for n in (5,6,7,8,9,10,11,12,18)]+[(9,4),(9,8),(10,9)]
        random.Random(s).shuffle(cases)
        for n,x in cases:
            steps=sorted({0,1,n-1,(4*n-36)%n}) if mode in ('move','track') else [0]
            save(path,test(s,n,x,13312,steps))
