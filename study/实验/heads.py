"""Validation of shift predictions. Same data addresses for all four shifts."""
import sys
import probe
mode=sys.argv[1]
hashes=probe.enable(mode)
from common import *
def trial(seed,H,d):
    n=72//H
    lens=[192]*n
    if d==0:lens[0]=10240
    else:lens[0]=lens[d]=7680
    torch.manual_seed(seed)
    ptr=[0]
    for l in lens:ptr.append(ptr[-1]+l//16)
    q=torch.randn(n,4*H,128,device='cuda',dtype=DT)
    kv=torch.randn(ptr[-1],2,16,H,128,device='cuda',dtype=DT)
    ids=lambda v:torch.tensor(v,device='cuda',dtype=torch.int32)
    args=(ids(ptr),torch.randperm(ptr[-1],device='cuda',dtype=torch.int32),ids([16]*n),4*H,H,128,16)
    ref=reference(q,kv,args)
    q,t=probe.padded(q,72)
    w=plan(args,off=True)
    assert w.m['info'][0]==n
    out=torch.empty_like(q)
    pool=[kv]+[kv.clone() for _ in range(3)]
    def run():
        for z in pool:w.run(q,z,out=out)
    def pre(k):
        torch.as_strided(q.view(torch.int32),(1,),(1,),storage_offset=1048575).fill_(int(k))
    pre(0)
    g=graph(run,3)
    base=out.clone()
    err=error(out,ref)
    traces={}
    for k in '0123':
        pre(k)
        out.fill_(float('nan'))
        g.replay()
        assert torch.equal(out,base) and error(out,ref)==err
        if mode=='htrack':
            traces[k]=[]
            for _ in range(9):
                t.fill_(-1)
                w.run(q,kv,out=out)
                z=t.cpu()
                assert z.min()>=0 and z[:,2].gt(z[:,1]).all()
                assert z[:,3].tolist()==[(i+(int(k) if h>=H//2 else 0))%n for h in range(H) for i in range(n)]
                z[:,1:3]-=z[:,1].min()
                traces[k].append(z.tolist())
    rec=measure({k:g for k in '0123'},seed+H*100+d,12,rounds=25,pre=pre) if mode=='hmove' else {}
    print(seed,H,d,[round(med(v),2) for v in rec.get('us',{}).values()],flush=True)
    return dict(seed=seed,H=H,d=d,lens=lens,err=err,plan=w.m,traces=traces,**rec)
if __name__=='__main__':
    path=start(sys.argv[2],mode=mode,**hashes)
    for s in ([2111,3557,6221] if mode=='hmove' else [2111]):
        cases=[(h,d) for h in (2,4,6,8,12) for d in (0,1,3)]
        random.Random(s).shuffle(cases)
        for h,d in cases:save(path,trial(s,h,d))
