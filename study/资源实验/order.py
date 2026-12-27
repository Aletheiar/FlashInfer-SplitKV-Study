from place import *
from model import mapping
from itertools import combinations
def sweep(folder,h,n,seed):
    torch.manual_seed(seed)
    lens=[12288]*2+[192]*(n-2)
    ptr=[0]+list(accumulate(l//16 for l in lens))
    q=torch.randn(n,4*h,128,device='cuda',dtype=DT)
    kv=torch.randn(ptr[-1],2,16,h,128,device='cuda',dtype=DT)
    ids=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    args=ids(ptr),torch.randperm(ptr[-1],device='cuda',dtype=torch.int32),ids([16]*n),4*h,h,128,16
    ref=reference(q,kv,args)
    if trace:q,t=probe.padded(q,n*h)
    w=plan(args)
    assert w.m['info'][0]==n and not w.m['info'][-1],w.m
    assert w.views[1].count_nonzero()==w.views[2].count_nonzero()==0
    pool=[kv]+[kv.clone() for _ in range(3)]
    out=torch.empty_like(q)
    def execute():
        for z in pool:w.run(q,z,out=out)
    execute()
    base=out.clone()
    err=error(base,ref)
    tables={}
    traces={}
    for i,j in combinations(range(n),2):
        other=iter(range(2,n))
        perm=[0 if u==i else 1 if u==j else next(other) for u in range(n)]
        k=f'{i}-{j}'
        tables[k]=ids(perm)
        w.views[0].copy_(tables[k])
        out.fill_(float('nan'))
        if trace:t.fill_(-1)
        w.run(q,kv,out=out)
        assert torch.equal(out,base)
        if trace:
            z=t.cpu()
            assert z.min()>=0 and z[:,2].gt(z[:,1]).all() and z[:,3].tolist()==perm*h
            z[:,1:3]-=z[:,1].min()
            traces[k]=z.tolist()
    if trace:data=traces
    else:
        g=graph(execute,1)
        def pre(k):w.views[0].copy_(tables[k])
        for k in tables:
            pre(k)
            out.fill_(float('nan'))
            g.replay()
            assert torch.equal(out,base)
        data=measure({k:g for k in tables},seed+n,4,rounds=13,warm=2,pre=pre)
    save(folder,dict(seed=seed,h=h,n=n,S=36,err=err,equal=True,plan=w.m,data=data))
    print(seed,h,n,len(tables),flush=True)
if __name__=='__main__':
    folder=start(sys.argv[2],**hashes)
    for seed in ([84947] if trace else [84947,85517,86627]):
        cases=[(4,17),(6,11),(8,8)]
        random.Random(seed).shuffle(cases)
        for h,n in cases:sweep(folder,h,n,seed)
