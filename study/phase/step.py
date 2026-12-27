import sys,probe
trace=sys.argv[1]=='trace'
hashes=probe.enable() if trace else {}
from common import *
from itertools import accumulate
def build(seed,H,C,N,pos=0,E=128,tail=0,short=128):
    torch.manual_seed(seed)
    rng=random.Random(seed+N)
    lens=[rng.randint(short//2,short*3//2) for _ in range(N)]
    lens[pos]=2*C-tail
    p=[(x+15)//16 for x in lens]
    q=torch.randn(N,4*H,E,device='cuda',dtype=DT)
    kv=torch.randn(sum(p),2,16,H,E,device='cuda',dtype=DT)
    pages=torch.randperm(sum(p),device='cuda',dtype=torch.int32)
    ids=lambda a:torch.tensor(a,dtype=torch.int32,device='cuda')
    args=ids([0,*accumulate(p)]),pages,ids([(x-1)%16+1 for x in lens]),4*H,H,E,16
    return q,kv,args,lens
def run(seed,H,C,N,E=128):
    q,kv,args,lens=build(seed,H,C,N,E=E)
    ref=reference(q,kv,args)
    if trace:q,tr=probe.padded(q,(N+2)*H)
    buf=torch.empty(48*1024**2,device='cuda',dtype=torch.uint8)
    calls,meta,keep={}, {},{}
    out=torch.empty_like(q)
    for name,adjust,d in [('plus',16,1),('base',0,1),('less',-16,1),('twice',-32,1),('space',-16,H//2),('sham',0,H//2),('near',-16,H//2+1)]:
        w=plan(args,C+adjust,buf=buf)
        T=w.m['info'][0]
        assert T==N+1+(adjust<0)
        idx=list(range(T))
        idx[1],idx[d]=idx[d],idx[1]
        for v in w.views:v.copy_(v[torch.tensor(idx,device='cuda')])
        assert w.views[0][d]==0 and w.views[2][d]==1
        g=graph(lambda:w.run(q,kv,out=out),1 if trace else 4)
        out.fill_(float('nan'))
        g.replay()
        if name=='base':base=out.clone()
        if name=='less':less=out.clone()
        if d!=1:assert torch.equal(less if adjust<0 else base,out)
        calls[name]=g
        keep[name]=w
        meta[name]=dict(err=error(out,ref),plan=w.m,d=d,idx=idx)
    if trace:
        rec=dict(blocks={})
        for name,g in calls.items():
            rec['blocks'][name]=[]
            for i in range(5):
                tr.fill_(-1)
                g.replay()
                t=tr[:H*meta[name]['plan']['info'][0]]
                assert t.min()>=0
                rec['blocks'][name].append(t.tolist())
    else:
        rec=measure(calls,seed+C+N,4,rounds=25)
        print(seed,H,C,N,E,[round(med(v),1) for v in rec['us'].values()],flush=True)
    return dict(seed=seed,H=H,C=C,N=N,E=E,lens=lens,meta=meta,**rec)
if __name__=='__main__':
    mode=sys.argv[1]
    folder=start(sys.argv[2],**hashes)
    seeds={'pilot':[68111],'trace':[72167],'test':[73121,74413,75011,76231,77317]}[mode]
    for s in seeds:
        specs=[(h,8192,72//h-1) for h in (4,6,8)] if mode=='pilot' else [(h,c,72//h-m,e) for h in (4,6,8) for c,e in [(6144,128),(11264,64)] for m in (1,2,0)]
        random.Random(s).shuffle(specs)
        for spec in specs:save(folder,run(s,*spec))

