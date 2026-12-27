import sys
import probe
trace=sys.argv[1]=='trace'
hashes=probe.enable('trace') if trace else {}
from common import *
def specs(mode):
    if mode in ('cross','trace'):
        return [(4,128,114688,512,3/7)] if mode=='trace' else [(h,e,l*1024,c,3/7) for h,e,l,c in [(4,128,112,512),(8,128,112,1024),(4,64,224,512)]],([38903] if mode=='trace' else [36151,37409,38917])
    if mode=='pilot':
        return [(4,128,n*1024,512,1.0) for n in [32,64,96,128]],[30427]
    if mode=='trace':
        return [(4,128,98304,512,1.0)],[35839]
    if mode=='test':
        cases=[(h,e,k*1024,c,1.0) for h,e,c in [(8,128,512),(4,64,512),(4,128,1024)] for k in ([48,80,128] if e==128 else [96,160,256])]
        return cases,[32003,33409,34183]
    raise ValueError(mode)
def arrange(n,kind):
    if kind=='row':return list(range(2*n))
    if kind=='flip':return [*range(n),*range(2*n-1,n-1,-1)]
    if kind=='front':return [*range(n-1,-1,-1),*range(n,2*n)]
    if kind=='half':return [*range(n),*range(n+n//2,2*n),*range(n,n+n//2)]
    if kind=='zip':return [i+j*n for i in range(n) for j in range(2)]
    raise ValueError(kind)
def run(mode,seed,H,E,L,C,f):
    torch.manual_seed(seed)
    p=L//16
    shared=int(p*f)
    n=(L+C-1)//C
    q=torch.randn(2,4*H,E,device='cuda',dtype=DT)
    kv=torch.randn(2*p,2,16,H,E,device='cuda',dtype=DT)
    pages=torch.randperm(2*p,device='cuda',dtype=torch.int32)
    kv.index_copy_(0,pages[p:].long(),kv.index_select(0,pages[:p].long()))
    suffix=pages.clone()
    suffix[-shared:]=pages[p-shared:p]
    assert torch.equal(kv.index_select(0,suffix[p:].long()),kv.index_select(0,pages[p:].long()))
    alias=pages.clone()
    alias[p:p+shared]=pages[:shared]
    assert torch.equal(kv.index_select(0,alias[p:].long()),kv.index_select(0,pages[p:].long()))
    ids=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    args=lambda pages:(ids([0,p,2*p]),pages,ids([16,16]),4*H,H,E,16)
    ref=reference(q,kv,args(pages))
    buf=torch.empty(128*1024**2,device='cuda',dtype=torch.uint8)
    out=torch.empty_like(q)
    if trace:q,t=probe.padded(q,2*n*H)
    calls,meta,keep={},{},{}
    first=None
    for part,pg in [('copy',pages),('prefix',alias),('suffix',suffix)]:
        for kind in ['row','front','flip','zip']:
            k=part+'/'+kind
            a=args(pg)
            w=plan(a,C,buf=buf)
            assert w.m['cap']==C and w.m['info'][0]==2*n,w.m
            order=arrange(n,kind)
            assert sorted(order)==list(range(2*n))
            idx=ids(order).long()
            for v in w.views:v.copy_(v.index_select(0,idx))
            assert list(zip(*[v.tolist() for v in w.views]))==[(i//n,0,i%n) for i in order]
            g=graph(lambda:w.run(q,kv,out=out),1 if trace else 2)
            out.fill_(float('nan'))
            g.replay()
            if first is None:first=out.clone()
            assert torch.equal(out,first)
            meta[k]=dict(err=error(out,ref),equal=True,plan=w.m)
            calls[k]=g
            keep[k]=a,w
    if trace:
        rec=dict(blocks={})
        for k,g in calls.items():
            rec['blocks'][k]=[]
            for _ in range(3):
                t.fill_(-1)
                g.replay()
                assert torch.equal(out,first) and t.min().item()>=0
                rec['blocks'][k].append(t.tolist())
    else:
        rec=measure(calls,seed+L+C,2,rounds=15)
        print(seed,H,E,L,C,f,[round(med(a)) for a in rec['us'].values()],flush=True)
    return dict(seed=seed,H=H,E=E,L=L,C=C,f=f,meta=meta,**rec)
if __name__=='__main__':
    mode=sys.argv[1]
    cases,seeds=specs(mode)
    folder=start(sys.argv[2],**hashes)
    for seed in seeds:
        random.Random(seed).shuffle(cases)
        for case in cases:save(folder,run(mode,seed,*case))
