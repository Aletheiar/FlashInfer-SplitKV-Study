"""Permute only FlashInfer's three task arrays. No query/output movement."""
from common import *
def fill(seed,n,L,same,kind,ratio=.75):
    torch.manual_seed(seed)
    assert n%4==0 and L%16==0
    p=L//16
    q=torch.randn(n,32,128,device='cuda',dtype=DT)
    kv=torch.randn(n*p,2,16,8,128,device='cuda',dtype=DT)
    pages=torch.randperm(n*p,device='cuda',dtype=torch.int32).view(n,p)
    alias=pages.clone()
    h=int(p*ratio)
    for a in range(0,n,4):
        for b in range(a+1,a+4):
            end=h
            src=pages[a,:end]
            kv.index_copy_(0,pages[b,:end].long(),kv.index_select(0,src.long()))
            alias[b,:end]=src
    if kind=='rand':
        inc=torch.randperm(n,device='cuda')
    else:
        gap=int(kind)
        inc=torch.tensor([4*(a+i)+j for a in range(0,n//4,gap) for j in range(4) for i in range(gap)],device='cuda')
    q=q[inc]
    ptr=torch.arange(n+1,device='cuda',dtype=torch.int32)*p
    tail=torch.full((n,),16,device='cuda',dtype=torch.int32)
    args=lambda v:(ptr,v[inc].flatten().contiguous(),tail,32,8,128,16)
    return q,kv,args(alias if same else pages),reference(q,kv,args(pages)),inc.tolist()
def reorder(w,order,inc,seed=23):
    views=w.views
    tasks=list(zip(*[a.tolist() for a in views]))
    assert all(a[1]==0 for a in tasks)
    if order=='row':return
    elif order=='tile':idx=sorted(range(len(tasks)),key=lambda i:tasks[i][2])
    elif order=='group':idx=sorted(range(len(tasks)),key=lambda i:inc[tasks[i][0]]//4)
    elif order=='mixed':idx=sorted(range(len(tasks)),key=lambda i:(inc[tasks[i][0]]//4,tasks[i][2]))
    elif order=='random':
        idx=list(range(len(tasks)))
        random.Random(seed).shuffle(idx)
    else:raise ValueError(order)
    index=torch.tensor(idx,device='cuda',dtype=torch.int64)
    for v in views:v.copy_(v.index_select(0,index))
    assert list(zip(*[a.tolist() for a in views]))==[tasks[i] for i in idx]
def run(seed,n,L,shared,kind,ratio,spec,rounds=15):
    q,kv,args,ref,inc=fill(seed,n,L,shared,kind,ratio)
    rec=dict(n=n,L=L,seed=seed,shared=shared,kind=kind,ratio=ratio,inc=inc)
    meta,gs,keep,check={},{},{},{}
    buf=torch.empty(256*1024**2,device='cuda',dtype=torch.uint8)
    for cap,order in spec:
        k=f'{cap}/{order}'
        w=plan(args,cap,buf=buf)
        reorder(w,order,inc,seed)
        y=torch.empty_like(q)
        gs[k]=graph(lambda:w.run(q,kv,out=y),2)
        check.setdefault(cap,y)
        assert torch.equal(check[cap],y)
        meta[k]=dict(**w.m,err=error(y,ref))
        keep[k]=(w,y)
    res=measure(gs,seed+n+L,2,rounds=rounds)
    for k,(_,y) in keep.items():
        y.fill_(float('nan'))
        gs[k].replay()
        assert error(y,ref)==meta[k]['err']
    print(seed,n,L,shared,kind,ratio,[round(med(v)) for v in res['us'].values()],flush=True)
    return dict(**rec,meta=meta,bitwise=True,**res)
if __name__=='__main__':
    folder=start(sys.argv[1])
    spec=[(0,'row'),(0,'group')]+[(c,o) for c in (1024,512,256) for o in ('row','tile','mixed','random')]
    for kind,shared in [('32',True),('32',False),('rand',True),('1',True)]:
        save(folder,run(5383,128,2048,shared,kind,.75,spec,rounds=11))
