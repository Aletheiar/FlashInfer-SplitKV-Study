"""No Q, KV or output movement: write sorted row numbers to FlashInfer's task table."""
from common import *
def trial(seed,n,L,kind):
    p=L//16
    torch.manual_seed(seed)
    q=torch.randn(n,32,128,device='cuda',dtype=DT)
    kv=torch.randn(n*p,2,16,8,128,device='cuda',dtype=DT)
    ids=torch.randperm(n*p,device='cuda',dtype=torch.int32).view(n,p)
    table=ids.clone()
    h=p*3//4
    for a in range(0,n,4):
        for i in range(a+1,a+4):
            kv.index_copy_(0,ids[i,:h].long(),kv.index_select(0,ids[a,:h].long()))
            if kind!='copy':table[i,:h]=ids[a,:h]
    if kind=='global':
        for i in range(1,n):
            kv.index_copy_(0,ids[i,:1].long(),kv.index_select(0,ids[0,:1].long()))
            table[i,0]=ids[0,0]
    inc=torch.randperm(n,device='cuda')
    q=q[inc]
    table=table[inc]
    ptr=torch.arange(n+1,device='cuda',dtype=torch.int32)*p
    tail=torch.full((n,),16,device='cuda',dtype=torch.int32)
    args=lambda t:(ptr,t.flatten(),tail,32,8,128,16)
    ref=reference(q,kv,args(ids[inc]))
    buf=torch.empty(32*1024**2,dtype=torch.uint8,device='cuda')
    calls,keep,meta={},{},{}
    base=None
    for key in ('raw','gather','first','quarter','fake','known'):
        planned=table.clone()
        w=plan(args(planned),buf=buf)
        assert w.m['info'][0]==n and not w.m['cap'] and not w.views[1].any() and not w.views[2].any()
        label=(inc//4).int() if key=='known' else table[:,{'first':0,'fake':p-1}.get(key,p//4)]
        dest=torch.empty_like(q)
        temp=torch.empty_like(q)
        y=torch.empty_like(q)
        def run():
            if key=='raw':w.run(q,kv,out=dest)
            elif key=='gather':
                index=torch.argsort(label,stable=True)
                torch.index_select(table,0,index,out=planned)
                torch.index_select(q,0,index,out=temp)
                w.run(temp,kv,out=y)
                dest.index_copy_(0,index,y)
            else:
                w.views[0].copy_(torch.argsort(label,stable=True))
                w.run(q,kv,out=dest)
        g=graph(run,2)
        if base is None:base=dest.clone()
        assert torch.equal(base,dest)
        calls[key]=g
        meta[key]=dict(**w.m,err=error(dest,ref),order=w.views[0].tolist())
        keep[key]=(w,dest,label,temp,y,planned)
    rec=measure(calls,seed+n+L,2,rounds=13)
    for k,(_,dst,*others) in keep.items():
        dst.fill_(float('nan'))
        calls[k].replay()
        assert torch.equal(base,dst)
    print(seed,n,L,kind,[round(med(v)) for v in rec['us'].values()],flush=True)
    return dict(seed=seed,n=n,L=L,kind=kind,inc=inc.tolist(),meta=meta,equal=True,**rec)
if __name__=='__main__':
    path=start(sys.argv[1])
    for s in (6089,9281,10657):
        cases=[(128,2048,k) for k in ('share','global','copy')]+[(192,2048,'global'),(128,512,'global')]
        random.Random(s).shuffle(cases)
        for n,l,k in cases:save(path,trial(s,n,l,k))
