from policy import *
def test(mod,seed,r,prefix,trace):
    h=4
    ls=[1536+r]*3+[64]*15
    random.Random(seed).shuffle(ls)
    q,kv,args=make(seed,h,ls)
    ptr=args[0].tolist()
    rows=[a for a,n in zip(ptr,ls) if n>64]
    if prefix:
        for a in rows[1:]:args[1][a:a+96].copy_(args[1][rows[0]:rows[0]+96])
    if trace:q,tr=padded(q,108)
    pool=[kv]+[torch.randn_like(kv) for _ in range(0 if trace else 15)]
    ref=reference(q,pool[-1],args)
    w=plan(args,512)
    w._cached_module=mod
    t=table(w,ls)
    tasks=t['tasks']
    i0=[i for i,(a,b,c) in enumerate(tasks) if ls[a]>64 and b<3]
    i1=[i for i,(a,b,c) in enumerate(tasks) if b==3]
    i2=[i for i,(a,b,c) in enumerate(tasks) if ls[a]==64]
    assert list(map(len,[i0,i1,i2]))==[9,3,15]
    orders=dict(early=i0+i1+i2,late=i0+i2[6:9]+i2[:6]+i1+i2[9:])
    assert sorted(orders['late'])==list(range(27))
    copies={k:[x[o].clone() for x in w.views] for k,o in orders.items()}
    def setorder(k):
        for x,z in zip(w.views,copies[k]):x.copy_(z)
    y=torch.empty_like(q)
    def call():
        for a in pool:w.run(q,a,out=y)
    g=graph(call,1)
    expected=y.clone()
    bs={}
    for k in orders:
        setorder(k)
        if trace:tr.fill_(-1)
        g.replay()
        assert torch.equal(y.view(torch.int16),expected.view(torch.int16))
        if trace:
            assert tr.min()>=0
            bs[k]=tr.tolist()
    out=dict(seed=seed,r=r,prefix=prefix,ls=ls,tasks=tasks,perms=orders,err=error(y,ref))
    if trace:out.update(blocks=bs)
    else:out.update(measure(dict(early=g,late=g),seed+r,16,31,pre=setorder))
    return out
if __name__=='__main__':
    trmode=sys.argv[1]=='trace'
    _,mod,hs=load('diagnose' if trmode else 'plain')
    d=start(sys.argv[2],protocol=hashlib.sha256(Path('queue.md').read_bytes()).hexdigest(),**hs)
    cases=[(85701+i,r,p) for i in range(1 if trmode else 7) for p in (1536,0) for r in (64,256,384,512)]
    random.Random(1041).shuffle(cases)
    for z in cases:save(d,test(mod,*z,trmode))
