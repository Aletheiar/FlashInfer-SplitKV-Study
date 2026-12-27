from displace import *
def trial(s,c,short=96):
    ls=[c if j in (2,3,6,9,11) else short for j in range(18)]
    ls[2]=2*c
    del ls[3]
    q,kv,args=make(s,4,ls)
    ref=reference(q,kv,args)
    q,tr=probe.padded(q,72,step=9)
    pool=[kv,kv.clone(),kv.clone()]
    y=torch.empty_like(q)
    buf=torch.empty(32*1024**2,device='cuda',dtype=torch.uint8)
    clear=torch.randint(-8,9,(64*2**18,),device='cuda',dtype=torch.int32)
    sink=torch.empty(16384,device='cuda',dtype=torch.int32)
    ptr=args[0].tolist()
    def wrap(x):
        idx=args[1].clone()
        for i,z in enumerate(ls):
            if z>=c:
                a=idx[ptr[i]:ptr[i+1]].view(-1,c//16)
                a.copy_(a.flip(1) if x<0 else a.roll(-x//16,1))
        assert torch.equal(idx.sort()[0],args[1].sort()[0])
        a=(args[0],idx,*args[2:])
        w=plan(a,buf=buf)
        assert w.m['cap']==c and w.m['info'][0]==18
        order=torch.tensor(sorted(range(18),key=lambda j:j not in (2,3,6,9,11)),device='cuda')
        for v in w.views:v.copy_(v[order])
        return w,a
    w,hold=wrap(0)
    calls,keep,meta,prep={},{},{},{}
    base=None
    timed=graph(lambda:w.run(q,kv,out=y),1)
    X=((16384-26*short)//5-c)//16*16
    for x in [0,X//32*16,X-128,X,X+128,X+256,-1,-2,-3]:
        assert x<c and x>=-3
        first,a=wrap(x if x>=-1 else 0)
        keep[x]=first,a
        key=str(x)
        def prepare():
            read(clear,sink)
            first.run(q,kv,out=y)
            if x!=-2:w.run(q,pool[1],out=y)
            if x==-3:w.run(q,pool[2],out=y)
        g=graph(prepare,1)
        g.replay()
        y.fill_(float('nan'))
        timed.replay()
        if base is None:base=y.clone()
        assert torch.equal(y.view(torch.int16),base.view(torch.int16))
        meta[key]=dict(err=error(y,ref))
        calls[key]=timed
        prep[key]=g
    rec=measure(calls,s+c,1,rounds=35,pre=lambda k:prep[k].replay())
    print(s,c,X,[round(med(v),1) for v in rec['us'].values()],flush=True)
    return dict(seed=s,c=c,short=short,X=X,size=kv.nbytes,meta=meta,**rec)
if __name__=='__main__':
    d=start(sys.argv[1],**hashes)
    for s in (161009,162011,163019,164003,165001,166021,167017):
        cases=[1536,1792,1920,2176,2304]
        random.Random(s).shuffle(cases)
        for c in cases:save(d,trial(s,c))
