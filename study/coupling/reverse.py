from displace import *
def trial(s,c):
    ls=[c if j in (2,3,6,9,11) else 96 for j in range(18)]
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
    idx=args[1].clone()
    for i,x in enumerate(ls):
        if x>=c:
            idx[ptr[i]:ptr[i+1]]=idx[ptr[i]:ptr[i+1]].view(-1,c//16).flip(1).flatten()
    assert torch.equal(idx.sort()[0],args[1].sort()[0])
    rev=(args[0],idx,*args[2:])
    calls,keep,meta,prep={},{},{},{}
    base=None
    for mode in ('row','group'):
        ws=[plan(a,buf=buf) for a in (args,rev)]
        keep[mode]=ws
        for w in ws:
            assert w.m['cap']==c and w.m['info'][0]==18
            if mode=='group':
                order=torch.tensor(sorted(range(18),key=lambda j:j not in (2,3,6,9,11)),device='cuda')
                for v in w.views:v.copy_(v[order])
        timed=graph(lambda:ws[0].run(q,kv,out=y),1)
        for name,sequence in [('hot',[(0,0)]),('cold',[(0,0),(1,0),(2,0)]),('forward',[(0,0),(1,0)]),('reverseA',[(0,1),(1,0)]),('reverseB',[(0,0),(1,1)]),('both',[(0,1),(1,1)])]:
            key=mode+'/'+name
            def prepare():
                read(clear,sink)
                for j,layout in sequence:ws[layout].run(q,pool[j],out=y)
            g=graph(prepare,1)
            g.replay()
            y.fill_(float('nan'))
            timed.replay()
            if base is None:base=y.clone()
            assert torch.equal(y.view(torch.int16),base.view(torch.int16))
            meta[key]=dict(err=error(y,ref),seq=sequence)
            calls[key]=timed
            prep[key]=g
    rec=measure(calls,s+c,1,rounds=35,pre=lambda k:prep[k].replay())
    print(s,c,[round(med(v),1) for v in rec['us'].values()],flush=True)
    return dict(seed=s,c=c,size=kv.nbytes,meta=meta,**rec)
if __name__=='__main__':
    d=start(sys.argv[1],**hashes)
    for s in (154001,155011,156007,157013,158003,159013,160009):
        cases=[1024,1664,2048,2560,3584]
        random.Random(s).shuffle(cases)
        for c in cases:save(d,trial(s,c))
