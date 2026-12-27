from place import *
def test(folder,S,seed):
    torch.manual_seed(seed)
    h=16
    q=torch.randn(3,64,128,device='cuda',dtype=DT)
    p=640
    kv=torch.randn(32+p,2,16,h,128,device='cuda',dtype=DT)
    ids=lambda a:torch.tensor(a,device='cuda',dtype=torch.int32)
    pg=torch.randperm(p+32,device='cuda',dtype=torch.int32)
    x=pg[32:]
    # Uniform logical pages; near and far use exactly the same address set.
    source=x[:1].repeat(p)
    kv.index_copy_(0,x.long(),kv.index_select(0,source.long()))
    args=lambda a:(ids([0,16,32,p+32]),a,ids([16]*3),64,h,128,16)
    ref=reference(q,kv,args(pg))
    q,t=probe.padded(q,48)
    pool=[kv]+[kv.clone() for _ in range(3)]
    ws={}
    y=torch.empty_like(q)
    meta={}
    for f in [1,2,-2,4,-4]:
        m=pg.clone()
        m[32:]=x[::abs(f)].repeat_interleave(f) if f>0 else x[::abs(f)].repeat(abs(f))
        assert torch.equal(m[32:].unique(),x[::abs(f)].unique())
        assert torch.equal(kv.index_select(0,m.long()),kv.index_select(0,pg.long()))
        w=plan(args(m),off=True)
        ws[f]=w
        assert w.m['info'][0]==3
        w.run(q,kv,out=y)
    SYNC()
    g,handle=stream(S)
    st=torch.cuda.ExternalStream(int(handle))
    with torch.cuda.stream(st):
        def select(k):
            f,s=map(int,k.split('/'))
            torch.as_strided(q.view(torch.int32),(1,),(1,),storage_offset=1048575).fill_(s)
            return ws[f]
        def execute(w):
            for v in pool:w.run(q,v,out=y)
        base=None
        for f in ws:
            for s in (0,1):
                k=f'{f}/{s}'
                w=select(k)
                y.fill_(float('nan'))
                execute(w)
                if base is None:base=y.clone()
                assert torch.equal(y,base)
                meta[k]=dict(err=error(y,ref),pages=p//abs(f))
        a,b=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
        rng=random.Random(seed+S)
        us={k:[] for k in meta}
        order=list(us)
        orders=[]
        for i in range(25):
            rng.shuffle(order)
            if i>=4:orders.append(order[:])
            for k in order:
                w=select(k)
                a.record()
                for _ in range(3):execute(w)
                b.record()
                b.synchronize()
                if i>=4:us[k].append(a.elapsed_time(b)*1e3/12)
    SYNC()
    assert not int(d.cuStreamDestroy(handle)[0])
    assert not int(d.cuGreenCtxDestroy(g)[0])
    print(seed,S,[round(med(100*(1-v/u) for v,u in zip(us[f'{f}/1'],us[f'{f}/0'])),1) for f in ws],flush=True)
    save(folder,dict(seed=seed,S=S,meta=meta,equal=True,us=us,orders=orders))
if __name__=='__main__':
    path=start(sys.argv[2],**hashes)
    assert not trace
    for seed in [106501,107021,108109,109123,110231]:
        for s in random.Random(seed).sample([24,32],2):test(path,s,seed)
