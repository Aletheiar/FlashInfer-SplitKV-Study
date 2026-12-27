"""Exact-input crossover using the original planner, a sorted planner and interchangeable executors."""
from common import *
from loader import load
from itertools import accumulate
from probe import padded
def modules(trace=False):
    s,p,h=load('diagnose' if trace else 'plain')
    _,m,g=load('record' if trace else 'mirror')
    if trace:return dict(stock=s,plain=p,mirror=m),dict(plain=h,mirror=g)
    import importlib.util,loader
    spec=importlib.util.spec_from_file_location("old","../coupling/patch.py")
    old=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(old)
    prev=loader.probe
    loader.probe=old
    try:_,v,z=load("mirror")
    finally:loader.probe=prev
    return dict(stock=s,plain=p,mirror=m,old=v),dict(plain=h,mirror=g,old=z)
def make(seed,h,lens):
    torch.manual_seed(seed)
    ptr=[0,*accumulate((x+15)//16 for x in lens)]
    q=torch.randn(len(lens),h*4,128,device='cuda',dtype=DT)
    kv=torch.randn(ptr[-1],2,16,h,128,device='cuda',dtype=DT)
    ids=lambda x:torch.tensor(x,dtype=torch.int32,device='cuda')
    args=ids(ptr),torch.randperm(ptr[-1],device='cuda',dtype=torch.int32),ids([(x-1)%16+1 for x in lens]),4*h,h,128,16
    return q,kv,args
def table(w,lens):
    plan=list(map(int,w._plan_info))
    t=plan[0]
    def read(i,n):return w._int_workspace_buffer[plan[i]:plan[i]+4*n].view(torch.int32).tolist()
    cap=read(9,1)[0] if plan[-1] else 0
    rows,qtiles,tiles=[read(i,t) for i in (4,5,6)]
    assert not any(qtiles)
    def pages(i,j):return (min(cap,lens[i]-j*cap)+15)//16 if cap else (lens[i]+15)//16
    return dict(info=plan,cap=cap,tasks=[[i,j,pages(i,j)] for i,j in zip(rows,tiles)])
def run(mods,seed,h,lens,kind,cfg,cold=True,trace=False,steps=8,rounds=17,prefix=0):
    q,kv,args=make(seed,h,lens)
    ptr=args[0].tolist()
    rows=[a for a,n in zip(ptr,lens) if n>=prefix]
    if prefix:
        assert len(rows)>1 and prefix%16==0
        for a in rows[1:]:args[1][a:a+prefix//16].copy_(args[1][rows[0]:rows[0]+prefix//16])
    distinct=args[1].unique().numel()
    pool=[kv]+[torch.randn_like(kv) for _ in range(steps-1)] if cold else [kv]*steps
    ref=reference(q,pool[-1],args)
    if trace:q,tr=padded(q,4096)

    buf=torch.empty(96*1024**2,device='cuda',dtype=torch.uint8)
    y=torch.empty_like(q)
    wrappers,meta,graphs,keep,bs,pinned={},{},{},{},{},{}
    def do_plan(k):
        w=wrappers[k]
        sort,op,cap=cfg[k]
        w._jit_module=mods['plain' if sort else 'stock']
        w.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=cap//16 if cap else None)
        w._jit_module=None
        w._cached_module=mods[op]
    for k,(sort,op,cap) in cfg.items():
        w=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
        wrappers[k]=w
        do_plan(k)
        t=table(w,lens)
        base='stock' if cap is None else str(cap)
        if base!=k:
            orig=meta[base]
            expected=sorted(orig['tasks'],key=lambda x:-x[2]) if sort else orig['tasks']
            assert t['tasks']==expected and t['info']==orig['info'],(k,t,orig)
        pinned[k]=(w._qo_indptr_buf,w._paged_kv_indptr_buf,w._paged_kv_indices_buf,w._paged_kv_last_page_len_buf)
        def execute():
            for i in range(1 if trace else steps):w.run(q,pool[i],out=y)
        g=graph(execute,1)
        y.fill_(float('nan'))
        g.replay()
        graphs[k]=g
        keep[k]=y.clone()
        same=torch.equal(y.view(torch.int16),keep['stock'].view(torch.int16))
        assert torch.equal(y.view(torch.int16),keep[base].view(torch.int16))
        meta[k]=dict(**t,err=error(y,ref),same=same)
        if trace and op!='stock':
            bs[k]=[]
            for j in range(4):
                tr.fill_(-1)
                g.replay()
                a=tr[:t['info'][0]*h]; assert a.min()>=0
                bs[k].append(a.tolist())
    if trace:rec=dict(blocks=bs)
    else:
        order=list(cfg)
        us={k:[] for k in cfg}
        orders=[]
        rng=random.Random(seed+len(lens))
        for i in range(4+rounds):
            rng.shuffle(order)
            if i>=4:orders.append(order[:])
            for k in order:
                y.fill_(float('nan'))
                SYNC()
                start_ns=time.perf_counter_ns()
                if k=='deploy':assert dispatch(h,lens,prefix)==cfg[k]
                do_plan(k)
                graphs[k].replay()
                SYNC()
                v=(time.perf_counter_ns()-start_ns)/1000
                assert torch.equal(y.view(torch.int16),keep[k].view(torch.int16))
                assert list(wrappers[k]._plan_info)==meta[k]['info']
                if i>=4:us[k].append(v)
        for k,w in wrappers.items():assert table(w,lens)['tasks']==meta[k]['tasks']
        rec=dict(us=us,orders=orders,event=measure(graphs,seed+21,steps,rounds))
        print(seed,h,kind,cold,[round(med(v)) for v in us.values()],flush=True)
    return dict(seed=seed,h=h,distinct=distinct,prefix=prefix,lens=lens,kind=kind,cold=cold,steps=steps,meta=meta,**rec)


def dispatch(h,ls,shared):
    # CPU knows shared prompt length (tokens), no page-table download.
    # This is an opt-in policy only for the benchmarked FA2 path.
    if 72<=h*len(ls)<=96 and h in (2,4,8) and shared>=1024:
        hi=max(ls)
        m=h*sum(x>=shared for x in ls)
        if 8<=m<=20 and shared>=hi*.75 and hi<=2560:
            return (1,'plain',512)
    return (0,'stock',None)
def testset():
    for i in range(6):
        for h,m,top,n in [(2,10,2240,88),(4,16,1536,80),(8,16,1664,96),(4,12,2048,92)]:
            seed=931130+103*i+n
            rng=random.Random(seed)
            ls=[rng.randint(top-96,top) for _ in range(m//h)]+[rng.randint(33,96) for _ in range((n-m)//h)]
            rng.shuffle(ls)
            yield seed,h,ls,top-128
            if h==4 and m==12:yield seed,h,ls,0
if __name__=='__main__':
    mods,hsh=modules()
    d=start(sys.argv[1],protocol=hashlib.sha256(Path('confirm.md').read_bytes()).hexdigest(),**hsh)
    cases=list(testset())
    random.Random(918214).shuffle(cases)
    for seed,h,ls,p in cases:
        cfg={'stock':(0,'stock',None)}
        cfg.update({str(k):(0,'stock',k) for k in range(128,2305,128)})
        cfg.update(deploy=dispatch(h,ls,p),onlysort=(1,'stock',512),onlyhead=(0,'plain',512),rev=(1,'mirror',512))
        save(d,run(mods,seed,h,ls,'confirm',cfg,steps=24,rounds=23,prefix=p))
