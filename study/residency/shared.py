"""Exact-input crossover using the original planner, a sorted planner and interchangeable executors."""
from common import *
from loader import load
from itertools import accumulate
from probe import padded
def modules(trace=False):
    s,p,h=load('diagnose' if trace else 'plain')
    _,m,g=load('record' if trace else 'mirror')
    return dict(stock=s,plain=p,mirror=m),dict(plain=h,mirror=g)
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

def options(caps=(),extra=()):
    c=dict(stock=(0,'stock',None),sort=(1,'stock',None),heads=(0,'plain',None),front=(1,'plain',None),pair=(1,'mirror',None))
    for x in caps:
        c[str(x)]=(0,'stock',x)
        if x in extra:
            c['F'+str(x)]=(1,'plain',x)
            c['P'+str(x)]=(1,'mirror',x)
    return c

if __name__=='__main__':
    mods,hsh=modules()
    cfg=options([128,256,384,512,768,1024,1536,2048],[256,512,768])
    d=start(sys.argv[1],cfg=cfg,**hsh)
    for h in [2,4,8]:
        for l,m,s in [(768,32,64),(1024,32,32),(1536,32,64),(2048,24,64),(3072,24,64),(4096,16,64),(1024,16,64)]:
            ls=[l]*(m//h)+[s]*((72-m)//h)
            random.Random(l*7+h).shuffle(ls)
            save(d,run(mods,4411+l,h,ls,str((l,m,s)),cfg,steps=12,rounds=13,prefix=l-32))
