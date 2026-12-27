"""Exact-input crossover using the original planner, a sorted planner and interchangeable executors."""
from common import *
from loader import load
from itertools import accumulate
from probe import padded
def modules(trace=False):
    stock,rev,hashes=load('record' if trace else 'mirror')
    if trace:return {'stock':stock,'rev':rev},hashes
    from altload import load as other
    _,opp,ha=other('opposite')
    _,one,hb=other('rotate')
    return {'stock':stock,'rev':rev,'opp':opp,'one':one},dict(**hashes,opp=ha['instrumented'],one=hb['instrumented'])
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
def run(mods,seed,h,lens,kind,cold=True,trace=False,steps=8,rounds=17):
    q,kv,args=make(seed,h,lens)
    ref=reference(q,kv,args)
    if trace:q,tr=padded(q,72)
    pool=[kv]+[kv.clone() for _ in range(3)] if cold else [kv]*4
    buf=torch.empty(48*1024**2,device='cuda',dtype=torch.uint8)
    y=torch.empty_like(q)
    cfg={'stock':(False,'stock',None),'sort':(True,'stock',None),'rev':(False,'rev',None),'both':(True,'rev',None)}
    if not trace:cfg.update(one=(False,'one',None),opp=(False,'opp',None),sortedOpp=(True,'opp',None),k1=(False,'stock',64),k2=(False,'stock',128))
    wrappers,meta,graphs,keep,bs,pinned={},{},{},{},{},{}
    def do_plan(k):
        w=wrappers[k]
        sort,op,cap=cfg[k]
        w._jit_module=mods['rev' if sort else 'stock']
        w.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=cap)
        w._jit_module=None
        w._cached_module=mods[op]
    for k,(sort,op,cap) in cfg.items():
        w=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
        wrappers[k]=w
        do_plan(k)
        t=table(w,lens)
        if k=='stock':
            orig=t
            assert t['info'][0]*h==72,t
        if cap is None:
            expected=sorted(orig['tasks'],key=lambda x:-x[2]) if sort else orig['tasks']
            assert t['tasks']==expected and t['info']==orig['info'],(k,t,orig)
        pinned[k]=(w._qo_indptr_buf,w._paged_kv_indptr_buf,w._paged_kv_indices_buf,w._paged_kv_last_page_len_buf)
        def execute():
            for i in range(1 if trace else steps):w.run(q,pool[i%4],out=y)
        g=graph(execute,1)
        y.fill_(float('nan'))
        g.replay()
        graphs[k]=g
        keep[k]=y.clone()
        same=torch.equal(y.view(torch.int16),keep['stock'].view(torch.int16))
        assert same or cap is not None
        meta[k]=dict(**t,err=error(y,ref),same=same)
        if trace and op=='rev':
            bs[k]=[]
            for j in range(4):
                tr.fill_(-1)
                g.replay()
                assert tr.min()>=0
                bs[k].append(tr.tolist())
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
        rec=dict(us=us,orders=orders)
        print(seed,h,kind,cold,[round(med(v)) for v in us.values()],flush=True)
    return dict(seed=seed,h=h,lens=lens,kind=kind,cold=cold,steps=steps,meta=meta,**rec)
if __name__=='__main__':
    mods,hsh=modules()
    d=start(sys.argv[1],**hsh)
    for rot in (0,2):
        ls=[1536 if i in [j+rot for j in (0,1,4,7,9)] else 96 for i in range(18)]
        ls[rot]=3072
        del ls[rot+1]
        save(d,run(mods,131009,4,ls,str(rot),False))

