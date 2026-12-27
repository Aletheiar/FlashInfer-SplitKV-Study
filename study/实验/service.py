"""Wall time of planning plus eight attention layers. Fixed shapes and reusable CUDA graphs."""
from rotation import load
from common import *
from itertools import accumulate
def shape(h,kind,seed):
    rng=random.Random(h*71+seed)
    n=72//h+(kind=='more')
    l=[rng.randrange(49,292) for _ in range(n)]
    if kind=='flat':l=[rng.randrange(635,1041) for _ in range(n)]
    else:
        l[0]=rng.randrange(9073,13769)
        if kind=='two':l[1]=rng.randrange(5900,8521)
    rng.shuffle(l)
    return l
def choose(h,lens):
    if len(lens)*h!=72:return 'auto'
    v=sorted(lens)
    return 'shift' if v[-1]>=4*v[-2] else 'auto'
def trial(seed,h,kind,orig,alt):
    lens=shape(h,kind,seed)
    torch.manual_seed(seed)
    ptr=[0]+list(accumulate((l+15)//16 for l in lens))
    q=torch.randn(len(lens),h*4,128,device='cuda',dtype=DT)
    kv=torch.randn(ptr[-1],2,16,h,128,device='cuda',dtype=DT)
    ids=lambda v:torch.tensor(v,device='cuda',dtype=torch.int32)
    args=ids(ptr),torch.randperm(ptr[-1],device='cuda',dtype=torch.int32),ids([(l-1)%16+1 for l in lens]),4*h,h,128,16
    ref=reference(q,kv,args)
    pool=[kv]+[kv.clone() for _ in range(3)]
    y=torch.empty_like(q)
    buf=torch.empty(32*1024**2,dtype=torch.uint8,device='cuda')
    ws,gs,meta={},{},{}
    pinned={}
    for k in ['auto','shift','1K']:
        w=plan(args,1024 if k=='1K' else None,buf=buf)
        w._cached_module=alt if k=='shift' else orig
        ws[k]=w
        pinned[k]=(w._qo_indptr_buf,w._paged_kv_indptr_buf,w._paged_kv_indices_buf,w._paged_kv_last_page_len_buf)
        def run():
            for z in pool:w.run(q,z,out=y)
        gs[k]=graph(run,2)
        if k=='auto':base=y.clone()
        meta[k]=dict(err=error(y,ref),equal=torch.equal(y,base),**w.m)
    assert meta['shift']['equal']
    modes=['auto','policy','1K','shift']
    def call(mode):
        t0=time.perf_counter_ns()
        key=choose(h,lens) if mode=='policy' else mode
        w=ws[key]
        w.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=64 if key=='1K' else None)
        gs[key].replay()
        SYNC()
        elapsed=(time.perf_counter_ns()-t0)/1e3
        assert list(w._plan_info)==meta[key]['info']
        assert torch.equal(pinned[key][0],w._qo_indptr_buf)
        assert error(y,ref)==meta[key]['err']
        if key!='1K':assert torch.equal(y,base)
        return elapsed
    for k in modes:
        y.fill_(float('nan'))
        call(k)
        assert error(y,ref)==meta[k if k!='policy' else 'auto']['err']
        if k!='1K':assert torch.equal(y,base)
    rng=random.Random(seed+h)
    us={k:[] for k in modes}
    orders=[]
    for i in range(21):
        rng.shuffle(modes)
        if i>=4:orders.append(modes[:])
        for k in modes:
            y.fill_(float("nan"))
            SYNC()
            v=call(k)
            if i>=4:us[k].append(v)
    print(seed,h,kind,choose(h,lens),[round(med(v)) for v in us.values()],flush=True)
    return dict(seed=seed,H=h,kind=kind,lens=lens,pick=choose(h,lens),meta=meta,us=us,orders=orders,shuffle=seed+h,warmup=4,div=1)
if __name__=='__main__':
    orig,alt,hashes=load()
    folder=start(sys.argv[1],**hashes)
    for seed in [8263,9323,10399]:
        cases=[(h,k) for h in (4,6,8,12) for k in ('heavy','flat','more','two')]
        random.Random(seed).shuffle(cases)
        for h,k in cases:save(folder,trial(seed,h,k,orig,alt))
