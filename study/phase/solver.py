from loader import load
from common import *
from rule import best,distance
from itertools import accumulate
def batch(h,kind,s):
    b=72//h
    rng=random.Random(991*h+s)
    m=3 if kind=='three' else 2
    n=b-m+1
    if kind in ('front12','back12','front17','back17'):n=int(kind[-2:])-1
    if kind in ('flat','wide','next'):n=b
    ls=[rng.randint(81,275) for i in range(n)]
    cap=None
    if kind=='flat':ls=[rng.randint(710,1210) for i in range(n)]
    elif kind in ('wide','next'):
        ls[0]=ls[8 if kind=='wide' else 1]=7031
    elif 'front' in kind or 'back' in kind:
        pos=0 if 'front' in kind else n-1
        cap=7168
        ls[pos]=2*cap-rng.randint(1,201)
    else:
        ls[rng.randrange(n)]=rng.randint(18621,20511) if m==3 else rng.randint(13521,15101)
    return ls,cap
def run(h,kind,s,mods):
    lens,cap=batch(h,kind,s)
    torch.manual_seed(s)
    ptr=[0,*accumulate((l+15)//16 for l in lens)]
    q=torch.randn(len(lens),4*h,128,device='cuda',dtype=DT)
    kv=torch.randn(ptr[-1],2,16,h,128,device='cuda',dtype=DT)
    ids=lambda x:torch.tensor(x,dtype=torch.int32,device='cuda')
    args=(ids(ptr),torch.randperm(ptr[-1],device='cuda',dtype=torch.int32),ids([(l-1)%16+1 for l in lens]),4*h,h,128,16)
    ref=reference(q,kv,args)
    pool=[kv]+[kv.clone() for i in range(3)]
    buf=torch.empty(48*1024**2,device='cuda',dtype=torch.uint8)
    y=torch.empty_like(q)
    graphs,ws,meta,expected,pinned={},{},{},{},{}
    choices={'stock':cap,'half':cap,'gap':cap,'1K':1024,'2K':2048}
    if cap:choices['auto']=None
    for key,c in choices.items():
        w=plan(args,c,buf=buf)
        w._cached_module=mods.get(key,mods['stock'])
        ws[key]=w
        pinned[key]=(w._qo_indptr_buf,w._paged_kv_indptr_buf,w._paged_kv_indices_buf,w._paged_kv_last_page_len_buf)
        def execute():
            for z in pool:w.run(q,z,out=y)
        graphs[key]=graph(execute,2)
        y.fill_(float('nan'))
        graphs[key].replay()
        expected[key]=y.clone()
        meta[key]=dict(err=error(y,ref),same=torch.equal(y,expected['stock']),**w.m)
    t=meta['stock']['info'][0]
    assert t==(int(kind[-2:]) if cap else 72//h),(kind,h,t)
    assert all(meta[k]['same'] and meta[k]['info']==meta['stock']['info'] for k in ('half','gap'))
    us={k:[] for k in choices}
    order=list(us)
    orders=[]
    rng=random.Random(s+h)
    for i in range(21):
        rng.shuffle(order)
        if i>=4:orders.append(order[:])
        for key in order:
            w=ws[key]
            c=choices[key]
            y.fill_(float('nan'))
            SYNC()
            now=time.perf_counter_ns()
            w.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=c//16 if c else None)
            graphs[key].replay()
            SYNC()
            v=(time.perf_counter_ns()-now)/1e3
            assert list(w._plan_info)==meta[key]['info'] and torch.equal(y,expected[key])
            if i>=4:us[key].append(v)
    k=best(h,t)
    print(h,kind,s,t,k,[round(med(a)) for a in us.values()],flush=True)
    return dict(seed=s,H=h,T=t,kind=kind,lens=lens,meta=meta,orders=orders,us=us,k=k,dist=distance(h,t,k))
def load_mods(folder):
    stock,gap,hashes=load('gap')
    _,half,hh=load('rotate')
    d=start(folder,**hashes,half=hh['instrumented'])
    return dict(stock=stock,gap=gap,half=half),d
if __name__=='__main__':
    mods,d=load_mods(sys.argv[1])
    for s in (88111,89041,90149,91249,92311):
        cases=[(h,'two') for h in (2,3,4,6,8)]+[(h,'three') for h in (2,4,6)]+[(4,x) for x in ('front12','back12','front17','back17','flat','wide','next')]
        random.Random(s).shuffle(cases)
        for case in cases:save(d,run(*case,s,mods))

