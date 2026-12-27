from variant import load
from common import *
from itertools import accumulate,combinations
from model import mapping
def table(h,n):
    ids=mapping(36,h*n)
    def cost(pair,s):
        return 2*h-len({ids[j*n+(i-(s if j>=h//2 else 0))%n] for i in pair for j in range(h)})
    return {p:min((cost(p,s),s) for s in [0,1,3 if n==11 else 2])[1] for p in combinations(range(n),2)}
def trial(folder,modules,lookup,h,n,seed):
    rand=random.Random(seed*31+h+n)
    pair=sorted(rand.sample(range(n),2))
    lens=[rand.randrange(93,320) for _ in range(n)]
    pages=rand.randrange(604,921)
    for i in pair:lens[i]=16*pages-rand.randrange(16)
    torch.manual_seed(seed)
    ptr=[0]+list(accumulate((l+15)//16 for l in lens))
    q=torch.randn(n,4*h,128,device='cuda',dtype=DT)
    kv=torch.randn(ptr[-1],2,16,h,128,device='cuda',dtype=DT)
    ids=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    args=ids(ptr),torch.randperm(ptr[-1],device='cuda',dtype=torch.int32),ids([(l-1)%16+1 for l in lens]),4*h,h,128,16
    ref=reference(q,kv,args)
    buf=torch.empty(64*1024**2,device='cuda',dtype=torch.uint8)
    w=plan(args,buf=buf)
    assert w.m['info'][0]==n and not w.m['info'][-1]
    pool=[kv]+[kv.clone() for _ in range(3)]
    modes=['stock','one','extra','select','1K']
    def pick():
        if w._plan_info[-1] or w._plan_info[0]!=n:return 0
        long=tuple(i for i,x in enumerate(lens) if x>=maxlen/2)
        return lookup.get((h,n),{}).get(long,0)
    def invoke(mode):
        nonlocal maxlen
        w.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=64 if mode=='1K' else None)
        if mode=='select':
            maxlen=max(lens)
            s=pick()
        else:s=1 if mode=='one' else (3 if n==11 else 2) if mode=='extra' else 0
        w._cached_module=modules[min(s,2)]
        for v in pool:y=w.run(q,v)
        return y,s
    maxlen=0
    results={}
    for k in modes:
        y,s=invoke(k)
        if k=='stock':base=y.clone()
        results[k]=dict(err=error(y,ref),equal=torch.equal(y,base),s=s,info=list(w._plan_info))
        if k!='1K':assert results[k]['equal'] and results[k]['info']==w.m['info']
    us={k:[] for k in modes}
    orders=[]
    for i in range(16):
        rand.shuffle(modes)
        if i>=3:orders.append(modes[:])
        for k in modes:
            SYNC()
            t=time.perf_counter_ns()
            y,s=invoke(k)
            SYNC()
            dt=(time.perf_counter_ns()-t)/1e3
            if i>=3:us[k].append(dt)
            assert s==results[k]['s'] and error(y,ref)==results[k]['err']
            if k!='1K':assert torch.equal(y,base)
    print(seed,h,n,pair,results['select']['s'],[round(med(v)) for v in us.values()],flush=True)
    save(folder,dict(seed=seed,h=h,n=n,pair=pair,lens=lens,results=results,us=us,orders=orders))
if __name__=='__main__':
    orig,one,h1=load()
    _,extra,h2=load('extra')
    folder=start(sys.argv[1],one=h1,extra=h2)
    lookup={(h,n):table(h,n) for h in (4,6,8) for n in (72//h,72//h-1)}
    for seed in (89101,90107,91309,92411,93901,94421,95021,96113,97303,98411):
        cases=list(lookup)
        random.Random(seed).shuffle(cases)
        for h,n in cases:trial(folder,[orig,one,extra],lookup,h,n,seed)
