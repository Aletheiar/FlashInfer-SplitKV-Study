from place import *
from model import mapping
# Original rows 0 and n-1 are long. Move only the task index for row 0.
CASES=[(36,56),(36,67),(32,51),(24,37),(16,28)]
def test(folder,S,n,seed):
    torch.manual_seed(seed)
    lens=[16384]+[128]*(n-2)+[16384,1]
    q=torch.randn(n+1,4,128,device='cuda',dtype=DT)
    ptr=[0]+list(accumulate((x+15)//16 for x in lens))
    kv=torch.randn(ptr[-1],2,16,1,128,device='cuda',dtype=DT)
    ids=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    ptr,pages,tails=ids(ptr),torch.randperm(ptr[-1],device='cuda',dtype=torch.int32),ids([16]*n+[1])
    def args(j):return ptr[:j+1],pages if j>n else pages[:-1],tails[:j],4,1,128,16
    ref=reference(q,kv,args(n+1))
    q,t=probe.padded(q,n+1)
    y=torch.empty_like(q)
    a,b=mapping(S,n)[-1],mapping(S,n+1)[n-1]
    assert a!=b and min(a,b)>0
    loc={'break':a,'make':b,'neutral':0}
    work={};tables={};meta={}
    pool=[kv]+[kv.clone() for _ in range(3)]
    for j in (n,n+1):
        w=plan(args(j),off=True)
        assert w.m['info'][0]==j and not w.m['info'][-1]
        assert w.views[1].count_nonzero()==w.views[2].count_nonzero()==0
        work[j]=w
        for label,i in loc.items():
            p=list(range(j))
            p[0],p[i]=p[i],p[0]
            k=label+str(j-n)
            tables[k]=ids(p)
            meta[k]=dict(pos=i,rows=j,expected=int(mapping(S,j)[n-1]==i))
    SYNC()
    if S<36:
        g,handle=stream(S)
        st=torch.cuda.ExternalStream(int(handle))
    else:st=torch.cuda.Stream()
    def select(k):
        j=meta[k]['rows']
        work[j].views[0].copy_(tables[k])
        return j
    def execute(j):
        for z in pool:work[j].run(q[:j],z,out=y[:j])
    with torch.cuda.stream(st):
        data={}
        base=None
        for k,m in meta.items():
            j=select(k)
            y.fill_(float('nan'))
            execute(j)
            if base is None:base=y[:n].clone()
            assert torch.equal(y[:n],base)
            m['err']=error(y[:j],ref[:j])
            if trace:
                data[k]=[]
                for _ in range(5):
                    t.fill_(-1)
                    work[j].run(q[:j],kv,out=y[:j])
                    z=t[:j].cpu()
                    assert z.min()>=0 and z[:,2].gt(z[:,1]).all() and z[:,3].tolist()==tables[k].tolist()
                    z[:,1:3]-=z[:,1].min()
                    data[k].append(z.tolist())
        if not trace:
            a1,b1=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            rng=random.Random(seed+S+n)
            us={k:[] for k in meta}
            order=list(us)
            orders=[]
            for r in range(25):
                rng.shuffle(order)
                if r>=4:orders.append(order[:])
                for k in order:
                    j=select(k)
                    a1.record()
                    for _ in range(3):execute(j)
                    b1.record()
                    b1.synchronize()
                    if r>=4:us[k].append(a1.elapsed_time(b1)*1000/12)
            data=dict(us=us,orders=orders)
    SYNC()
    if S<36:
        assert not int(d.cuStreamDestroy(handle)[0])
        assert not int(d.cuGreenCtxDestroy(g)[0])
    if trace:print(S,n,loc,[(k,int(v[0][meta[k]['pos']][0]==v[0][n-1][0])) for k,v in data.items()],flush=True)
    else:print(seed,S,n,[round(med(100*(x/y-1) for x,y in zip(us[k+'1'],us[k+'0'])),2) for k in loc],flush=True)
    save(folder,dict(seed=seed,n=n,S=S,lens=lens,meta=meta,equal=True,data=data))
if __name__=='__main__':
    folder=start(sys.argv[2],**hashes)
    for seed in ([79201] if trace else [79201,80557,81701,82501,83701]):
        cases=CASES[:]
        random.Random(seed).shuffle(cases)
        for s,n in cases:test(folder,s,n,seed)
