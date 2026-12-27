from resource_api import stream,d
import probe,sys
mode=sys.argv[1]
trace=mode=='track'
hashes=probe.enable('htrack' if trace else 'hmove')
from common import *
from itertools import accumulate
def run(folder,seed,h,n,row,S,offsets,L=13312):
    torch.manual_seed(seed)
    lens=[256]*n
    lens[row]=L
    q=torch.randn(n,h*4,128,device='cuda',dtype=DT)
    ptr=[0]+list(accumulate(x//16 for x in lens))
    kv=torch.randn(ptr[-1],2,16,h,128,device='cuda',dtype=DT)
    ids=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    args=ids(ptr),torch.randperm(ptr[-1],device='cuda',dtype=torch.int32),ids([16]*n),4*h,h,128,16
    ref=reference(q,kv,args)
    q,t=probe.padded(q,n*h)
    w=plan(args,off=True)
    assert w.m['info'][0]==n
    pool=[kv]+[kv.clone() for _ in range(3)]
    def pre(k):
        torch.as_strided(q.view(torch.int32),(1,),(1,),storage_offset=1048575).fill_(int(k))
    out=torch.empty_like(q)
    pre(0)
    w.run(q,kv,out=out)
    base=out.clone()
    err=error(base,ref)
    SYNC()
    if S<36:
        g,handle=stream(S)
        st=torch.cuda.ExternalStream(int(handle))
    else:st=torch.cuda.Stream()
    with torch.cuda.stream(st):
        def execute():
            for z in pool:w.run(q,z,out=out)
        data={}
        for k in offsets:
            pre(k)
            out.fill_(float('nan'))
            execute()
            assert torch.equal(out,base)
            if trace:
                data[str(k)]=[]
                for _ in range(7):
                    t.fill_(-1)
                    w.run(q,kv,out=out)
                    z=t.cpu()
                    assert z.min()>=0 and z[:,2].gt(z[:,1]).all()
                    assert z[:,3].tolist()==[(i+(k if j>=h//2 else 0))%n for j in range(h) for i in range(n)]
                    z[:,1:3]-=z[:,1].min()
                    data[str(k)].append(z.tolist())
        if not trace:
            events=torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            us={str(k):[] for k in offsets}
            rng=random.Random(seed+h+n+S+row)
            order=list(us)
            orders=[]
            for r in range(25):
                rng.shuffle(order)
                if r>=4:orders.append(order[:])
                for k in order:
                    pre(k)
                    a,b=events
                    a.record()
                    for _ in range(4):execute()
                    b.record()
                    b.synchronize()
                    if r>=4:us[k].append(a.elapsed_time(b)*1000/16)
            data=dict(orders=orders,us=us)
    SYNC()
    if S<36:
        assert not int(d.cuStreamDestroy(handle)[0])
        assert not int(d.cuGreenCtxDestroy(g)[0])
    if trace:print(S,n,row,[(k,len(set(x[0] for x in a[0])),len(set(x[0] for x in a[0] if x[3]==row))) for k,a in data.items()],flush=True)
    else:print(S,n,row,[round(med(v)) for v in us.values()],flush=True)
    save(folder,dict(seed=seed,h=h,n=n,row=row,L=L,S=S,err=err,equal=True,offsets=offsets,plan=w.m,data=data))
if __name__=='__main__':
    folder=start(sys.argv[2],**hashes)
    cases=[(8,8,0,s,[0,1,4]) for s in (32,36)]
    for seed in ([71129] if trace else [71129,72307,73517]):
        random.Random(seed).shuffle(cases)
        for case in cases:run(folder,seed,*case)
