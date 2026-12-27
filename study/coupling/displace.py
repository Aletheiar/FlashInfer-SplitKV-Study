import probe
hashes=probe.enable('hmove')
from common import *
from engine import make
import triton
import triton.language as tl
@triton.jit
def _read(x,y,BLOCK: tl.constexpr):
    bid=tl.program_id(0)
    z=tl.load(x+bid*BLOCK+tl.arange(0,BLOCK))
    tl.store(y+bid,tl.sum(z,axis=0))
def read(x,y):
    assert x.numel()%1024==0 and y.numel()>=x.numel()//1024
    _read[(x.numel()//1024,)](x,y,BLOCK=1024)
def run(s,c,ps,steps):
    ls=[c if j in (2,3,6,9,11) else 96 for j in range(18)]
    ls[2]=2*c
    del ls[3]
    q,kv,args=make(s,4,ls)
    ref=reference(q,kv,args)
    q,tr=probe.padded(q,72,step=9)
    pool=[kv,kv.clone(),kv.clone()]
    y=torch.empty_like(q)
    buf=torch.empty(32*1024**2,device='cuda',dtype=torch.uint8)
    a=torch.randint(-9,10,(5*2**18,),device='cuda',dtype=torch.int32)
    b=a.clone()
    clear=torch.randint(-8,9,(64*2**18,),device='cuda',dtype=torch.int32)
    sink=torch.empty(16384,device='cuda',dtype=torch.int32)
    read(a,sink)
    assert torch.equal(sink[:a.numel()//1024],a.view(-1,1024).sum(1).int())
    calls,keep,meta,prep={},{},{},{}
    base=None
    for mode in ('row','group'):
        w=plan(args,buf=buf)
        assert w.m['cap']==c and w.m['info'][0]==18
        keep[mode]=w
        if mode=='group':
            idx=torch.tensor(sorted(range(18),key=lambda j:j not in (2,3,6,9,11)),device='cuda')
            for v in w.views:v.copy_(v[idx])
        timed=graph(lambda:w.run(q,kv,out=y),1)
        for p in ps:
            size=int(p*2**18)
            for depth in steps:
                for same in (True,False):
                    name=f'{mode}/{p}/{depth}/{int(same)}'
                    def prepare():
                        read(clear,sink)
                        w.run(q,kv,out=y)
                        read(a[:size],sink)
                        w.run(q,pool[0 if depth==1 else 1],out=y)
                        if depth==3:w.run(q,pool[2],out=y)
                        read((a if same else b)[:size],sink)
                    g=graph(prepare,1)
                    g.replay()
                    y.fill_(float('nan'))
                    timed.replay()
                    if base is None:base=y.clone()
                    assert torch.equal(y.view(torch.int16),base.view(torch.int16))
                    meta[name]=dict(err=error(y,ref),bytes=kv.nbytes*depth+4*size*(1 if same else 2))
                    calls[name]=timed
                    prep[name]=g
    result=measure(calls,s+c,1,rounds=31,pre=lambda k:prep[k].replay())
    print(s,c,[round(med(v),2) for v in result['us'].values()],flush=True)
    return dict(seed=s,c=c,ps=ps,steps=steps,size=kv.nbytes,meta=meta,**result)
if __name__=='__main__':
    d=start(sys.argv[1],**hashes)
    for s in (149011,150041,151051,152003,153017):
        cases=[1024,1152,1280,1408]
        random.Random(s).shuffle(cases)
        for c in cases:save(d,run(s,c,[1.5,3,5],[2] if c!=1152 else [1,2,3]))
