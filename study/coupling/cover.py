import sys,probe
tracing=sys.argv[1]=='trace'
hashes=probe.enable('htrack' if tracing else 'hmove')
from common import *
from itertools import accumulate
A=[0,1,4,7,9]
def lengths(seed,c,rot):
    rng=random.Random(seed)
    slots=[rng.randint(57,160) for _ in range(18)]
    for j in A:slots[j+rot]=c
    slots[rot]=2*c
    del slots[rot+1]
    return slots
def inputs(seed,h,lens):
    torch.manual_seed(seed)
    ptr=[0,*accumulate((x+15)//16 for x in lens)]
    q=torch.randn(len(lens),h*4,128,device='cuda',dtype=DT)
    kv=torch.randn(ptr[-1],2,16,h,128,device='cuda',dtype=DT)
    ids=lambda x:torch.tensor(x,dtype=torch.int32,device='cuda')
    args=ids(ptr),torch.randperm(ptr[-1],device='cuda',dtype=torch.int32),ids([(x-1)%16+1 for x in lens]),4*h,h,128,16
    return q,kv,args
def run(seed,c,rot,cold):
    lens=lengths(seed,c,rot)
    q,kv,args=inputs(seed,4,lens)
    ref=reference(q,kv,args)
    q,tr=probe.padded(q,72)
    buf=torch.empty(32*1024**2,device='cuda',dtype=torch.uint8)
    pool=[kv]+[kv.clone() for i in range(3)] if cold else [kv]*4
    y=torch.empty_like(q)
    keep,calls,meta,bs={},{},{},{}
    base=None
    def pre(key):
        torch.as_strided(q.view(torch.int32),(1,),(1,),storage_offset=1048575).fill_(int(key.split('/')[1]))
    for mode in ('row','sorted'):
        w=plan(args,buf=buf)
        keep[mode]=w
        assert w.m['info'][0]==18 and w.m['cap']==c
        heavy=[j+rot for j in A]
        if mode=='sorted':
            idx=sorted(range(18),key=lambda j:j not in heavy)
            for v in w.views:v.copy_(v[torch.tensor(idx,device='cuda')])
            heavy=list(range(5))
        def runone():
            for v in pool[:1 if tracing else 4]:w.run(q,v,out=y)
        g=graph(runone,1)
        for s in (range(18) if mode=='row' else (0,9)):
            key=mode+'/'+str(s)
            pre(key)
            y.fill_(float('nan'))
            g.replay()
            if base is None:base=y.clone()
            assert torch.equal(y.view(torch.int16),base.view(torch.int16))
            meta[key]=dict(err=error(y,ref),pred=2*sum((j+s)%18 in heavy for j in heavy))
            calls[key]=g
            if tracing:
                bs[key]=[]
                for i in range(3):
                    tr.fill_(-1)
                    g.replay()
                    assert tr.min()>=0
                    bs[key].append(tr.tolist())
    result=dict(blocks=bs) if tracing else measure(calls,seed+c+rot,4,rounds=23,pre=pre)
    if not tracing:
        print(seed,c,rot,cold,[round(med(v),1) for v in result['us'].values()],flush=True)
    return dict(seed=seed,c=c,rot=rot,cold=cold,lens=lens,meta=meta,**result)
if __name__=='__main__':
    d=start(sys.argv[2],**hashes)
    for s in ([125047] if tracing else [126011,127031,128021,129023,130027]):
        cases=[(c,r,x) for c in (1536,3072,6144) for r in (0,2) for x in ([False] if tracing else [False,True])]
        random.Random(s).shuffle(cases)
        for case in cases:save(d,run(s,*case))
