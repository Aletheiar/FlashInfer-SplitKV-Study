import probe
hashes=probe.enable('hmove')
from common import *
from engine import make
train={'hot':'A'*24,'stream':'ABCD'*6}
rng=random.Random(182029)
hold={f'rand{i}':''.join(rng.sample('ABCD'*6,24)) for i in range(12)}
def run(s,h,c,phase):
    t=72//h
    heavy=(0,1,3,t//2,t//2+3)
    short=iter(([80]*30+[96]) if h==2 else ([112]*6+[160]))
    cap=4*c//h
    ls=[cap if j in heavy else next(short) for j in range(t)]
    ls[0]=2*cap
    del ls[1]
    q,kv,args=make(s,h,ls)
    assert kv.nbytes==(5*c+1248)*2048
    ref=reference(q,kv,args)
    q,tr=probe.padded(q,72,step=t//2)
    pool=dict(zip('ABCD',[kv]+[kv.clone() for _ in range(3)]))
    out=torch.empty_like(q)
    buf=torch.empty(32*1024**2,device='cuda',dtype=torch.uint8)
    seq=train if phase=='cal' else {**train,**hold}
    meta,keep,calls={},{},{}
    base=None
    for mode in ('row','group'):
        w=plan(args,buf=buf)
        assert w.m['cap']==cap and w.m['info'][0]==t
        keep[mode]=w
        if mode=='group':
            idx=torch.tensor(sorted(range(t),key=lambda j:j not in heavy),device='cuda')
            for v in w.views:v.copy_(v[idx])
        for n,st in seq.items():
            key=mode+'/'+n
            def func():
                for i in st:w.run(q,pool[i],out=out)
            g=graph(func,1)
            out.fill_(float('nan'))
            g.replay()
            if base is None:base=out.clone()
            assert torch.equal(out.view(torch.int16),base.view(torch.int16))
            meta[key]=dict(err=error(out,ref))
            calls[key]=g
    rec=measure(calls,s+c,24,rounds=13,pre=lambda k:calls[k].replay())
    print(s,c,[round(med(v),2) for v in rec['us'].values()],flush=True)
    return dict(seed=s,c=c+10000*h,H=h,seq=seq,meta=meta,size=kv.nbytes,**rec)
if __name__=='__main__':
    phase=sys.argv[1]
    d=start(sys.argv[2],**hashes)
    for s in ([168013,169003,170011] if phase=='cal' else [171007,172003,173021,174019,175013]):
        cases=[(h,c) for h in (2,6) for c in (720,1104,1344,1872)]
        random.Random(s).shuffle(cases)
        for h,c in cases:save(d,run(s,h,c,phase))
