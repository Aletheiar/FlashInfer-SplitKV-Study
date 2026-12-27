import probe
hashes=probe.enable()
from step import build
from common import *
from predict import *
if __name__=='__main__':
    d=start(sys.argv[1],**hashes)
    for seed in (79111,80021):
        cases=[(1,n,128) for n in range(1,73) if n not in (64,66,68,72)]+[(h,n//h,64) for n in (31,35,37,41,45,48,51,54,55,56,57,58,60,62,63,65,67,69,70,71) for h in (2,3,4,5,6,7,8) if n%h==0]
        random.Random(seed).shuffle(cases)
        for h,t,e in cases:
            q,kv,args,lens=build(seed,h,512,t,E=e,short=377)
            ref=reference(q,kv,args)
            q,tr=probe.padded(q,h*t)
            w=plan(args,off=True)
            assert w.m['info'][0]==t
            b=[]
            for i in range(4):
                tr.fill_(-1)
                y=w.run(q,kv)
                assert tr.min()>=0
                b.append(tr.tolist())
            save(d,dict(H=h,T=t,E=e,lens=lens,seed=seed,blocks=b,meta={'raw':dict(err=error(y,ref))},pred=sm_order(h*t)))

