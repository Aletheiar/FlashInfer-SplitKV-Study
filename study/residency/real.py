import probe
hs=probe.enable('htrack')
from trial import *
if __name__=='__main__':
    d=start(sys.argv[1],**hs)
    for L in (2048,512,128):
        for m in (0,1,7,12,23,26,35):
            for cnt in (2,1,0):
                ls=[L]*73
                for j in range(cnt):ls[m+36*j]=32
                q,kv,args=make(1881,1,ls)
                ref=reference(q,kv,args)
                q,tr=padded(q,73)
                w=plan(args,off=True)
                assert table(w,ls)['info'][0]==73
                for r in range(9):
                    tr.fill_(-1)
                    o=w.run(q,kv)
                    a=tr.tolist()
                    assert [p[3] for p in a]==list(range(73))
                    if r>=2:save(d,dict(L=L,m=m,cnt=cnt,r=r,err=error(o,ref),cta=a))
