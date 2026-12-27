"""Classify reuse with rules fixed in predict_reuse.md and predict_general.md."""
from stats import *
def window(name):
    for H,M in sorted({(r['H'],r.get('M',2)) for r in read(name)}):
        z=[r for r in read(name) if (r['H'],r.get('M',2))==(H,M)]
        assert len(z)==3
        ds=[int(k.split('/')[0]) for k in z[0]['us'] if k.endswith('/'+str(M)) and k[0]!='A']
        v={d:vs(z,f'{d}/{M}',f'A/{M}') for d in ds}
        yield H,M,v
def report(name,writer):
    hits=base=total=eligible=0
    for h,b,v in window(name):
        ref=m(v[16])
        ok=ref>=5
        eligible+=ok
        miss=[]
        for d,p in v.items():
            pred=d*h*b<=65536
            test=m(p)>=ref/2
            if ok and d!=16:
                hits+=pred==test
                base+=(d*h*2<=65536)==test
                total+=1
                if pred!=test:miss.append(d)
            writer.writerow([name,h,b,d,d*h*b/2048,*p,m(p),ok,pred,test,d==16])
        print(h,b,round(65536/(h*b)),[round(m(x),2) for x in v.values()],miss,ok)
    print(name,eligible,hits,total,base)
if __name__=='__main__':
    with open('window.csv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow('study heads long_rows distance nominal_MiB seed1_pct seed2_pct seed3_pct median_pct eligible predict observed calibration'.split())
        for name in ('reuse','general'):report(name,w)
