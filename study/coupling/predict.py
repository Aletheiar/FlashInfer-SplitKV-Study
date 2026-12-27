from statsutil import *
from statistics import mean
def depth(seq,i):
    prev=i-1
    while seq[prev]!=seq[i]:prev-=1
    return len(set(seq[j] for j in range(prev,i)))
def frac(st,size,cap=32):
    return sum(depth(st,i)*size<=cap*2**20 for i in range(len(st)))/len(st)
def combine(a,b,f):
    return [f*x+(1-f)*y for x,y in zip(a,b)]
def score(x):return 100*(1-x[1]/x[0])
def calc(cal='cal',hold='hold',file='pred'):
    a,b=list(records(cal)),list(records(hold))
    rows=[]
    for c in sorted(set(t['c'] for t in b)):
        def rate(l,n):
            return [med([med(r['us'][k+'/'+n]) for r in l if r['c']==c]) for k in ('row','group')]
        h,d=rate(a,'hot'),rate(a,'stream')
        ht,dt=rate(b,'hot'),rate(b,'stream')
        valid=[r for r in b if r['c']==c]
        for name,seq in valid[0]['seq'].items():
            if name in ('hot','stream'):continue
            assert all(r['seq'][name]==seq and r['size']==valid[0]['size'] for r in valid)
            v=valid[0]['size']
            f=frac(seq,v)
            g=sum(seq[i]==seq[i-1] for i in range(len(seq)))/len(seq)
            p=combine(h,d,f)
            adj=combine(h,d,g)
            hh=combine(ht,dt,f)
            obs=[-effect(r,'group/'+name,'row/'+name) for r in valid]
            tm=rate(b,name)
            rows.append(dict(c=c,size=v,seq=seq,name=name,f=f,g=g,pred=score(p),adj=score(adj),stream=score(d),concurrent=score(hh),obs=med(obs),lo=min(obs),hi=max(obs),p0=p[0],p1=p[1],t0=tm[0],t1=tm[1]))
            print(c,name,v/2**20,f,g,*[round(x,2) for x in (score(p),score(adj),med(obs),min(obs),max(obs))])
    write(file,rows)
    for k in ('pred','adj','stream','concurrent'):
        z=[abs(r[k]-r['obs']) for r in rows]
        print(k,len(z),mean(z),max(z))
    print('time MAPE',mean(abs(r['p'+k]/r['t'+k]-1)*100 for r in rows for k in ('0','1')))
    return rows
if __name__=='__main__':calc()

