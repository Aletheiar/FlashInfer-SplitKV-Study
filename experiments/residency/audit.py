"""Offline independent reconstruction. Run in residency with Python >=3.10, no -O."""
import json,csv,hashlib
from pathlib import Path
from statistics import median as med
from collections import Counter,defaultdict
def rec(d):
    return list(map(json.loads,Path(d,'raw.jsonl').read_text().splitlines()))
def write(name,rows):
    with open(name+'.csv','w',newline='',encoding='utf8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]))
        writer.writeheader();writer.writerows(rows)
def predict(n):
    return [j for i in range(0,n,36) for j in sorted(range(min(36,n-i)),key=lambda x:x//2%3)]
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def verify():
    assert __debug__
    for d,n in dict(release=396,refill=441,hold=28,native=112,remap=448,arrivals=8,swap=56,confirm=30).items():
        env=json.loads(Path(d,'env.json').read_text())
        if d=='release':assert sha('observe.cu')==env['sha256']['observe.cu']
        if 'protocol' in env:assert sha(dict(hold='blind',confirm='confirm',arrivals='queue',swap='queue')[d]+'.md')==env['protocol']
        data=rec(d)
        assert len(data)==n,(d,len(data))
        for r in data:
            if 'err' in r:assert r['err']<.002
            if 'meta' in r:
                for k,t in r['meta'].items():assert t['err']<.002
            for obj in [r,r.get('event',{})]:
                if 'us' not in obj or not isinstance(obj['us'],dict):continue
                assert all(len(x)==len(obj['orders']) and min(x)>0 for x in obj['us'].values())
                assert all(sorted(x)==sorted(obj['us']) for x in obj['orders'])
def boundary():
    c=defaultdict(Counter);count=0
    for r in rec('release'):
        a=r['cta']; R=r['occ']; b=36*R
        if r['kind']==2:
            m=r['mark']
            slow=[z for j,z in enumerate(a[:-1]) if j%36!=m]
            assert len(a)==b+1 and a[-1][0]==a[m][0]
            assert min(z[2] for z in a[m:b:36])<=a[-1][1]<min(z[2] for z in slow)
            count+=1
        else:
            for j,(z,y) in enumerate(zip(a,predict(r['n']),strict=True)):
                c[R][('before' if j<b else 'after',z[0]==y)]+=1
    print('CUDA release',count)
    rows=[]
    for R,x in sorted(c.items()):
        rows.append(dict(R=R,initial=x['before',True],wrong=x['before',False],later=x['after',True],miss=x['after',False]))
    print(rows);write('capacity',rows)
    m=defaultdict(Counter)
    target=defaultdict(list)
    for r in rec('refill'):
        a=r['cta']; sm=a[-1][0]
        v=m[r['cnt']]
        v['total']+=1;v['target']+=sm==a[r['m']][0]
        v['first']+=sm==min(a[:-1],key=lambda x:x[2])[0]
        # Post hoc: treat tied timestamps as a set, not a tie-breaking prediction.
        first=min(x[2] for x in a[:-1])
        candidates=[x[0] for x in a[:-1] if x[2]==first]
        v['ties']+=len(candidates)>1
        v['covered']+=sm in candidates
        target[r['cnt'],r['L']].append(sm==a[r['m']][0])
    assert len(target)==9 and all(len(a)==49 for a in target.values())
    for k,a in sorted(target.items()):
        print('FA2 refill (shortened, length)',k,sum(a),'/',len(a))
    print('FA2 refill',dict(m))
def trace():
    rows=[]
    for name in ('native','remap'):
        for r in rec(name):
            a=r['blocks']; cap=r['plan']['cap']; h=r['h']
            ls=r['lens'];t=r['plan']['tasks'];n=len(a)
            assert [x[0] for x in a[:72]]==predict(72)
            for j,z in enumerate(a):
                k=(j%len(t))*h+j//len(t) if r['op']=='stock' else j
                if r['op']=='mirror' and j>=36:k=n-1-(j-36) if j<72 else j-36
                assert z[3:5]==t[k//h][:2] and (r['op']=='stock' or z[5]==k%h)
            p=[(j,u[0],u[1],u[2]) for j,u in enumerate(a) if ls[u[3]]>1600]
            sm=Counter(x[1] for x in p)
            rows.append(dict(seed=r['seed'],h=h,cap=cap,op=r['op'],sort=r['sort'],sm=len(sm),queued=sum(j>=72 for j,*_ in p),spread=(max(x[2] for x in p)-min(x[2] for x in p))/1000))
    write('placements',rows)
    for op,s in [('stock',0),('plain',1)]:
        u=[x for x in rows if x['cap']==640 and x['op']==op and x['sort']==s]
        print(op,[med(x[k] for x in u) for k in ('sm','queued','spread')])
    for r in rec('arrivals'):
        for k,z in r['blocks'].items():
            assert [a[0] for a in z[:72]]==predict(72)
            assert [i for i,b in enumerate(z) if b[4]==3]==list(range(36,48) if k=='early' else range(72,84))
    u=[]
    for r in rec('swap'):
        a=r['us'];b=r['perms']
        assert sorted(b['early'])==sorted(b['late'])==list(range(27))
        assert [j for j in range(27) if b['early'][j]!=b['late'][j]]==[9,10,11,18,19,20]
        u.append(dict(seed=r['seed'],prefix=r['prefix'],r=r['r'],gain=100*med(1-x/y for x,y in zip(a['early'],a['late']))))
    write('swapgain',u)
    for p in [1536,0]:
        print('Swap gain',p,[round(med(x['gain'] for x in u if x['prefix']==p and x['r']==n),2) for n in [64,256,384,512]])
def results(name):
    rows=[];err=0
    for r in rec(name):
        err=max(err,max(z['err'] for z in r['meta'].values()))
        a='new' if name=='hold' else 'deploy'
        cap='640' if name=='hold' else '512'
        if r['prefix'] or name=='hold':assert r['meta'][a]['cap']==int(cap)
        for timing in ['wall','event']:
            obj=r if timing=='wall' else r['event']
            v={k:med(t) for k,t in obj['us'].items()}
            best,bk=min((u,k) for k,u in v.items() if k.isdigit() or k=='stock')
            x=dict(seed=r['seed'],prefix=r['prefix'],h=r['h'],timing=timing,base=v['stock'],ours=v[a],best=best,winner=bk)
            for col,k in [('default','stock'),('fixed',cap),('tuned',bk),('sorted','onlysort'),('transposed','onlyhead'),('mirror','rev'),('constant','const')]:
                if k in v:x[col]=100*(1-v[a]/v[k])
            rows.append(x)
    write(name+'_seeds',rows)
    print(name,'max error',err)
    for p in sorted({x['prefix'] for x in rows}|{-1}):
        for t in ['wall','event']:
            u=[x for x in rows if x['timing']==t and (x['prefix']==p or p==-1 and x['prefix'])]
            print(p,t,len(u),*[f"{k}={med(x[k] for x in u):.2f}({sum(x[k]>0 for x in u)})" for k in list(u[0])[8:]])
if __name__=='__main__':
    verify();boundary();trace()
    for name in ['hold','confirm']:results(name)
