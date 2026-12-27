from pathlib import Path
import json,csv,hashlib,math
from model import mapping,count
from statistics import median as med
from collections import defaultdict
from itertools import combinations
def write(name,rows):
    with open(name+'.csv','w',encoding='utf8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def effect(v,k,b):
    return med(100*(1-x/y) for x,y in zip(v[k],v[b]))
def check_trace(s,t):
    ids=[x[0] for x in t]
    assert len(set(ids[:s]))==s and len(set(ids))==s and all(x[2]>x[1] for x in t)
    pred=mapping(s,len(ids))[s:]
    actual=[ids.index(x) for x in ids[s:]]
    return (len(actual),sum(i==j for i,j in enumerate(actual)),sum(i==j for i,j in zip(actual,pred)))
def load():
    sets={}
    errors=[]
    for f in sorted(Path('.').glob('*/env.json')):
        name=f.parent.name
        env=json.loads(f.read_text())
        for file,sha in env['sha256'].items():assert hashlib.sha256(Path(file).read_bytes()).hexdigest()==sha,(name,file)
        records=list(map(json.loads,f.with_name('raw.jsonl').read_text().splitlines()))
        for r in records:
            if 'err' in r:errors.append(r['err'])
            for x in r.get('meta',r.get('results',{})).values():errors.append(x['err'])
            assert r.get('equal',True)
            z=r.get('data',r)
            if 'us' in z:
                v=z['us'];n=13 if name in ('policy','order_speed') else 21
                assert len(z['orders'])==n and all(sorted(o)==sorted(v) for o in z['orders'])
                assert all(len(a)==n and min(a)>0 and all(map(math.isfinite,a)) for a in v.values())
        sets[name]=records
    assert min(errors)>=0 and max(errors)<.002
    print('records',sum(map(len,sets.values())),'max error',max(errors))
    return sets
def audit(d):
    old=set();rows=[]
    for name in ['scan','track','flip_track','tail_track','order_track','policy']:
        for r in d[name]:
            s=r.get('S',36);k=r.get('h',1)*r['n']
            old.add((s,k))
            if name=='tail_track':old.add((s,k+1))
    expected={(s,g) for s in [8,16,24,32,36] for g in range(s+1,2*s+1)}-old
    assert {(r['S'],r['n']) for r in d['held']}==expected and len(expected)==len(d['held'])
    for r in d['held']:
        s=r['S']
        checks=[check_trace(s,t) for t in r['traces']]
        total,baseline,new=checks[0]
        assert len(checks)==5
        rows.append(dict(S=s,G=r['n'],pairs=total,periodic=baseline,model=new,complete=int(all(u==w for u,v,w in checks))))
    write('holdout',rows)
    print('holdout',len(rows),[sum(r[k] for r in rows) for k in ('pairs','periodic','model','complete')])
    for name in ['track','flip_track','tail_track','order_track']:
        checks=[]
        for r in d[name]:
            for k,arr in r['data'].items():
                for t in ([arr] if name=='order_track' else arr):
                    checks.append(check_trace(r['S'],t))
                    if name=='tail_track':
                        a,b=t[r['meta'][k]['pos']],t[r['n']-1]
                        assert {a[3],b[3]}=={0,r['n']-1}
                        assert (a[0]==b[0])==bool(r['meta'][k]['expected'])
                        if a[0]==b[0]:assert max(a[1],b[1])<min(a[2],b[2])
                    if name=='flip_track':
                        assert len({x[0] for x in t if x[3]==r['row']})==count(r['S'],r['h'],r['n'],r['row'],int(k))
        print(name,len(checks),'exact',sum(x==z for x,y,z in checks))
    final=[]
    raw=[]
    def row(study,cond,key,seed,val):
        raw.append(dict(study=study,cond=cond,key=key,seed=seed,value=val))
    for name in ('speed','flip_speed','tail_speed','order_speed','policy','mask','distance'):
        for r in d[name]:
            s,h,n=r.get('S',36),r.get('h',1),r.get('n',0)
            v=r.get('data',r)['us']
            seed=r['seed']
            if name=='speed':
                for k in ('1','4'):row(name,str(s),k,seed,effect(v,k,'0'))
            elif name=='flip_speed':
                x,y=r['offsets']
                c=[count(s,h,n,r['row'],k) for k in [x,y]]
                cond=f'{h}/{n}/{r["row"]}/{s}/{x}/{y}/{c[0]}/{c[1]}'
                row(name,cond,'gain',seed,effect(v,str(y),str(x)))
            elif name=='tail_speed':
                for k in ('break','make','neutral'):
                    row(name,f'{s}/{n}',k,seed,-effect(v,k+'1',k+'0'))
            elif name=='order_speed':
                groups=defaultdict(list)
                m=mapping(s,h*n)
                assert len(v)==n*(n-1)//2
                for key,a in v.items():
                    i,j=map(int,key.split('-'))
                    c=2*h-len({m[t*n+b] for b in (i,j) for t in range(h)})
                    groups[c].append(med(a))
                for c,arr in groups.items():row(name,str(h),f'{c}/{len(arr)}',seed,med(arr))
                if 0 in groups:row(name,str(h),'penalty',seed,100*(med([v for c,a in groups.items() if c for v in a])/med(groups[0])-1))
            elif name=='policy':
                assert all(r['results'][k]['equal'] for k in ['select','one','extra','stock'])
                a=mapping(36,h*n)
                def score(k):return 2*h-len({a[j*n+(u-(k if j>=h//2 else 0))%n] for u in r['pair'] for j in range(h)})
                assert r['results']['select']['s']==min([0,1,3 if n==11 else 2],key=score)
                for k in ('one','extra','select','1K'):row(name,f'{h}/{n}',k,seed,effect(v,k,'stock'))
            else:
                for f in ([1,2,4,8] if name=='mask' else [1,2,-2,4,-4]):
                    row(name,str(s),str(f),seed,effect(v,f'{f}/1',f'{f}/0'))
    write('per_seed',raw)
    groups=defaultdict(list)
    for r in raw:groups[r['study'],r['cond'],r['key']].append(r['value'])
    for (name,c,k),a in sorted(groups.items()):
        assert len(a)==(10 if name=='policy' else 5 if name in ('tail_speed','distance','mask') else 3)
        final.append(dict(study=name,cond=c,key=k,median=med(a),low=min(a),high=max(a),positive=sum(x>0 for x in a),count=len(a)))
        print(name,c,k,*(round(x,2) for x in (med(a),min(a),max(a))))
    write('summary',final)
if __name__=='__main__':audit(load())
