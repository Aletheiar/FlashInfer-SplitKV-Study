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
        assert env['sm']==36
        records=list(map(json.loads,f.with_name('raw.jsonl').read_text().splitlines()))
        for r in records:
            if 'err' in r:errors.append(r['err'])
            for x in r.get('meta',r.get('results',{})).values():errors.append(x['err'])
            assert r.get('equal',True)
            z=r.get('data',r)
            if 'us' in z:
                v=z['us'];n=21
                assert len(z['orders'])==n and all(sorted(o)==sorted(v) for o in z['orders'])
                assert all(len(a)==n and min(a)>0 and all(map(math.isfinite,a)) for a in v.values())
        sets[name]=records
    assert min(errors)>=0 and max(errors)<.002
    print('records',sum(map(len,sets.values())),'max error',max(errors))
    return sets
def audit(d):
    rows=[]
    with open('excluded.csv') as f:
        old={(int(v['S']),int(v['G'])) for v in csv.DictReader(f)}
    for name in ('scan','track','tail_track'):
        for r in d[name]:
            assert (r['S'],r['n']*r.get('h',1)) in old
    assert all((r['S'],r['n']+1) in old for r in d['tail_track'])
    expected={(s,g) for s in [8,16,24,32,36] for g in range(s+1,2*s+1)}-old
    assert {(r['S'],r['n']) for r in d['held']}==expected and len(expected)==len(d['held'])
    for r in d['held']:
        s=r['S']
        checks=[check_trace(s,t) for t in r['traces']]
        total,baseline,new=checks[0]
        assert len(checks)==5
        rows.append(dict(S=s,G=r['n'],pairs=total,periodic=baseline,model=new,complete=int(all(u==w for u,v,w in checks))))
    assert len(rows)==71 and sum(x['model'] for x in rows)==821 and all(x['complete'] for x in rows)
    for s in sorted({x['S'] for x in rows}):
        group=[x for x in rows if x['S']==s]
        print('Holdout S, shapes, pairs, periodic, model, all rounds:',s,len(group),
              *(sum(x[k] for x in group) for k in ('pairs','periodic','model','complete')))
    exact=sum(x['periodic']==x['pairs'] for x in rows)
    assert exact==17
    print('Periodic first-round exact shapes',exact)
    write('holdout',rows)
    print('holdout',len(rows),[sum(r[k] for r in rows) for k in ('pairs','periodic','model','complete')])
    for name in ['track','tail_track']:
        checks=[]
        for r in d[name]:
            for k,arr in r['data'].items():
                for t in arr:
                    checks.append(check_trace(r['S'],t))
                    if name=='tail_track':
                        a,b=t[r['meta'][k]['pos']],t[r['n']-1]
                        assert {a[3],b[3]}=={0,r['n']-1}
                        assert (a[0]==b[0])==bool(r['meta'][k]['expected'])
                        if a[0]==b[0]:assert max(a[1],b[1])<min(a[2],b[2])
        print(name,len(checks),'exact',sum(x==z for x,y,z in checks))
    final=[]
    raw=[]
    def row(study,cond,key,seed,val):
        raw.append(dict(study=study,cond=cond,key=key,seed=seed,value=val))
    for name in ('speed','tail_speed'):
        for r in d[name]:
            s,h,n=r.get('S',36),r.get('h',1),r.get('n',0)
            v=r.get('data',r)['us']
            seed=r['seed']
            if name=='speed':
                for k in ('1','4'):row(name,str(s),k,seed,effect(v,k,'0'))
            elif name=='tail_speed':
                for k in ('break','make','neutral'):
                    row(name,f'{s}/{n}',k,seed,-effect(v,k+'1',k+'0'))
    tests=[r for r in raw if r['study']=='tail_speed']
    assert len(tests)==75
    for r in tests:
        v=r['value']
        assert {'break':v<-5,'make':v>5,'neutral':abs(v)<=5}[r['key']]
    write('per_seed',raw)
    groups=defaultdict(list)
    for r in raw:groups[r['study'],r['cond'],r['key']].append(r['value'])
    for (name,c,k),a in sorted(groups.items()):
        assert len(a)==(5 if name=='tail_speed' else 3)
        final.append(dict(study=name,cond=c,key=k,median=med(a),low=min(a),high=max(a),positive=sum(x>0 for x in a),count=len(a)))
        print(name,c,k,*(round(x,2) for x in (med(a),min(a),max(a))))
    write('summary',final)
if __name__=='__main__':audit(load())
