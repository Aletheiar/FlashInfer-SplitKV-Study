from predict import *
from check import *
from rule import *
def audit():
    out=[]
    for r in records('grid'):
        n=r['H']*r['T']
        assert r['pred']==sm_order(n)
        for i,a in enumerate(r['blocks']):
            sm=[b[0] for b in a]
            obs=[(sm.index(x),j) for j,x in enumerate(sm) if sm.index(x)!=j]
            out.append(dict(n=n,H=r['H'],T=r['T'],seed=r['seed'],rep=i,exact=sm==sm_order(n),pair=obs==pairs(n),simple=obs==[(j-36,j) for j in range(36,n)]))
    write('gridcheck',out)
    assert len(out)==808
    print('grid',len(set(a['n'] for a in out)),len(out),sum(x['n'] for x in out),*[sum(a[k] for a in out) for k in ('exact','pair','simple')],sum(a['n']>36 for a in out))
    out=[]
    for r in records('locations'):
        for k,bs in r['blocks'].items():
            for j,b in enumerate(bs):
                js=[i for i,a in enumerate(b) if a[3]==0]
                assert js==[h*r['T']+int(k)+x for h in range(r['H']) for x in range(2)]
                obs=sum(b[i][0]==b[z][0] and min(b[i][2],b[z][2])>max(b[i][1],b[z][1]) for i,z in combinations(js,2))
                assert r['meta'][k]['pairs']==obs
                out.append(dict(H=r['H'],T=r['T'],E=r['E'],pos=k,rep=j,observed=obs,exact=[t[0] for t in b]==sm_order(len(b))))
    write('loccheck',out)
    print('locations',len(out),sum(x['exact'] for x in out))
    pos,tests=[],[]
    for r in records('sweep'):
        h,t,e=r['H'],r['T'],r['E']
        groups=defaultdict(list)
        for k,v in r['us'].items():
            p=collisions(h,t,[int(k),int(k)+1])
            assert p==r['meta'][k]['pairs']
            groups[p].append(v)
            pos.append(dict(H=h,T=t,E=e,cold=r['cold'],seed=r['seed'],pos=k,pairs=p,us=med(v)))
        a,b=[[med(x) for x in zip(*groups[p])] for p in (2,0)]
        tests.append(dict(H=h,T=t,E=e,cold=r['cold'],seed=r['seed'],slow=med([100*(x/y-1) for x,y in zip(a,b)])))
    assert len(tests)==80
    write('positions',pos)
    write('slow',tests)
    summary(tests,['H','T','E','cold'],['slow'],'sweep_summary')
def summary(rows,keys,cols,file):
    d=defaultdict(list)
    for r in rows:d[tuple(r[k] for k in keys)].append(r)
    out=[]
    for k,g in sorted(d.items()):
        a=dict(zip(keys,k))
        for c in cols:
            vals=[x[c] for x in g]
            a.update({c:med(vals),c+'_min':min(vals),c+'_max':max(vals),c+'_wins':sum(v>0 for v in vals)})
        out.append(a)
        print(*k,' '.join(f'{a[c]:.2f}' for c in cols),f"[{a[cols[0]+'_min']:.2f},{a[cols[0]+'_max']:.2f}]")
    write(file,out)
def evaluate():
    rows=[]
    for r in records('eval'):
        h,t=r['H'],r['T']
        assert best(h,t)==r['k'] and all(r['meta'][k]['same'] for k in ('gap','half'))
        u=r['us']
        rows.append(dict(H=h,T=t,kind=r['kind'],seed=r['seed'],step=r['k'],D=r['dist'],save=-effect(r,'gap','stock'),old=-effect(r,'gap','half'),one=-effect(r,'1K','stock'),two=-effect(r,'2K','stock'),stock=med(u['stock']),gap=med(u['gap']),half=med(u['half'])))
    assert len(rows)==75
    write('wall',rows)
    summary(rows,['kind','H','T','step','D'],['save','old','one','two','stock','gap','half'],'wall_summary')
if __name__=='__main__':
    audit()
    evaluate()
    for name in ('pilot','test','trace','grid','sweep','locations','eval'):
        rs=list(records(name))
        print(name,len(rs),max(m['err'] for r in rs for m in r['meta'].values()))


