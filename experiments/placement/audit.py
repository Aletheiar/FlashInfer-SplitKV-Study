"""Sections 1–4. Within-round latency changes against the same input."""
from stats import *
def audit():
    for name,n in dict(move=36,track=12,validate=65).items():
        assert len(read(name))==n
        for r in read(name):
            keys=list(r['us'])
            rng=random.Random(r['shuffle'])
            for _ in range(r['warmup']):rng.shuffle(keys)
            for order in r['orders']:
                rng.shuffle(keys)
                assert keys==order
            for v in r['us'].values():
                assert len(v)==len(r['orders']) and all(0<t<math.inf for t in v)
            for k,v in r.get('meta',{'self':r}).items():
                assert 0<=v['err']<.002
                if k.endswith('shift'):
                    assert v['equal'] and v['info']==r['meta'][k.replace('shift','auto')]['info']

    early=json.loads(Path('../baseline/threshold/samples.json').read_text())
    changes=[]
    for seed in early:
        case,=[r for r in seed['groups'] if r['k']==13 and r['n']==9]
        changes.append(m(100*(x/y-1) for x,y in zip(case['times']['new'],case['times']['extend'])))
    assert len(changes)==3 and round(m(changes),1)==-12.3
    print('Previous measurement, 9 to 10:',round(m(changes),1))

def timetables():
    data=[]
    def row(table,condition,values):
        data.append([table,condition,*values])
    def fmt(x):return f'{x:.1f}' if abs(x)>=.05 else '0.0'
    old=json.loads(Path('../baseline/results/samples.json').read_text())
    for i in range(0,28,7):
        a,b=[m(r['times_us']) for r in old[i:i+2]]
        row('T1',old[i]['shape'],[f'{a:.2f}',f'{b:.2f}',fmt(100*(1-b/a))])
    for name in ['A8','A9']:
        target='B9' if name=='A8' else 'B10'
        rows=sel('validate',label='mirror')
        v=[-x for x in vs(rows,target+'/auto',name+'/auto')]
        row('T2',name,[fmt(x) for x in (m(v),min(v),max(v))])
    for n,s in [(9,1),(9,8),(10,4),(10,9)]:
        ts=sel('track',n=n,x=0)[0]['traces']
        counts=[]
        for k in (0,s):
            assert len(ts[str(k)])==12
            sizes={len({v[0] for v in t if v[3]==0}) for t in ts[str(k)]}
            assert len(sizes)==1
            counts.append(next(iter(sizes)))
        a=[-v for v in vs(sel('move',n=n,x=0),s,0)]
        row('T3',f'{n} shift {s}',counts+[fmt(v) for v in (m(a),min(a),max(a))])
    nine=sel('track',n=9,x=0)[0]['traces']
    for shift,expected in [('0',432),('1',0)]:
        assert len(nine[shift])==12
        same=0
        for t in nine[shift]:
            assert len(t)==72
            for u,v in zip(t[:36],t[36:]):
                assert u[0]==v[0] and max(u[1],v[1])<min(u[2],v[2])
                same+=u[3:5]==v[3:5]
        assert same==expected
        print('Same table entry in 432 concurrent pairs, shift',shift,same)
    ts=nine['0']
    overlap=min(min(a[2] for a in t if a[3]==0)-max(a[1] for a in t if a[3]==0) for t in ts)
    print('Minimum overlap in timer units',overlap)
    assert overlap>0
    def ratio(t):
        long=[a for a in t if a[3]==0]
        return (min(a[2] for a in long)-max(a[1] for a in long))/(max(a[2] for a in t)-min(a[1] for a in t))
    print('Median common overlap / scan span (%)',100*m(ratio(t) for t in ts))
    rows=sel('validate',label='mirror')
    for numerator,denominator in [('B9/1K','A8/1K'),('B10/1K','A9/1K'),('B9/fix','A8/auto'),('B9/shift','A8/auto'),('B10/auto','A9/shift')]:
        values=[-x for x in vs(rows,numerator,denominator)]
        row('control',numerator+' vs '+denominator,[fmt(m(values))])
    for entry in data:print(*entry)
    with open('report_tables.csv','w',newline='',encoding='utf8') as f:
        csv.writer(f).writerows(data)

if __name__=='__main__':
    audit()
    timetables()
