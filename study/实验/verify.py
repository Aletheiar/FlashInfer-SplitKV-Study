"""Rebuild the numerical evidence from the distributed dataset (standard library only)."""
from stats import *
from window import window,report
from check_dim import effect
from hashlib import sha256
import subprocess,sys
def files():
    count=0
    for p in Path('.').glob('*/env.json'):
        env=json.loads(p.read_text(encoding='utf8'))
        for name,expected in env['sha256'].items():
            q=Path(name)
            if not q.exists() or sha256(q.read_bytes()).hexdigest()!=expected:
                q=Path('revisions')/(expected[:8]+'-'+name+'.txt')
            assert sha256(q.read_bytes()).hexdigest()==expected,(p,q)
            count+=1
    print('SHA256 input file checks',count)

def timetables():
    data=[]
    def row(table,condition,values):
        data.append([table,condition,*values])
    def fmt(x):return f'{x:.1f}' if abs(x)>=.05 else '0.0'
    old=json.loads(Path('../前期记录/results/samples.json').read_text())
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
    ts=sel('track',n=9,x=0)[0]['traces']['0']
    overlap=min(min(a[2] for a in t if a[3]==0)-max(a[1] for a in t if a[3]==0) for t in ts)
    print('Minimum overlap in timer units',overlap)
    assert overlap>0
    choices=[]
    for h in (2,4,6,8,12):
        values=[]
        for d in [0,1,3]:
            z=sel('solo',H=h,d=d)
            values.append(fmt(gs(z,4-d if d else 1,d)))
            gains=[gs(z,s,0) for s in range(4)]
            opt=gains[choice(z[0])]
            choices.append([opt,gains[1],max(gains)-opt])
        row('T4',h,values)
    print('Rule, fixed shift, largest gap:',m(v[0] for v in choices),m(v[1] for v in choices),max(v[2] for v in choices))
    # T5 is a schematic. Check its address cardinality analogues in stats.audit.
    for h in [4,6,8,12]:
        z=sel('wall',H=h,kind='heavy')
        x=vs(z,'policy','auto')
        assert all(r['pick']=='shift' and not r['meta']['1K']['equal'] for r in z)
        a=[m(x),min(x),max(x)]+[gs(sel('wall',H=h,kind=k),'policy','auto') for k in ['flat','more','two']]+[gs(z,'1K','auto')]
        row('T6',h,[fmt(i) for i in a])
    for n,l,k in [(128,2048,'share'),(128,2048,'global'),(192,2048,'global'),(128,2048,'copy'),(128,512,'global')]:
        z=sel('local',n=n,L=l,kind=k)
        row('T7',f'{n}/{l}/{k}',[fmt(gs(z,key,'raw')) for key in ('first','quarter','gather','known')])
    for h,d,l in itertools.product((4,8,12),(1,3),(7680,12288)):
        a=effects('pairs',h,d,l)
        assert all(i>j for i,j in zip(a['4'],a['0']))
    for h,d,l in itertools.product((8,12),(1,3),(4096,16384)):
        a=effects('alias',h,d,l)
        assert min(diff(a[k],a['A']) for k in ('X','S'))>5
    with open('report_tables.csv','w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow(['table','case','v1','v2','v3','v4','v5','v6','v7'])
        for r in data:w.writerow(r+['']*(9-len(r)))

def sensitivity():
    result=[]
    for name in ('reuse','general','dimension'):
        grids=[(h,b,128,v) for h,b,v in window(name)] if name!='dimension' else [(h,3,e,effect(h,e)) for h in [8,12] for e in [128,64]]
        for threshold in (.4,.5,.6):
            scores=[];perseed=[];fixed=[];tp=tn=fp=fn=0
            for h,b,e,v in grids:
                assert m(v[16])>=5
                for d,vals in v.items():
                    if d==16:continue
                    pred=h*b*e*4*d<=33554432
                    observed=m(vals)>=m(v[16])*threshold
                    scores.append(pred==observed)
                    fixed.append((h*2*128*4*d<=33554432)==observed)
                    tp+=pred and observed
                    tn+=not pred and not observed
                    fp+=pred and not observed
                    fn+=not pred and observed
                    for a,q in zip(vals,v[16]):
                        if q>=5:perseed.append((a>=q*threshold)==pred)
            result.append([name,threshold,sum(scores),len(scores),tp,tn,fp,fn,sum(perseed),len(perseed),sum(fixed)])
    with open('sensitivity.csv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow('set threshold matches total TP TN FP FN individual_matches eligible_individual fixed_M2_E128_matches'.split())
        w.writerows(result)
    print('Threshold sensitivity',[sum(x[2] for x in result if x[1]==t) for t in (.4,.5,.6)])
if __name__=='__main__':
    if not __debug__:raise RuntimeError('Assertions required, do not pass -O')
    files()
    audit()
    for name in ['window.py','check_dim.py']:
        subprocess.run([sys.executable,'-B',name],check=True)
    timetables()
    sensitivity()
    from boundary_check import check
    check()
    print('Completed. Original trial files unchanged.')
