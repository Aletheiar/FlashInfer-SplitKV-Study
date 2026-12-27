"""Python standard library. Run from the experiments directory. All effects use within-round ratios."""
from statistics import median as m
from pathlib import Path
from functools import lru_cache
import random,json,csv,math,itertools,os
os.chdir(Path(__file__).resolve().parent)
@lru_cache(None)
def read(name):return [json.loads(l) for l in open(name+'/raw.jsonl',encoding='utf8')]
def sel(name,**kw):return [r for r in read(name) if all(r[k]==v for k,v in kw.items())]
def gain(z,k,b):
    x,y=z['us'][str(k)],z['us'][str(b)]
    assert len(x)==len(y)
    return m(100*(1-i/j) for i,j in zip(x,y))
def gs(rows,k,b):return m(gain(z,k,b) for z in rows)
def vs(rows,k,b):return [gain(z,k,b) for z in rows]
def pairing(z,s):
    w=z['lens']
    return max(a+w[(i+s)%len(w)] for i,a in enumerate(w))
def choice(z):return min(range(4),key=lambda s:pairing(z,s))
def stats(a):
    return [round(v,2) for v in (min(a),m(a),max(a))]
def effects(name,H,d,L):
    rows=sel(name,H=H,d=d,L=L)
    assert len(rows)==3
    fracs=['0','2','4'] if name=='pairs' else list('AXSF')
    return {f:vs(rows,f+'/2',f+'/'+str(d)) for f in fracs}
def diff(u,v):return m(i-j for i,j in zip(u,v))
def audit():
    cases=dict(trace=12,track=12,move=36,layout=15,solo=45,pairs=36,alias=24,validate=65,wall=48,local=15,reuse=15,general=27,dimension=12)
    worst=0
    checks=0
    tracecount=0
    count=0
    for name,n in cases.items():
        env=json.loads(Path(name,'env.json').read_text())
        assert env['sm']==36 and env['l2']==33554432 and env['fi']=='0.7.6.post1'
        assert len(read(name))==n
        for z in read(name):
            if 'us' in z:
                keys=list(z['us'])
                rng=random.Random(z['shuffle'])
                for _ in range(z['warmup']):rng.shuffle(keys)
                for row in z['orders']:
                    rng.shuffle(keys)
                    assert keys==row
                for ts in z['us'].values():
                    assert all(0<x<math.inf for x in ts)
                    assert len(ts)==len(z['orders'])>=13
                    count+=len(ts)
            for v in z.get('meta',{'one':z}).values():
                worst=max(worst,v['err'])
                assert 0<=v['err']<.002
                checks+=1
            if name in ('local','pairs','alias','reuse','general','dimension'):assert z['equal']
            if name in ('validate','wall'):
                for key,v in z['meta'].items():
                    if key.endswith('shift'):
                        assert v['equal'] and z['meta'][key.replace('shift','auto')]['info']==v['info']
            if name=='local':
                for v in z['meta'].values():assert sorted(v['order'])==list(range(z['n']))
            if name=='alias':
                for k,v in z['meta'].items():assert v['pages']==z['L']//16*(1+(k[0]=='A'))
            if name in ('reuse','general','dimension'):
                for k,v in z['meta'].items():
                    assert v['pages']==(z.get('M',2)*z['L']//16)//(1+(k[0]!='A'))
                    if k[0]!='A':assert z['L']%(2*int(k.split('/')[0]))==0
            if name=='layout':
                n=72//z['H']
                assert len(z['lens'])==n
                assert set(z['traces'])==set('0123')
                for shift,records in z['traces'].items():
                    assert len(records)==9
                    for t in records:
                        assert len(t)==72 and len({v[0] for v in t})==36
                        assert all(v[1]<v[2] for v in t)
                        assert all(v[3]==(i+int(shift)*(i>=36))%n for i,v in enumerate(t))
                        assert all(t[j][0]==t[j+36][0] for j in range(36))
                        high={i for i,l in enumerate(z['lens']) if l>192}
                        predicted=sum((j+int(shift))%n in high for j in high)*z['H']//2
                        actual=sum(t[j][3] in high and t[j+36][3] in high for j in range(36))
                        assert predicted==actual
                        tracecount+=1
    print('Timing pairs individual observations',count,'error records',checks,'max err',worst,'layouts',tracecount)
    assert tracecount==540
    print('T9/10')
    for n in (9,10):
        for k,ts in sel('track',n=n,x=0)[0]['traces'].items():
            print(n,k,m(len({a[0] for a in t if a[3]==0}) for t in ts),stats(vs(sel('move',n=n,x=0),k,0)))
    print('predictions')
    pred=[]
    for h in (2,4,6,8,12):
        for d in (0,1,3):
            rows=sel('solo',H=h,d=d)
            a,b=(1,0) if d==0 else (4-d,d)
            s=choice(rows[0])
            v=vs(rows,a,b)
            pred.append(m(v))
            print(h,d,stats(v),'picked',s,round(gs(rows,s,0),2),'always 1',round(gs(rows,1,0),2))
    print('positive and >5',sum(v>0 for v in pred),sum(v>5 for v in pred))
    for name in ('pairs','alias'):
        print(name)
        levels=([4,8,12],[1,3],[7680,12288]) if name=='pairs' else ([8,12],[1,3],[4096,16384])
        for h,d,l in itertools.product(*levels):
            e=effects(name,h,d,l)
            print(h,d,l,[round(m(a),2) for a in e.values()], 'paired diff', [round(diff(e[k],e[b]),2) for k,b in ([('4','0')] if name=='pairs' else [('X','A'),('S','A'),('S','F')])])
    rows=sel('validate',label='mirror')
    for x,y in [('B9/auto','A8/auto'),('B9/shift','A8/auto'),('B9/fix','A8/auto'),('B9/1K','A8/1K'),('B10/auto','A9/auto'),('B10/auto','A9/shift'),('B10/shift','A9/shift'),('B10/1K','A9/1K')]:
        print(x,y,stats([-v for v in vs(rows,x,y)]))
    for n,l,k in [(128,2048,'share'),(128,2048,'copy'),(128,2048,'global'),(192,2048,'global'),(128,512,'global')]:
        rows=sel('local',kind=k,n=n,L=l)
        print(n,l,k,[(a,round(gs(rows,a,'raw'),2)) for a in rows[0]['us']],stats(vs(rows,'quarter','raw')))
    print('Wall')
    for h in (4,6,8,12):
        rows=sel('wall',H=h,kind='heavy')
        print(h,stats(vs(rows,'policy','auto')),round(gs(rows,'1K','auto'),2),[round(gs(sel('wall',H=h,kind=k),'policy','auto'),2) for k in ('flat','more','two')])
    with open('effects.csv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['test','seed','case','variant','baseline','median_us','pct_saved_vs_baseline'])
        for name in cases:
            for z in read(name):
                if 'us' not in z:continue
                label=' '.join(str(z[k]) for k in ('label','H','d','M','E','n','x','L','kind') if k in z)
                for k,v in z['us'].items():
                    base=next(iter(z['us']))
                    if name in ('general','reuse','dimension'):base='A/'+k.split('/')[1]
                    if name in ('pairs','alias'):base=k.split('/')[0]+'/'+str(z['d'])
                    if name=='validate' and z['label']=='mirror':base=('A8' if k.split('/')[0] in ('B9','A8') else 'A9')+'/auto'
                    w.writerow([name,z['seed'],label,k,base,m(v),gain(z,k,base)])
if __name__=='__main__':audit()
