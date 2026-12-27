"""Regenerate comparisons from recorded rounds. Python 3.10+, standard library."""
from pathlib import Path
import csv, json, math, random
from statistics import median as med
import wave_stats, locality_stats
from model import automatic

ROOT=Path(__file__).resolve().parent
def read(name):
    return json.loads((ROOT/name/'samples.json').read_text(encoding='utf8'))

def groups(name,**kw):
    rows=[g for r in read(name) for g in r.get('groups',[r]) if all(g[k]==v for k,v in kw.items())]
    assert len(rows)==3
    return rows

def values(g,key):
    return g['times'][key] if 'times' in g else g['meta'][key]['us']

def compare(rows,test,base,saving=False):
    def paired(g):
        x,y=values(g,test),values(g,base)
        assert len(x)==len(y)
        return med(((-100 if saving else 100)*(a/b-1)) for a,b in zip(x,y))
    p=list(map(paired,rows))
    return [*p,med(p)]

def validate():
    cases=0
    worst=0
    for name,seeds in [('limits',[251,509,997]),('neighbors',[1433,2039,2423]),('threshold',[361,659,1103])]:
        data=read(name)
        assert [r['seed'] for r in data]==seeds
        env=json.loads((ROOT/name/'env.json').read_text())
        assert [env[x] for x in ('sm','rounds','warmup','inner')]==[36,21,4,8]
        for r in data:
            for g in r.get('groups',[r]):
                seed=r['seed']
                if name=='limits':
                    keys=[f'{b}/{i}' for i in range(7,22) for b in (1,28,40)]
                    assert r['occupancy']=={'1':4,'28':3,'40':2}
                    assert r['identical'] and r['cubin']==data[0]['cubin']
                    assert r['registers']==254 and r['spills']==0
                elif name=='neighbors':
                    keys=[f'{b}/{i}' for b in ('shared','copy') for i in range(5)]
                    seed+=g['length']
                    assert sorted(g['incoming'])==list(range(192)) and g['equal']
                    assert all(not m['info'][-1] for m in g['meta'].values())
                else:
                    seed+=g['n']+g['k']*100
                    keys='extend new plus2k freeze extend1k new1k'.split()
                    m=g['meta']
                    old=m['new']['lengths'][:-1]
                    assert len(old)==g['n'] and sum(old)==16384 and old[0]==1024*g['k']
                    assert m['freeze']['lengths']==m['new']['lengths']==m['new1k']['lengths']==old+[1]
                    assert m['extend']['lengths']==m['extend1k']['lengths']==old[:-1]+[old[-1]+1]
                    for key in keys:
                        lengths=m[key]['lengths']
                        cap=1024 if key.endswith('1k') else automatic(old if key=='freeze' else lengths)[0]
                        assert m[key]['cap']==(cap if cap<max(lengths) else 0)
                assert list(g['times'])==list(g['meta'])==keys
                rng=random.Random(seed)
                assert len(g['order'])==21
                for i in range(25):
                    rng.shuffle(keys)
                    if i>=4:assert keys==g['order'][i-4]
                for key,ts in g['times'].items():
                    cases+=1
                    assert len(ts)==21 and all(0<t<math.inf for t in ts)
                    e=g['meta'][key]['max_abs']
                    assert 0<=e<.002
                    worst=max(e,worst)
    assert cases==339
    print('New cases (incl. seeds), max absolute error:',cases,worst)

def main():
    validate()
    for r in read('results')[:28]:
        if r['mode'] in ('auto','off'):print(r['shape'],r['mode'],round(med(r['times_us']),2))
    opt=read('optimization')[-1]['times_us']
    print('Optimization:',{k:round(med(v),4) for k,v in opt.items() if k.endswith(('_2224','_2048'))})
    wave=wave_stats.analyze(ROOT/'wave')
    for nw in (4,2):
        print('Equal',nw,[round(wave['equal'][f'w{nw}_t{i}'][1],2) for i in [9,10,18,19]])
        print('Skew',nw,[round(wave['skew'][f'w{nw}_{i}'][1],2) for i in [2224,2048]])
    print('Throughput relative to FA2',[round(v['fa2'][1]*100/v['v2_w2_1024'][1],2) for v in wave['main'].values()])
    obj=locality_stats.analyze(ROOT)
    assert locality_stats.report(*obj)==[(1792,24)]
    print('2K net and gross savings:',[(k[-2:],round(v[-1],2)) for k,v in obj[1].items() if k[1]==2048])
    out=[]
    def record(name,rows,test,base,saving=False,show=True):
        v=compare(rows,test,base,saving)
        out.append([name,test,base,'saving' if saving else 'change',*v])
        if show:print(name,test,base,' '.join(f'{a:+.2f}' for a in v))
        return v
    for b in (40,28,1):
        rows=groups('limits')
        expected=36*rows[0]['occupancy'][str(b)]//8+1
        steps={t:record('limits',rows,f'{b}/{t}',f'{b}/{t-1}',show=t in (10,14,19)) for t in range(8,22)}
        assert all(max(steps,key=lambda t:steps[t][i])==expected for i in range(3))
    for l in (512,2048):
        for ly in ('shared','copy'):
            for i in range(1,5):
                record(f'neighbors-{l}',groups('neighbors',length=l),f'{ly}/{i}',ly+'/0',True)
    for k in (4,13):
        for n in (7,8,9,10):
            rows=groups('threshold',k=k,n=n)
            for a,b in [('new','extend'),('freeze','extend'),('freeze','new'),('new1k','extend1k'),('new','plus2k')]:
                record(f'threshold-{k}-{n}',rows,a,b,show=n==8 or b=='extend')
    for name in ('delta','run'):
        for g in read(name):
            for m in g['meta'].values():
                assert 0<=m['max_abs']<.002 and len(m['us'])==25 and all(0<t<math.inf for t in m['us'])
    for m in ('auto','off','1K'):
        for base in ['extend1','extend2048']:
            a,b='new1/'+m,base+'/'+m
            rows=groups('delta')
            record('delta',rows,a,b)
            if m=='auto':print('slower rounds',sum(x>y for r in rows for x,y in zip(values(r,a),values(r,b))))
    for case in ('flat','skew','many','token'):
        rows=groups('run',case=case)
        for key in rows[0]['meta']:
            record('run-'+case,rows,key,'whole',show=case=='many' or key in ['long_alone','tail_alone','cap1k'])
    with (ROOT/'saved_us.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow('case variant seed1_us seed2_us seed3_us median_us'.split())
        for case in ('skew','many','flat'):
            rows=groups('run',case=case)
            for key in ('long_alone','tail_alone','cap1k'):
                saved=[med(a-b for a,b in zip(values(r,'whole'),values(r,key))) for r in rows]
                print('saved us',case,key,round(med(saved),1))
                w.writerow([case,key,*saved,med(saved)])
    with (ROOT/'paired.csv').open('w',newline='',encoding='utf8') as f:
        w=csv.writer(f)
        w.writerow('study test base sign seed1_pct seed2_pct seed3_pct median_pct'.split())
        w.writerows(out)
if __name__=='__main__':main()
