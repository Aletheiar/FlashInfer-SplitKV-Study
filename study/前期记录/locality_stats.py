"""Offline audit. A positive percentage means lower elapsed time."""
import argparse, csv, json, math, random
from pathlib import Path
from statistics import median

SPECS={'locality':(256,[3323,5507,7393],[512,1024,1536,2048]),
       'holdout':(192,[8219,9341,10601],[768,1280,1792,2560]),
       'fraction':(192,[12203,13577,14267],[2560])}

def load(folder,kind):
    n,seeds,lengths=SPECS[kind]
    env=json.loads((folder/'env.json').read_text())
    assert [env[k] for k in ['sm','L2','inner','rounds','warmup']]==[36,33554432,2,17,3]
    records=json.loads((folder/'samples.json').read_text())
    expected=[]
    for seed in seeds:
        sizes=lengths.copy()
        random.Random(seed).shuffle(sizes)
        expected.extend((seed,l) for l in sizes)
    assert [(r['seed'],r['length']) for r in records]==expected
    keys={'locality':['share/'+x for x in '1 4 8 16 32 64 rand sort'.split()]+['copy/'+x for x in '1 64 rand sort'.split()],
          'holdout':['share/'+x for x in '1 12 sort12 24 sort24 48 sort48'.split()]+['copy/'+x for x in '1 48 sort48'.split()],
          'fraction':[f'{i}/{x}' for i in range(8) for x in ('48','sort48')]}[kind]
    for r in records:
        m=r['meta']
        assert sorted(r['incoming'])==list(range(n)) and r['bitwise_equal']
        assert r['shared_pages']==r['length']//16*(7 if kind=='fraction' else 6)//8
        assert list(m)==keys and len(r['order'])==17
        order=keys.copy()
        rng=random.Random(r['seed']+r['length'])
        for i in range(20):
            rng.shuffle(order)
            if i>=3:assert r['order'][i-3]==order
        assert len(set(v['max_abs'] for v in m.values()))==1
        for v in m.values():
            assert v['info'][0]==n and not v['info'][-1] and 0<=v['max_abs']<.002
            assert len(v['us'])==17 and all(0<t<math.inf for t in v['us'])
    return records

def analyze(root,dirs=None):
    data={k:load(root/(dirs or {}).get(k,k),k) for k in SPECS}
    results={}
    def compare(kind,l,a,b):
        pairs=[(r['meta'][a]['us'],r['meta'][b]['us']) for r in data[kind] if r['length']==l]
        values=[median(100*(1-u/v) for u,v in zip(x,y)) for x,y in pairs]
        results[kind,l,a,b]=values+[median(values)]
        return median(values)
    scan={}
    for l in SPECS['locality'][2]:
        for d in [1,4,8,16,32,64]:
            scan[l,d]=compare('locality',l,'share/1',f'share/{d}')
        compare('locality',l,'copy/1','copy/64')
        for layout in ['share','copy']:
            compare('locality',l,layout+'/sort',layout+'/rand')
    hold={}
    for l in SPECS['holdout'][2]:
        for d in [12,24,48,0]:
            key='share/' if d else 'copy/'
            gap=str(d or 48)
            hold[l,d]=compare('holdout',l,key+'sort'+gap,key+gap)
    frac=[compare('fraction',2560,f'{i}/sort48',f'{i}/48') for i in range(8)]
    return data,results,scan,hold,frac

def report(data,results,scan,hold,frac):
    miss=[(l,d) for (l,d),gain in hold.items() if (l*d*512>=24*1024**2)!=(gain>=20)]
    values=[v for records in data.values() for r in records for v in r['meta'].values()]
    print('GPU cases by seed:',len(values),'max error:',max(v['max_abs'] for v in values))
    print('Holdout misses:', miss, 'Net savings:',{k:round(v,2) for k,v in hold.items()})
    print('Fraction sweep:',[round(x,2) for x in frac])
    return miss

def table(hold):
    return [' & '.join([f'{l:,}']+[f'{hold[l,d]:.1f}' for d in [12,24,48,0]])+r'\\' for l in SPECS['holdout'][2]]

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in SPECS:p.add_argument('--'+k,default=k)
    p.add_argument('--save',type=Path)
    args=p.parse_args()
    obj=analyze(Path.cwd(),vars(args))
    report(*obj)
    print(*table(obj[3]),sep='\n')
    if args.save:
        with args.save.open('x',newline='') as f:
            w=csv.writer(f,lineterminator='\n')
            w.writerow('study length test baseline seed1_pct seed2_pct seed3_pct median_pct'.split())
            for k,v in obj[1].items():w.writerow([*k,*v])
