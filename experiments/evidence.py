"""Derive all numeric exhibits from the four measurement directories. No CUDA dependency."""
import csv, json, math, statistics as st
from pathlib import Path
from model import automatic
ROOT = Path(__file__).resolve().parent
MAIN = ['4-4-4-4','7-3-3-3','10-2-2-2','13-1-1-1']
REST = ['1x1','1x4','1x16','1x32','16x1']
PEAK = 384  # NVIDIA GeForce RTX 5070 Laptop, GB/s
def sizes(key):
    if 'x' in key:
        n,k = map(int,key.split('x'))
        return [k*1024]*n
    return [int(x)*1024 for x in key.split('-')]
def mib(key):
    return sum(sizes(key))*2*8*128*2//2**20
def bandwidth(key,us):
    return mib(key)*2**20/(1000*us)
def rows(folder):
    with (ROOT/folder/'summary.csv').open() as f:
        return {(x['shape'],x.get('method',x.get('mode'))):x for x in csv.DictReader(f)}
def stats(values):
    a=sorted(values)
    return [st.median(a),a[round((len(a)-1)*.25)],a[round((len(a)-1)*.75)]]
def validate_extra(folder='extra'):
    d=ROOT/folder
    data=json.loads((d/'samples.json').read_text())
    env=json.loads((d/'env.json').read_text())
    assert [env[k] for k in ('rounds','inner','replays','sm_count','L2_bytes')]==[31,16,4,36,33554432]
    assert [r['shape'] for r in data]==['1x4']+MAIN
    table=rows(folder)
    assert len(table)==28 and len((d/'summary.csv').read_text().splitlines())==29
    for rec in data:
        key=rec['shape']
        lens=sizes(key)
        cap,tiles=automatic(lens)
        assert (rec['cap'],rec['tiles'])==(cap,tiles)
        expected={'auto_fixed','off_fixed'}
        if key in ('1x4',MAIN[0],MAIN[-1]):
            assert rec['pool']*mib(key)==256 and 16%rec['pool']==0
            expected.update(['auto_rotate','off_rotate'])
        if key!='1x4':expected.update(['pipeline','partial','merge'])
        assert set(rec['times_us'])==expected
        assert set(rec['errors'])==expected-{'partial','merge'}
        for mode,v in rec['times_us'].items():
            r=table[key,mode]
            assert len(v)==31 and all(math.isfinite(x) and x>0 for x in v)
            assert [float(r[k]) for k in ('median_us','q1_us','q3_us')]==stats(v)
            if mode in rec['errors']:assert 0<=float(r['max_abs'])==rec['errors'][mode]<.002
            else:assert not r['max_abs']
            assert int(r['pool_mib'])==(256 if mode.endswith('rotate') else mib(key))
            assert int(r['chunk_tokens'])==(0 if mode.startswith('off') else cap)
            assert int(r['tiles'])==(len(lens) if mode.startswith('off') else tiles)
        if key!=MAIN[-1]:assert not rec['plans']
    plans=data[-1]['plans']
    assert all(len(plans[k])==101 for k in ('device','host','model'))
    assert all(len(v)==3 and min(v)>0 and all(map(math.isfinite,v)) for k in ('host','device') for v in plans[k])
    assert min(plans['model'])>0
    print(folder,'OK: 28 conditions, 101 plan samples per path')
    return plans

def optimization(folder='optimization'):
    """Rebuild every v1/v2 comparison and reduction scan from per-round timings."""
    import itertools, random
    root=ROOT/folder
    def load(name):return json.loads((root/(name+'.json')).read_text())
    env=load('env')
    assert [env[k] for k in ('sm_count','L2_bytes','rounds','inner','replays','warmups','seed')]==[36,33554432,31,16,4,4,1220]
    assert '5070 Laptop' in env['gpu'] and (env['torch'],env['flashinfer'],env['triton'])==('2.10.0+cu128','0.7.6.post1','3.6.0')
    tests=load('correctness')
    assert len(tests)==4
    for case,(lens,shuffle) in zip(tests,itertools.product(([32,64,272,1040],[19,63,257,1029]),(False,True))):
        assert case['lengths']==lens and case['shuffled']==shuffle and case['cap']==256
        ptr=[0]+list(itertools.accumulate((n+15)//16 for n in lens))
        assert case['indptr']==ptr and case['tail']==[(n-1)%16+1 for n in lens]
        pages=list(range(ptr[-1]))
        if shuffle:random.Random(env['seed']).shuffle(pages)
        assert case['pages']==pages and case['ref_permutation_error']==0
        assert set(case['max_abs'])=={'v1','v2','fa2','v1_fa2','v2_fa2','v1_v2'}
        assert all(0<=x<.002 for x in case['max_abs'].values())
    with (root/'summary.csv').open() as file:rows=list(csv.DictReader(file))
    table={(r['shape'],r['kernel']):r for r in rows}
    assert len(table)==len(rows)==35
    raw=load('samples')
    assert [rec['shape'] for rec in raw]==MAIN
    comparisons,scan,regs=[],[],[]
    for rec in raw:
        k=rec['shape']
        lens=sizes(k)
        a,n=automatic(lens)
        assert (a,n)==(rec['auto'],rec['plan'][0])
        caps=[8192,4096,a,2048,1024,512] if k==MAIN[-1] else [a]
        times=rec['times_us']
        req={'fa2':a,'v1_'+str(a):a}
        req.update({stage+'_'+str(c):c for c in caps for stage in ('v2','partial','merge')})
        assert set(req)==set(times)==set(rec['meta'])
        assert len(rec['order'])==31 and all(sorted(o)==sorted(req) for o in rec['order'])
        for label,c in req.items():
            row=table[k,label]
            meta=rec['meta'][label]
            assert int(row['tiles'])==meta['tiles']==sum(math.ceil(l/c) for l in lens)
            assert int(row['cap'])==c==meta['cap']
            vals=times[label]
            assert len(vals)==31 and all(math.isfinite(v) and v>0 for v in vals)
            med,low,high=stats(vals)
            assert [float(row[t]) for t in ('median_us','q1_us','q3_us')]==[med,low,high]
            if label.startswith(('v1','v2','fa2')):
                assert float(row['kv_GBs'])==bandwidth(k,med)
                assert 0<=float(row['max_abs'])==meta['max_abs']<.002
            else:
                assert not row['kv_GBs'] and not row['max_abs'] and 'max_abs' not in meta
        def get(name,c):return stats(times[f'{name}_{c}'])
        u,l1,h1=get('v1',a)
        v,l2,h2=get('v2',a)
        f=st.median(times['fa2'])
        comparisons.append([k,u,v,f,bandwidth(k,u),bandwidth(k,v),bandwidth(k,f),100*(1-v/u),
                            l1,h1,l2,h2,sum(b<a for a,b in zip(times[f'v1_{a}'],times[f'v2_{a}']))])
        both=[rec['resources'][ver] for ver in ('v1','v2')]
        assert all(m['warps']==4 and m['registers']>0 and m['spills']>=0 for m in both)
        regs.append([m['registers'] for m in both])
        if k==MAIN[-1]:
            for cap in caps:
                partial=get('partial',cap)[0]
                merge=get('merge',cap)[0]
                total,q1,q3=get('v2',cap)
                tiles=sum(math.ceil(l/cap) for l in lens)
                scan.append([cap,tiles,partial,merge,100*merge/(partial+merge),total,q1,q3])
    print(folder,'OK: 4 paging tests, 35 conditions x 31 rounds')
    return dict(pairs=comparisons,scan=scan,registers=regs,
        pair_error=max(max(t['max_abs'].values()) for t in tests),
        fp_error=max(t['max_abs'][v] for v in ['v1','v2'] for t in tests),
        test_error=[max(t['max_abs'].values()) for t in tests],
        growth=scan[-1][3]-scan[0][3],pipeline_error=max(float(r['max_abs'] or 0) for r in rows))

def exhibits(first,second):
    key=MAIN[-1]
    anchors=[]
    for mode in ('off','8192','auto','1024','512'):
        x,y=first[key,mode],second[key,mode]
        anchors.append([mode,int(x['tiles']),float(x['median_us']),float(y['median_us']),float(y['q1_us']),float(y['q3_us'])])
    # NVIDIA product specifications [8], FMA counts as two FP operations.
    peaks=[4608*2*mhz/1e6 for mhz in (1425,2347)]
    return dict(optimization=optimization(),anchors=anchors,roofs=peaks,
                ridge=[v*1000/PEAK for v in peaks],
                equal_saved=float(first[MAIN[0],'off']['median_us'])-float(first[MAIN[0],'auto']['median_us']))


def evidence():
    plans=validate_extra()
    a,b,x=map(rows,['results','repeat','extra'])
    def t(r,k,m='auto'):
        return float(r[k,m]['median_us'])
    def span(r,k,m):
        return [float(r[k,m][col]) for col in ('q1_us','q3_us')]
    def overlap(r,k,m,n):
        q,h=span(r,k,m),span(r,k,n)
        return max(q[0],h[0])<=min(q[1],h[1])
    key=MAIN[-1]
    assert overlap(a,MAIN[0],'off','auto') and not overlap(a,key,'off','auto')
    assert all(overlap(r,key,'1024','512') for r in (a,b))
    for d in ('results','repeat'):
        env=json.loads((ROOT/d/'env.json').read_text())
        assert env['sm_count']==36 and env['inner']==32 and env['rounds']==21
        assert env['flashinfer']=='0.7.6.post1' and '5070 Laptop' in env['gpu']
    main,cache,fixed,rotate,custom,plan=[],[],[],[],[],[]
    for k in MAIN+REST:
        off,u=t(a,k,'off'),t(a,k)
        bw=bandwidth(k,u)
        common=[mib(k),off,u,off/u,bw,bw*100/PEAK]
        cache.append([k]+common)
        if k in MAIN:
            main.append([k,off,u,off/u,t(b,k,'off')/t(b,k),bw,bw*100/PEAK,
                         int(a[k,'auto']['chunk_tokens']),int(a[k,'auto']['tiles'])])
            p,m,z,f=[t(x,k,l) for l in ('partial','merge','pipeline','auto_fixed')]
            custom.append([k,p,m,100*m/(p+m),z,f,bandwidth(k,z),bandwidth(k,f),float(x[k,'pipeline']['max_abs'])])
    for m in ('8192','4096','2048','1024','512'):
        fixed.append([int(m),int(a[key,m]['tiles']),t(a,key,m),*span(a,key,m),t(b,key,m),*span(b,key,m),bandwidth(key,t(a,key,m))])
    for k in ('1x4',MAIN[0],key):
        for c in ('fixed','rotate'):
            o,u=t(x,k,'off_'+c),t(x,k,'auto_'+c)
            rotate.append([k,c,o,u,o/u,bandwidth(k,o),bandwidth(k,u)])
    for k in ('device','host'):
        cols=list(zip(*[r+[r[1]+r[2]] for r in plans[k]]))
        plan.append([k,*map(st.median,cols),*stats(cols[-1])[1:]])
    big=[r[5] for r in cache if r[1]>=64]
    cuts=[r[5] for r in main]
    return dict(**exhibits(a,b),main=main,cache=cache,fixed=fixed,rotate=rotate,custom=custom,plan=plan,
        model_us=st.median(plans['model']),initial_plans=[float(r[key,'auto']['plan_us']) for r in (a,b)],
        chart=[[[t(a,k,m),*span(a,k,m)] for k in MAIN] for m in ('off','auto')],
        cut_range=[min(cuts),max(cuts)],big_range=[min(big),max(big)],
        delta=[t(r,key,'512')-t(r,key,'1024') for r in (a,b)],
        saved=t(a,key,'off')-t(a,key),percent=100*(1-t(a,key)/t(a,key,'off')),
        floor_us=64*2**20/(1000*PEAK),intensity=4*32*128/(2*8*128*2),
        original_error=max(float(row['max_abs']) for r in (a,b) for row in r.values()),
        extra_error=max(float(row['max_abs'] or 0) for row in x.values()))
if __name__=='__main__':
    (ROOT/'evidence.json').write_text(json.dumps(evidence(),indent=2)+'\n')
