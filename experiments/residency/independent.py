from audit import *
import random
def tail_timing():
    """Match the same (request, segment, KV head) across both instrumented orders."""
    rows=[]
    samples=rec('arrivals')
    assert len(samples)==8 and {(r['prefix'],r['r']) for r in samples}=={
        (p,n) for p in (0,1536) for n in (64,256,384,512)}
    for r in samples:
        by_order={}
        for order in ('early','late'):
            blocks=r['blocks'][order]
            zero=min(x[1] for x in blocks)
            full=[x for x in blocks if r['ls'][x[3]]>64 and x[4]<3]
            tail=[x for x in blocks if x[4]==3]
            assert len(full)==36 and len(tail)==12
            overlap=sum(any(t[0]==b[0] and max(t[1],b[1])<min(t[2],b[2])
                            for b in full) for t in tail)
            assert overlap==12
            task={tuple(t[3:6]):t for t in tail}
            assert len(task)==12
            by_order[order]=task
            last=max(b[2] for b in blocks)
            kinds={'short' if r['ls'][b[3]]==64 else 'tail' if b[4]==3 else 'full'
                   for b in blocks if b[2]==last}
            rows.append(dict(seed=r['seed'],prefix=r['prefix'],r=r['r'],order=order,
                             overlap=overlap,first_start_us=(min(t[1] for t in tail)-zero)/1000,
                             median_runtime_us=med(t[2]-t[1] for t in tail)/1000,
                             last_tail_end_us=(max(t[2] for t in tail)-zero)/1000,
                             last_end_us=(last-zero)/1000,last_kind='+'.join(sorted(kinds))))
        e,l=by_order['early'],by_order['late']
        assert e.keys()==l.keys()
        start={k:min(t[1] for t in z) for k,z in r['blocks'].items()}
        rows[-2]['longer_when_early']=sum(e[k][2]-e[k][1]>l[k][2]-l[k][1] for k in e)
        rows[-2]['finished_sooner']=sum(e[k][2]-start['early']<l[k][2]-start['late'] for k in e)
        rows[-1].update(longer_when_early='',finished_sooner='')
    write('tail_timing',rows)
    totals=[sum(x[field] for x in rows if x['order']=='early')
            for field in ('longer_when_early','finished_sooner')]
    assert totals==[94,96]
    print('Matched tails: longer, finished sooner',totals,'out of 96')
    for r in rows:
        if r['prefix']==1536 and r['r']==384:print('Tail timeline',r)

def check():
    tail_timing()
    for r in rec('release'):
        if r['kind']==0:
            b=36*r['occ'];a=r['cta']
            assert max(x[1] for x in a[:b])<min(x[2] for x in a[:b])
    for r in rec('arrivals'):
        for k,z in r['blocks'].items():
            gap=min(x[1] for x in z if x[4]==3)-min(x[1] for x in z)
            assert (gap<=32 if k=='early' else 4288<=gap<=4672)
    shared=[x for x in rec('hold') if x['prefix']]
    assert len(shared)==14 and all(x['meta']['const']['cap']==512 and
                                   x['meta']['new']['cap']==640 for x in shared)
    wins=sum(med(x['us']['const']) < med(x['us']['new']) for x in shared)
    assert wins==9
    print('Sorted cross-head scheduler, 512 vs 640 wins',wins,'of',len(shared))
    path=Path('validation')
    env=json.loads((path/'env.json').read_text())
    assert sha('validation.md')==env['protocol']
    for f in ('patch.py','validate.py','loader.py'):assert sha(f)==env['sha256'][f]
    data=rec(path)
    assert len(data)==32 and len({r['seed'] for r in data})==32
    train=rec('confirm')
    assert not {r['seed'] for r in data}&{r['seed'] for r in train}
    for p in (2112,1408,1536,1920):
        g=[r for r in train if r['prefix']==p]
        assert len(g)==6
        assert min((med(med(r['us'][k])/med(r['us']['stock']) for r in g),k) for k in g[0]['us'] if k.isdigit() or k=='stock')[1]=='256'
    rows=[]
    for r in data:
        assert r['meta']['new']['tasks']==sorted(r['meta']['512']['tasks'],key=lambda t:-t[2])
        assert r['meta']['new']['cap']==512
        for mode in ('wall','event'):
            obj=r if mode=='wall' else r['event']
            assert len(obj['orders'])==31 and all(sorted(x)==sorted(obj['us']) for x in obj['orders'])
            assert all(len(x)==31 and min(x)>0 for x in obj['us'].values())
            v={k:med(t) for k,t in obj['us'].items()}
            x=dict(seed=r['seed'],h=r['h'],prefix=r['prefix'],mode=mode,**v)
            for k in ('stock','512','256'):x['vs'+k]=100*(1-v['new']/v[k])
            rows.append(x)
    write('validation_seeds',rows)
    # This subset was selected after observing the wall times.
    event={x['seed']:x['vs256'] for x in rows if x['mode']=='event'}
    losses=[x for x in rows if x['mode']=='wall' and x['vs256']<0]
    assert len(losses)==8 and len(event)==32 and min(event.values())>0
    print('Post hoc wall losses vs 256: n, median event saving %, median wall increase %',
          len(losses),med(event[x['seed']] for x in losses),-med(x['vs256'] for x in losses))
    print('fp32 max',max(v['err'] for r in data for v in r['meta'].values()))
    rng=random.Random(381014)
    for mode in ('wall','event'):
        groups=[[x for x in rows if x['mode']==mode and x['prefix']==p] for p in (2112,1408,1536,1920)]
        assert all(len(g)==8 for g in groups)
        for group in groups+[sum(groups,[])]:
            print(mode,group[0]['prefix'],len(group),[round(med(x[k] for x in group),3) for k in ('stock','512','256','new')])
            for k in ('vsstock','vs512','vs256'):
                a=[x[k] for x in group]
                ci=[]
                if len(group)==32:
                    dist=sorted(med([x[k] for g in groups for x in rng.choices(g,k=8)]) for i in range(10000))
                    ci=[round(dist[i],2) for i in (249,9749)]
                print(k,round(med(a),2),sum(x>0 for x in a),ci,end=' ')
            print()
if __name__=='__main__':check()
