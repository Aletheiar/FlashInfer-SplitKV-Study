from audit import *
import random
def check():
    for r in rec('release'):
        if r['kind']==0:
            b=36*r['occ'];a=r['cta']
            assert max(x[1] for x in a[:b])<min(x[2] for x in a[:b])
    for r in rec('arrivals'):
        for k,z in r['blocks'].items():
            gap=min(x[1] for x in z if x[4]==3)-min(x[1] for x in z)
            assert (gap<=32 if k=='early' else 4288<=gap<=4672)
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
