from analysis import *
def verify():
    rows=[]
    for r in records('opposite'):
        h,m=r['H'],int(r['kind'])
        assert all(r['meta'][k]['same'] for k in ('opp','half','extra','gap'))
        assert math.ceil(max(r['lens'])/r['meta']['stock']['cap'])==m
        rows.append(dict(h=h,m=m,seed=r['seed'],diff=effect(r,'gap','opp'),opp=-effect(r,'opp','stock'),gap=-effect(r,'gap','stock'),vs2=-effect(r,'opp','extra'),oneK=-effect(r,'1K','stock')))
    assert len(rows)==63
    write('opposition',rows)
    summary(rows,['h','m'],['diff','opp','gap','vs2','oneK'],'opposition_summary')
    allsets=['pilot','test','trace','grid','sweep','locations','eval','threshold','observe','strong','rescue','opposite']
    allr=[r for name in allsets for r in records(name)]
    print('all phase',len(allr),max(x['err'] for r in allr for x in r['meta'].values()))
if __name__=='__main__':verify()
