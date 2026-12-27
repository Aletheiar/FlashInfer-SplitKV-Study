from analysis import *
def verify():
    n=0
    for r in records('observe'):
        h,m,pos=r['H'],r['r'],r['pos']
        t=72//h
        for key,bs in r['blocks'].items():
            s=int(key.split('/')[1])
            for b in bs:
                targets=[i for i,v in enumerate(b) if v[3]==pos]
                assert targets==[j for j in range(72) if pos<=(j%t+s*(j>=36))%t<pos+m]
                assert all(b[i][0]==b[i+36][0] for i in range(36))
                c=sum(b[i][0]==b[j][0] and min(b[i][2],b[j][2])>max(b[i][1],b[j][1]) for i,j in combinations(targets,2))
                assert c==h//2*max(0,m-s)==r['meta'][key]['pred']
                n+=1
    print('Matched',n)
    assert n==280
    rows=[]
    for r in records('threshold'):
        h,m=r['H'],r['r']
        for mode in ('same','rotate'):
            def tag(x):return mode+'/'+str(x)
            vals={'s'+str(i):med(r['us'][tag(i)]) for i in range(7)}
            rows.append(dict(h=h,m=m,mode=mode,seed=r['seed'],before=-effect(r,tag(m),tag(m-1)),after=-effect(r,tag(m+1),tag(m)),full=-effect(r,tag(m),tag(0)),**vals))
    assert len(rows)==100
    write('transition',rows)
    summary(rows,['mode','h','m'],['before','after','full']+['s'+str(i) for i in range(7)],'transition_summary')
    a=[]
    for r in records('strong'):
        h,m=r['H'],int(r['kind'])
        assert all(r['meta'][j]['same'] for j in ('half','extra','gap'))
        assert math.ceil(max(r['lens'])/r['meta']['stock']['cap'])==m
        assert r['dist']>=m and best(h,r['T'])==r['k']
        a.append(dict(h=h,m=m,seed=r['seed'],save=-effect(r,'gap','stock'),vs1=-effect(r,'gap','half'),vs2=-effect(r,'gap','extra'),oneK=-effect(r,'1K','stock'),twoK=-effect(r,'2K','stock'),stock=med(r['us']['stock']),gap=med(r['us']['gap'])))
    assert len(a)==42
    write('newwall',a)
    summary(a,['h','m'],['save','vs1','vs2','oneK','twoK','stock','gap'],'newwall_summary')
    print('max err',max(v['err'] for name in ('strong','observe','threshold') for r in records(name) for v in r['meta'].values()))
if __name__=='__main__':verify()
