from analysis import *
def verify():
    rows=[]
    for r in records('rescue'):
        m=r['r']
        e={}
        for mode in ('copy','two','four','far'):
            a=mode+'/'+str(m)
            e[mode]=-effect(r,a,mode+'/'+str(m-1))
            assert r['meta'][a]['unique']==192*m//dict(copy=1,two=2,four=4,far=2)[mode]
        rows.append(dict(m=m,seed=r['seed'],change=e['four']-e['copy'],near=e['two']-e['far'],**e))
    assert len(rows)==15
    write('rescue',rows)
    summary(rows,['m'],['change','near','copy','two','four','far'],'rescue_summary')
    print('err',max(v['err'] for r in records('rescue') for v in r['meta'].values()))
    for mode in ('same','rotate'):
        for r in range(1,6):
            g=[a for a in csv.DictReader(open('transition.csv')) if a['mode']==mode and int(a['m'])==r]
            print(mode,r,sum(float(x['before'])>float(x['after']) for x in g),sum(float(x['before'])>=5 for x in g))
if __name__=='__main__':verify()
