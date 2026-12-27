"""Post-hoc checks: discrimination of alternative thresholds and replication of the sole miss."""
from check_dim import effect
from window import window
from stats import *
def check():
    points=[]
    for study in ['reuse','general','dimension']:
        grids=[(h,b,128,v) for h,b,v in window(study)] if study!='dimension' else [(h,3,e,effect(h,e)) for h in [8,12] for e in [128,64]]
        for h,b,e,v in grids:
            for d,vals in v.items():
                if d!=16:
                    points.append((b*h*e*4*d/1048576,m(vals)>=m(v[16])/2,study,h,b,e,d,m(vals),m(v[16]),m(vals)/m(v[16])))
    assert len(points)==152
    with open('boundary.csv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow('W_MiB actual study H M E D raw_gain_pct near_gain_pct retained_fraction'.split())
        w.writerows(sorted(points))
    cuts=sorted(set(a[0] for a in points))
    best=max((sum((d<=cut)==x for _,x,_,_,_,_,d,*_rest in points),cut) for cut in set(t[6] for t in points))
    print('Best single D retrospectively, hits and cutoff:',best)
    print('MiB cut vs hits:',[(cap,sum((w<=cap)==x for w,x,*_ in points)) for cap in (16,24,28,30,31,32,33,33.75,34,35,36,40,48)])
    print('Neighbouring tested byte counts (MiB):',[v for v in cuts if 28<=v<=36])
    for w,x,n,h,b,e,d,g,near,r in points:
        if h==8 and b==3 and e==128 and d==2560:
            print('Repeated shape',n,'gain, near gain, retained:',g,near,r)
    for study in ['reuse','general','dimension']:
        rows=[p for p in points if p[2]==study]
        print(study,len(rows),'with pre-specified rule',sum((w<=32)==x for w,x,*_ in rows))
if __name__=='__main__':check()
