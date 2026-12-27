from stats import *
def effect(h,e):
    rows=sel('dimension',H=h,E=e)
    assert len(rows)==3
    return {int(k.split('/')[0]):vs(rows,k,'A/3') for k in rows[0]['us'] if not k.startswith('A/')}
if __name__=='__main__':
    with open('dimension.csv','w',encoding='utf8',newline='') as f:
        w=csv.writer(f)
        w.writerow('H E D seed1 seed2 seed3 median predicted observed'.split())
        for h,e in itertools.product((8,12),(128,64)):
            v=effect(h,e)
            miss=[]
            good=[]
            for d,vals in v.items():
                expected=d*h*3*4*e<=32*2**20
                actual=m(vals)>=m(v[16])/2
                if actual:good.append(d)
                if actual!=expected:miss.append(d)
                w.writerow([h,e,d,*vals,m(vals),expected,actual])
            print(h,e, [round(m(x),2) for x in v.values()],max(good),miss)
