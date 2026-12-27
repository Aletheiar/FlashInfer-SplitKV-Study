from audit import *
def boundary():
    rows=[]
    records=read('boundary')
    assert len(records)==18
    for r in records:
        h,b=r['H'],r['edge']
        assert len(r['orders'])==15 and all(sorted(x)==sorted(r['us']) for x in r['orders'])
        assert all(len(v)==15 and min(v)>0 for v in r['us'].values())
        assert all(0<=m['err']<.002 for m in r['meta'].values())
        for k in ('lo','hi'):
            ls=r['batches'][k]
            B=72//h
            P=sum((v+15)//16 for v in ls)
            c=(P+B-1)//B
            assert B<=r['meta'][k+'/mean']['plan'][0]<2*B and c*16==r['meta'][k+'/mean']['cap']
        g=lambda k:-gain(r,'hi/'+k,'lo/'+k)
        s=lambda k:gain(r,'lo/mean','lo/'+k)
        rows.append(dict(H=h,edge=b,seed=r['seed'],auto_change=g('0'),borrow_change=g('borrow'),mean_change=g('mean'),mean_auto=s('0'),vs1=s('1024'),vs8=s('8192'),vs16=s('16384'),vsB=s('borrow'),**{k:m['cap'] for k,m in r['meta'].items() if k.endswith(('mean','borrow'))}))
    save('edge_results',rows)
    for key in sorted(set((r['H'],r['edge']) for r in rows)):
        a=[r for r in rows if (r['H'],r['edge'])==key]
        assert len(set(r['seed'] for r in a))==3
        print(key,' '.join('%s %.2f'%(k,med(r[k] for r in a)) for k in list(a[0])[3:]))
        print([round(r['mean_auto'],1) for r in a],[round(r['mean_change'],1) for r in a])
if __name__=='__main__':boundary()
