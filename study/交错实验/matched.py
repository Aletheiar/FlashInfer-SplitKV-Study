from audit import *
def borrow():
    groups=defaultdict(list)
    out=[]
    records=read('borrow')
    assert len(records)==18
    for r in records:
        h,p=r['H'],r['pairs']
        assert r['equal'] and r['meta']['mix/0']['cap']==0 and r['meta']['pure/0']['cap']==r['meta']['mix/borrow']['cap']>0
        assert len(r['orders'])==15 and all(sorted(x)==sorted(r['us']) for x in r['orders'])
        assert all(len(v)==15 and min(v)>0 for v in r['us'].values())
        assert all(0<=m['err']<.002 for m in r['meta'].values())
        g=lambda k,b:gain(r,'mix/'+k,b)
        l=r['lengths']
        row=dict(seed=r['seed'],H=h,pairs=p,extra_tokens_pct=100*sum(l[2*p:])/sum(l[:2*p]),cap=r['meta']['mix/borrow']['cap'],freeMiB=r['free']/2**20,
                 penalty=-g('0','pure/0'),residual=-g('borrow','pure/0'),fixed_penalty=-g('1024','pure/1024'),zip_penalty=-g('zip','pure/zip'),
                 save=g('borrow','mix/0'),vs8=g('borrow','mix/8192'),vs16=g('borrow','mix/16384'),vsZ=g('borrow','mix/zip'),zip_auto=g('zip','mix/0'),auto_us=med(r['us']['mix/0']),borrow_us=med(r['us']['mix/borrow']))
        groups[h,p].append(row)
        out.append(row)
    save('paired',out)
    for k,rows in sorted(groups.items()):
        assert len(set(r['seed'] for r in rows))==3
        print(k,' '.join('%s %.2f'%(key,med(r[key] for r in rows)) for key in list(rows[0])[3:]))
        print('save',[round(r['save'],1) for r in rows],'residual',[round(r['residual'],1) for r in rows])
if __name__=='__main__':borrow()
