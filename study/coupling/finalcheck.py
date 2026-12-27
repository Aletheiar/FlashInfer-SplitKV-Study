from predict import *
def check():
    a=calc('gcal','ghold','general_predictions')
    assert len(a)==96
    out=[]
    for h in [2,6,0]:
        for b in [720,1104,1344,1872,0,-1]:
            vv=[t for t in a if (not h or t['c']//10000==h) and (not b or t['c']%10000==b or (b==-1 and t['c']%10000!=1344))]
            row=dict(h=h,c=b,n=len(vv))
            for k in ['pred','adj','stream','concurrent']:
                row[k]=mean(abs(t[k]-t['obs']) for t in vv)
            row['mape']=mean(abs(t['p'+i]/t['t'+i]-1)*100 for i in ('0','1') for t in vv)
            out.append(row)
            print(h,b,len(vv),*[round(row[k],3) for k in ['pred','adj','stream','concurrent','mape']])
    write('general_mae',out)
    datasets={'cover':60,'trace':6,'pilot':2,'test':140,'record':16,'cal':9,'hold':15,'gcal':24,'ghold':40,'displace':20,'reverse':35,'turn':35}
    errs=[]
    for name,n in datasets.items():
        rs=list(records(name))
        assert len(rs)==n,(name,n,len(rs))
        errs+= [m['err'] for r in rs for m in r['meta'].values()]
    print('records, maximum FP32 deviation:',sum(datasets.values()),max(errs))
if __name__=='__main__':check()
