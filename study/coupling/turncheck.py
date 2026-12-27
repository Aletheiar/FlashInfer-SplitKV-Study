from audit import *
def check():
    rows=[]
    for r in records('turn'):
        c=r['c']
        x=r['X']
        assert x==((16384-26*96)//5-c)//16*16
        def gain(i):return -effect(r,str(i),'0')
        u=r['us']
        opts=[str(j) for j in (x//32*16,x-128,x,x+128,x+256)]
        best=min(opts,key=lambda j:med(u[j]))
        rows.append(dict(c=c,x=x,seed=r['seed'],step=-effect(r,str(x-128),str(x+256)),half=gain(x//32*16),left=gain(x-128),mid=gain(x),right=gain(x+128),tail=gain(x+256),rev=gain(-1),overBest=-effect(r,'-1',best),best=int(best),err=abs(int(best)-x)))
    assert len(rows)==35
    a=summarize(rows,['c','x'],['step','half','left','mid','right','tail','rev','overBest','err'],'turn_summary')
    print('hit',sum(z['step']>3 for z in a),sum(abs(z['tail'])<5 for z in a),sum(z['err']<=128 for z in rows))
if __name__=='__main__':check()
