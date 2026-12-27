from audit import *
def check(folder='displace'):
    rows=[]
    for r in records(folder):
        for p in r['ps']:
            for d in r['steps']:
                def key(k,j):return f'{k}/{p}/{d}/{j}'
                def gain(j):return -effect(r,key('group',j),key('row',j))
                def size(j):return r['meta'][key('group',j)]['bytes']/2**20
                rows.append(dict(c=r['c'],p=p,d=d,seed=r['seed'],sameMB=size(1),diffMB=size(0),cross=size(1)<=32<size(0),slow=effect(r,key('row',0),key('row',1)),loss=gain(1)-gain(0),a=gain(1),b=gain(0)))
    z=summarize(rows,['d','c','p','sameMB','diffMB','cross'],['slow','loss','a','b'],folder+'_summary')
    print('cross pass',sum(t['cross'] and t['slow']>20 and t['loss']>5 for t in z),'control',sum(not t['cross'] and abs(t['slow'])<5 for t in z))
    return z
if __name__=='__main__':check()
