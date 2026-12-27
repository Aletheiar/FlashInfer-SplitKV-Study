from audit import *
def verify():
    rows=[]
    for r in records('reverse'):
        for mode in ('row','group'):
            v=r['us']
            def gain(k):return -effect(r,mode+'/'+k,mode+'/forward')
            rows.append(dict(c=r['c'],mode=mode,size=r['size']/2**20,seed=r['seed'],A=gain('reverseA'),B=gain('reverseB'),both=gain('both'),hot=gain('hot'),cold=gain('cold'),forward=med(v[mode+'/forward']),rev=med(v[mode+'/reverseA'])))
    assert len(rows)==70
    return summarize(rows,['mode','c','size'],['A','B','both','hot','cold','forward','rev'],'reverse_summary')
if __name__=='__main__':verify()
