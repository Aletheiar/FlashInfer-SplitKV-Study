import probe
hashes=probe.enable('hmove')
from common import *
from engine import make
train={'hot':'A'*16,'stream':'ABCD'*4}
hold={'runs':'AAAABBBBCCCCDDDD','pairs':'AB'*4+'CD'*4,'fold':'ABCDDCBA'*2,'mixed':'ABACBDCD'*2}
assert all(len(s)==16 and all(s.count(c)==4 for c in 'ABCD') for s in hold.values())
def run(s,c,phase):
    ls=[c if j in (2,3,6,9,11) else 96 for j in range(18)]
    ls[2]=2*c
    del ls[3]
    q,kv,args=make(s,4,ls)
    ref=reference(q,kv,args)
    q,tr=probe.padded(q,72,step=9)
    pool=dict(zip('ABCD',[kv]+[kv.clone() for _ in range(3)]))
    out=torch.empty_like(q)
    buf=torch.empty(32*1024**2,device='cuda',dtype=torch.uint8)
    seq=train if phase=='cal' else {**train,**hold}
    meta,keep,calls={},{},{}
    base=None
    for mode in ('row','group'):
        w=plan(args,buf=buf)
        assert w.m['cap']==c and w.m['info'][0]==18
        keep[mode]=w
        if mode=='group':
            idx=torch.tensor(sorted(range(18),key=lambda j:j not in (2,3,6,9,11)),device='cuda')
            for v in w.views:v.copy_(v[idx])
        for n,st in seq.items():
            key=mode+'/'+n
            def func():
                for i in st:w.run(q,pool[i],out=out)
            g=graph(func,1)
            out.fill_(float('nan'))
            g.replay()
            if base is None:base=out.clone()
            assert torch.equal(out.view(torch.int16),base.view(torch.int16))
            meta[key]=dict(err=error(out,ref))
            calls[key]=g
    rec=measure(calls,s+c,16,rounds=21,pre=lambda k:calls[k].replay())
    print(s,c,[round(med(v),2) for v in rec['us'].values()],flush=True)
    return dict(seed=s,c=c,seq=seq,meta=meta,size=kv.nbytes,**rec)
if __name__=='__main__':
    phase=sys.argv[1]
    d=start(sys.argv[2],**hashes)
    for s in ([141049,142031,143053] if phase=='cal' else [144011,145019,146021,147031,148043]):
        cases=[768,1152,1664]
        random.Random(s).shuffle(cases)
        for c in cases:save(d,run(s,c,phase))

