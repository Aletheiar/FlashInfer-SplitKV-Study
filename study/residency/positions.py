# Trace actual task addresses before and after remapping, independent from performance.
import sys
if sys.argv[1]=='orig':
    import probe
    hashes=probe.enable("htrack")
from blind import *
if __name__=='__main__':
    if sys.argv[1]=='alt':mods,hashes=modules(True)
    d=start(sys.argv[2],**hashes)
    for i in range(7):
        for h in (2,4):
            seed,ls=inputs(i,h)
            q,kv,args=make(seed,h,ls)
            ptr=args[0].tolist()
            rows=[a for a,n in zip(ptr,ls) if n>=1600]
            for a in rows[1:]:args[1][a:a+100].copy_(args[1][rows[0]:rows[0]+100])
            ref=reference(q,kv,args)
            q,tr=padded(q,4096)
            for cap in [512,640]:
                for sort in (0,1):
                    if sys.argv[1]=='orig' and sort:continue
                    w=fi.BatchDecodeWithPagedKVCacheWrapper(torch.empty(96*1024**2,device='cuda',dtype=torch.uint8),kv_layout='NHD',use_tensor_cores=True,backend='fa2')
                    if sort:w._jit_module=mods['plain']
                    w.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=cap//16)
                    w._jit_module=None
                    a=table(w,ls)
                    for op in (['stock'] if sys.argv[1]=='orig' else ['plain','mirror']):
                        if op!='stock':w._cached_module=mods[op]
                        n=a['info'][0]*h
                        for j in range(5):
                            tr.fill_(-1)
                            o=w.run(q,kv)
                            bs=tr[:n].tolist()
                            assert min(map(min,bs))>=0 and all(x[3]<len(ls) for x in bs)
                            if j:save(d,dict(h=h,seed=seed,lens=ls,plan=a,op=op,sort=sort,blocks=bs,err=error(o,ref)))
