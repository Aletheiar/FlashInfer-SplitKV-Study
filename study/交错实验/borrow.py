from common import *
from itertools import accumulate
def length_cap(lengths,H):
    # Each row must have >=1 page. Solve using only dominant rows.
    p=[(x+15)//16 for x in lengths]
    lo,hi=1,max(p)
    while lo<hi:
        m=(lo+hi)//2
        if sum((x+m-1)//m for x in p)>72//H:lo=m+1
        else:hi=m
    return lo
def run(seed,H,pairs):
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    rng=random.Random(seed+H)
    m=pairs*2
    count=72//H
    base=92*1024
    lengths=[base+rng.randint(17,3797) for i in range(m)]+[rng.randint(61,261) for i in range(count-m)]
    lens=[(l+15)//16 for l in lengths]
    cap=length_cap(lengths[:m],H)
    s=72*1024//16
    q=torch.randn(count,4*H,128,device='cuda',dtype=DT)
    size=sum(lens)-s*pairs
    kv=torch.randn(size,2,16,H,128,device='cuda',dtype=DT)
    a=torch.randperm(size,device='cuda',dtype=torch.int32)
    ids=lambda v:torch.tensor(v,device='cuda',dtype=torch.int32)
    tables=[]
    start=0
    for i,l in enumerate(lens):
        if i<m and i%2:
            tables.append(torch.cat([tables[-1][:s],a[start:start+l-s]]))
            start+=l-s
        else:
            tables.append(a[start:start+l])
            start+=l
    assert start==size
    def args(n):
        return ids([0]+list(accumulate(lens[:n]))),torch.cat(tables[:n]),ids([(l-1)%16+1 for l in lengths[:n]]),4*H,H,128,16
    both={'pure':args(m),'mix':args(count)}
    ref=reference(q,kv,both['mix'])
    torch.cuda.empty_cache()
    buf=torch.empty(128*1024**2,device='cuda',dtype=torch.uint8)
    reg=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
    def invoke(key):
        batch,k=key.split('/')
        n=m if batch=='pure' else count
        if k=='borrow':
            limit=max(lengths[:n])/4
            c=length_cap([l for l in lengths[:n] if l>=limit],H)
        else:c=(64 if k=='zip' else int(k)//16) or None
        reg.plan(*both[batch],q_data_type=DT,kv_data_type=DT,fixed_split_size=c)
        if k=='zip':
            info=reg._plan_info
            def view(i):return reg._int_workspace_buffer[info[i]:info[i]+4*info[0]].view(torch.int32)
            rows,segments=view(4),view(6)
            val,idx=segments.sort(stable=True)
            rows.copy_(rows.index_select(0,idx))
            segments.copy_(val)
        query=q[:n]
        for _ in range(4):y=reg.run(query,kv)
        return y
    modes=[b+'/'+k for b in ('pure','mix') for k in ('0','1024','zip')]+['mix/borrow','mix/8192','mix/16384']
    meta={}
    keep={}
    for k in modes:
        y=invoke(k)
        info=list(reg._plan_info)
        actual=reg._int_workspace_buffer[info[9]:info[9]+4].view(torch.int32).item() if info[-1] else 0
        if k in ('pure/0','mix/borrow'):assert actual==16*cap,(actual,cap)
        if k=='mix/0':assert actual==0
        assert reg._int_workspace_buffer[info[5]:info[5]+4*info[0]].view(torch.int32).count_nonzero()==0
        meta[k]=dict(err=error(y,ref[:len(y)]),cap=actual,plan=info)
        keep[k]=y.clone()
    for left,right in [('pure/0','mix/borrow'),('pure/1024','mix/1024'),('mix/1024','mix/zip'),('pure/1024','pure/zip')]:
        assert torch.equal(keep[left],keep[right][:len(keep[left])])
    orders=[]
    us={k:[] for k in modes}
    free=torch.cuda.mem_get_info()[0]
    for i in range(18):
        rng.shuffle(modes)
        if i>=3:orders.append(modes[:])
        for k in modes:
            SYNC()
            t=time.perf_counter_ns()
            y=invoke(k)
            SYNC()
            elapsed=(time.perf_counter_ns()-t)/1e3
            assert torch.equal(y,keep[k])
            if i>=3:us[k].append(elapsed)
    print(seed,H,pairs,16*cap,[round(med(v)) for v in us.values()],flush=True)
    return dict(seed=seed,H=H,pairs=pairs,lengths=lengths,free=free,equal=True,meta=meta,us=us,orders=orders)
if __name__=='__main__':
    d=start(sys.argv[1])
    for s in (61121,62801,63601):
        cases=[(h,p) for h in (4,6,8) for p in (1,2)]
        random.Random(s).shuffle(cases)
        for h,p in cases:save(d,run(s,h,p))
