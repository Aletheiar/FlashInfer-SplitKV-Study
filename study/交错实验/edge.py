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
def run(seed,H,base,edge):
    pairs=1
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    torch.manual_seed(seed)
    rng=random.Random(seed+H)
    m=pairs*2
    count=72//H

    lengths=[base+rng.randint(17,3797) for i in range(m)]+[rng.randint(61,261) for i in range(count-m)]
    if edge:lengths=[base,base-487]+[base//4]*(count-2)
    lens=[(l+15)//16 for l in lengths]
    if edge:lens[0]+=1
    cap=length_cap(lengths[:m],H)
    s=base*3//64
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
    batches={'lo':lengths,'hi':[lengths[0]+1,*lengths[1:]]}
    def args(ls):
        cuts=[(x+15)//16 for x in ls]
        return ids([0]+list(accumulate(cuts))),torch.cat([a[:n] for a,n in zip(tables,cuts)]),ids([(l-1)%16+1 for l in ls]),4*H,H,128,16
    if not edge:
        # grow inside a page, or remove one element for the paired control
        if lengths[0]%16==0:batches['hi'][0]-=1
    both={k:args(ls) for k,ls in batches.items()}
    ref={k:reference(q,kv,a) for k,a in both.items()}
    torch.cuda.empty_cache()
    buf=torch.empty(128*1024**2,device='cuda',dtype=torch.uint8)
    reg=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
    def invoke(key):
        batch,k=key.split('/')
        n=count
        ls=batches[batch]
        if k=='borrow':
            limit=max(ls)/4
            c=length_cap([l for l in ls if l>=limit],H)
        elif k=='mean':
            B=72//H
            c=(sum((l+15)//16 for l in ls)+B-1)//B
        else:c=int(k)//16 or None
        reg.plan(*both[batch],q_data_type=DT,kv_data_type=DT,fixed_split_size=c)
        query=q[:n]
        for _ in range(4):y=reg.run(query,kv)
        return y
    modes=[b+'/'+k for b in ('lo','hi') for k in ('0','1024','8192','16384','borrow','mean')]
    meta={}
    keep={}
    for k in modes:
        y=invoke(k)
        info=list(reg._plan_info)
        actual=reg._int_workspace_buffer[info[9]:info[9]+4].view(torch.int32).item() if info[-1] else 0
        if k.endswith('/mean'):assert count<=info[0]<count*2
        assert reg._int_workspace_buffer[info[5]:info[5]+4*info[0]].view(torch.int32).count_nonzero()==0
        meta[k]=dict(err=error(y,ref[k.split('/')[0]]),cap=actual,plan=info)
        keep[k]=y.clone()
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
    print(seed,H,base,edge,[round(med(v)) for v in us.values()],flush=True)
    return dict(seed=seed,H=H,base=base,edge=edge,batches=batches,free=free,meta=meta,us=us,orders=orders)
if __name__=='__main__':
    d=start(sys.argv[1])
    for s in (64667,65929,67709):
        cases=[(h,b*1024,edge) for h in (4,6,8) for b,edge in [(24,True),(68,False)]]
        random.Random(s).shuffle(cases)
        for case in cases:save(d,run(s,*case))
