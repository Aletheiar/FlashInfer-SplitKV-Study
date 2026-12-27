"""Two unequal requests. End-to-end time within the attention subroutine, excluding metadata creation."""
from common import *
from itertools import accumulate
def run(seed,H,base,pairs,steps=4):
    import gc
    gc.collect()
    torch.cuda.empty_cache()
    f=.8125
    E=128
    rng=random.Random(seed+base)
    lengths=[base+rng.randrange(13,4100) for _ in range(pairs*2)]
    s=int(base*f)//16
    torch.manual_seed(seed)
    count=72//H
    lengths.extend(rng.randint(45,300) for i in range(count-2*pairs))
    lens=[(l+15)//16 for l in lengths]
    order=list(range(count))
    rng.shuffle(order)
    q=torch.randn(count,4*H,E,device='cuda',dtype=DT)
    size=sum(lens)-pairs*s
    kv=torch.randn(size,2,16,H,E,device='cuda',dtype=DT)
    a=torch.randperm(size,device='cuda',dtype=torch.int32)
    ids=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    pages=[]
    start=0
    for i,l in enumerate(lens):
        if i<pairs*2 and i%2:
            pages.append(torch.cat([pages[-1][:s],a[start:start+l-s]]))
            start+=l-s
        else:
            pages.append(a[start:start+l])
            start+=l
    assert start==size
    args=ids([0]+list(accumulate(lens[i] for i in order))),torch.cat([pages[i] for i in order]),ids([(lengths[i]-1)%16+1 for i in order]),4*H,H,E,16
    ref=reference(q,kv,args)
    SYNC()
    torch.cuda.empty_cache()
    buf=torch.empty(128*1024**2,device='cuda',dtype=torch.uint8)
    reg=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
    # Compare with a free oracle for adjacent pairs: its page table, Q and output order are given.
    adj=ids([0]+list(accumulate(lens))),torch.cat(pages),ids([(l-1)%16+1 for l in lengths]),4*H,H,E,16
    qa=torch.empty_like(q)
    perm=ids(order).long()
    qa.index_copy_(0,perm,q)
    def invoke(k):
        group=k.startswith('g')
        actual=adj if group else args
        query=qa if group else q
        size=int(k[1:]) if k[0] in 'zg' else int(k)
        reg.plan(*actual,q_data_type=DT,kv_data_type=DT,fixed_split_size=size//16 if size else None)
        if k.startswith('z'):
            # Fresh plan, stable sort by segment. qo_tile_indices are all zero.
            info=reg._plan_info
            def view(i):return reg._int_workspace_buffer[info[i]:info[i]+4*info[0]].view(torch.int32)
            rows,segments=view(4),view(6)
            val,idx=segments.sort(stable=True)
            rows.copy_(rows.index_select(0,idx))
            segments.copy_(val)
        for _ in range(steps):y=reg.run(query,kv)
        return y
    modes=['0','512','1024','2048','4096','8192','16384','g1024','g4096','g8192','z1024']
    meta={}
    for k in modes:
        y=invoke(k)
        if k.startswith("g"):y=y[perm]
        meta[k]=dict(err=error(y,ref))
        if k!='cascade':
            info=list(reg._plan_info)
            meta[k]['plan']=info
            assert reg._int_workspace_buffer[info[5]:info[5]+4*info[0]].view(torch.int32).count_nonzero()==0
        if k=='1024':standard=y.clone()
        if k.startswith('z'):
            assert torch.equal(y,standard)
            meta[k]['equal']=True
    free,total=torch.cuda.mem_get_info()
    memory=dict(reserved=torch.cuda.memory_reserved(),free=free,total=total)
    us={k:[] for k in modes}
    orders=[]
    for r in range(18):
        rng.shuffle(modes)
        if r>=3:orders.append(modes[:])
        for k in modes:
            SYNC()
            now=time.perf_counter_ns()
            y=invoke(k)
            SYNC()
            t=(time.perf_counter_ns()-now)/1e3
            if r>=3:us[k].append(t)
            if k.startswith('g'):y=y[perm]
            assert error(y,ref)==meta[k]['err']
            if k.startswith('z'):assert torch.equal(y,standard)
    print(seed,H,base,f,[round(med(a)) for a in us.values()],flush=True)
    return dict(H=H,seed=seed,memory=memory,base=base,pairs=pairs,order=order,lengths=[lengths[i] for i in order],f=f,shared=s*16,steps=steps,meta=meta,orders=orders,us=us)
if __name__=='__main__':
    out=start(sys.argv[1])
    for seed in [56003,57047,58013,59011,60013]:
        cases=[(h,k*1024,p) for h,k,p in [(6,88,1),(8,104,1),(6,88,2),(8,104,2),(4,88,2),(4,104,1)]]
        random.Random(seed).shuffle(cases)
        for c in cases:save(out,run(seed,*c))
