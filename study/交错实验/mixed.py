"""Two unequal requests. End-to-end time within the attention subroutine, excluding metadata creation."""
from common import *
from itertools import accumulate
def run(seed,H,base,f,steps=4):
    E=128
    rng=random.Random(seed+base)
    lengths=[base+rng.randrange(33,800),base+rng.randrange(1701,3299)]
    u,v=[(l+15)//16 for l in lengths]
    s=int(base*f)//16
    torch.manual_seed(seed)
    count=72//H
    lengths.extend(rng.randint(45,300) for i in range(count-2))
    lens=[(l+15)//16 for l in lengths]
    order=list(range(count))
    rng.shuffle(order)
    q=torch.randn(count,4*H,E,device='cuda',dtype=DT)
    size=sum(lens)-s
    kv=torch.randn(size,2,16,H,E,device='cuda',dtype=DT)
    a=torch.randperm(size,device='cuda',dtype=torch.int32)
    ids=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    pages=torch.cat((a[:u],a[:s],a[u:])).split(lens)
    args=ids([0]+list(accumulate(lens[i] for i in order))),torch.cat([pages[i] for i in order]),ids([(lengths[i]-1)%16+1 for i in order]),4*H,H,E,16
    ref=reference(q,kv,args)
    buf=torch.empty(128*1024**2,device='cuda',dtype=torch.uint8)
    reg=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
    def invoke(k):
        size=int(k[1:]) if k.startswith('z') else int(k)
        reg.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=size//16 if size else None)
        if k.startswith('z'):
            # Fresh plan, stable sort by segment. qo_tile_indices are all zero.
            info=reg._plan_info
            def view(i):return reg._int_workspace_buffer[info[i]:info[i]+4*info[0]].view(torch.int32)
            rows,segments=view(4),view(6)
            val,idx=segments.sort(stable=True)
            rows.copy_(rows.index_select(0,idx))
            segments.copy_(val)
        for _ in range(steps):y=reg.run(q,kv)
        return y
    modes=['0','512','1024','2048','4096','8192','16384','z1024']
    meta={}
    for k in modes:
        y=invoke(k)
        meta[k]=dict(err=error(y,ref))
        if k!='cascade':
            info=list(reg._plan_info)
            meta[k]['plan']=info
            assert reg._int_workspace_buffer[info[5]:info[5]+4*info[0]].view(torch.int32).count_nonzero()==0
        if k=='1024':standard=y.clone()
        if k.startswith('z'):
            assert torch.equal(y,standard)
            meta[k]['equal']=True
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
            assert error(y,ref)==meta[k]['err']
            if k.startswith('z'):assert torch.equal(y,standard)
    print(seed,H,base,f,[round(med(a)) for a in us.values()],flush=True)
    return dict(H=H,seed=seed,base=base,lengths=[lengths[i] for i in order],f=f,shared=s*16,steps=steps,meta=meta,orders=orders,us=us)
if __name__=='__main__':
    out=start(sys.argv[1])
    for seed in [47303,48817,49433]:
        cases=[(4,k*1024,f) for k,f in [(96,0),(96,.75),(96,1),(32,.75)]]+[(8,80*1024,.75),(6,112*1024,.875)]
        random.Random(seed).shuffle(cases)
        for c in cases:save(out,run(seed,*c))
