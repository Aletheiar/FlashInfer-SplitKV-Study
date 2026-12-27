"""Two unequal requests. End-to-end time within the attention subroutine, excluding metadata creation."""
from common import *
from flashinfer.cascade import MultiLevelCascadeAttentionWrapper
def run(seed,H,base,f,steps=4):
    E=128
    rng=random.Random(seed+base)
    lengths=[base+rng.randrange(33,800),base+rng.randrange(1701,3299)]
    u,v=[(l+15)//16 for l in lengths]
    s=int(base*f)//16
    torch.manual_seed(seed)
    q=torch.randn(2,4*H,E,device='cuda',dtype=DT)
    kv=torch.randn(u+v-s,2,16,H,E,device='cuda',dtype=DT)
    a=torch.randperm(u+v-s,device='cuda',dtype=torch.int32)
    ids=lambda x:torch.tensor(x,device='cuda',dtype=torch.int32)
    tails=ids([(l-1)%16+1 for l in lengths])
    args=ids([0,u,u+v]),torch.cat((a[:u],a[:s],a[u:])),tails,4*H,H,E,16
    cas=([ids([0,2]),ids([0,1,2])],[ids([0,s]),ids([0,u-s,u+v-2*s])],[a[:s],a[s:]],[ids([16]),tails],4*H,H,E,16)
    ref=reference(q,kv,args)
    buf=torch.empty(128*1024**2,device='cuda',dtype=torch.uint8)
    reg=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
    levels=MultiLevelCascadeAttentionWrapper(2,buf,kv_layout='NHD')
    def invoke(k):
        if k=='cascade':
            levels.plan(*cas,q_data_type=DT,kv_data_type=DT)
            for _ in range(steps):y=levels.run(q,kv)
            return y
        size=512 if k=='zip' else int(k)
        reg.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=size//16 if size else None)
        if k=='zip':
            # Fresh plan, stable sort by segment. qo_tile_indices are all zero.
            info=reg._plan_info
            def view(i):return reg._int_workspace_buffer[info[i]:info[i]+4*info[0]].view(torch.int32)
            rows,segments=view(4),view(6)
            val,idx=segments.sort(stable=True)
            rows.copy_(rows.index_select(0,idx))
            segments.copy_(val)
        for _ in range(steps):y=reg.run(q,kv)
        return y
    modes=['0','256','512','1024','2048','4096','zip']+(['cascade'] if s else [])
    meta={}
    for k in modes:
        y=invoke(k)
        meta[k]=dict(err=error(y,ref))
        if k!='cascade':
            info=list(reg._plan_info)
            meta[k]['plan']=info
            assert reg._int_workspace_buffer[info[5]:info[5]+4*info[0]].view(torch.int32).count_nonzero()==0
        if k=='512':standard=y.clone()
        if k=='zip':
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
            if k=='zip':assert torch.equal(y,standard)
    print(seed,H,base,f,[round(med(a)) for a in us.values()],flush=True)
    return dict(H=H,seed=seed,base=base,lengths=lengths,f=f,shared=s*16,steps=steps,meta=meta,orders=orders,us=us)
if __name__=='__main__':
    out=start(sys.argv[1])
    for seed in [40031,41141,42829]:
        cases=[(4,k*1024,f) for k,f in [(96,0),(96,.25),(96,.75),(96,1),(32,.75)]]+[(8,80*1024,.75)]
        random.Random(seed).shuffle(cases)
        for c in cases:save(out,run(seed,*c))
