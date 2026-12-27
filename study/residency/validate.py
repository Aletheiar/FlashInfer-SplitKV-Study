from confirm import *
def compare(mods,h,ls,seed,p):
    q,kv,args=make(seed,h,ls)
    ptr=args[0].tolist()
    rows=[a for a,n in zip(ptr,ls) if n>=p]
    for a in rows[1:]:args[1][a:a+p//16].copy_(args[1][rows[0]:rows[0]+p//16])
    qs=[q]+[torch.randn_like(q) for i in range(23)]
    keys=[kv]+[torch.randn_like(kv) for i in range(23)]
    ys=torch.empty((24,*q.shape),device='cuda',dtype=DT)
    refs=torch.stack([reference(a,b,args) for a,b in zip(qs,keys)])
    cfg=['stock','256','512','new']
    ws={k:fi.BatchDecodeWithPagedKVCacheWrapper(torch.zeros(128*1024**2,device='cuda',dtype=torch.uint8),kv_layout='NHD',use_tensor_cores=True,backend='fa2') for k in cfg}
    assert len({w._int_workspace_buffer.data_ptr() for w in ws.values()})==4
    def prepare(k):
        w=ws[k]
        sort,op,c=dispatch(h,ls,p) if k=='new' else (0,'stock',None if k=='stock' else int(k))
        w._jit_module=mods['plain' if sort else 'stock']
        w.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=c//16 if c else None)
        w._jit_module=None
        w._cached_module=mods[op]
    graphs,keep,meta,pinned={},{},{},{}
    def check(k):
        assert torch.equal(ys.view(torch.int16),keep[k].view(torch.int16))
    for k in cfg:
        prepare(k)
        w=ws[k]
        pinned[k]=(w._qo_indptr_buf,w._paged_kv_indptr_buf,w._paged_kv_indices_buf,w._paged_kv_last_page_len_buf)
        def execute():
            for a,b,y in zip(qs,keys,ys):w.run(a,b,out=y)
        g=graph(execute,1)
        graphs[k]=g
        ys.fill_(float('nan'))
        g.replay()
        keep[k]=ys.clone()
        meta[k]=dict(**table(w,ls),err=error(ys,refs),same=torch.equal(ys.view(torch.int16),keep['stock'].view(torch.int16)))
    assert torch.equal(keep['new'].view(torch.int16),keep['512'].view(torch.int16))
    assert meta['new']['tasks']==sorted(meta['512']['tasks'],key=lambda t:-t[2])
    rng=random.Random(seed+22)
    orders=[];us={k:[] for k in cfg}
    for i in range(36):
        rng.shuffle(cfg)
        if i>=5:orders.append(cfg.copy())
        for k in cfg:
            ys.fill_(float('nan'))
            SYNC()
            t=time.perf_counter_ns()
            prepare(k)
            graphs[k].replay()
            SYNC()
            ns=time.perf_counter_ns()-t
            check(k)
            if i>=5:us[k].append(ns/1000)
    event=measure(graphs,seed+21,24,31)
    for k in cfg:
        ys.fill_(float('nan'))
        graphs[k].replay()
        check(k)
        assert table(ws[k],ls)['tasks']==meta[k]['tasks']
    return dict(seed=seed,h=h,prefix=p,lens=ls,us=us,orders=orders,event=event,meta=meta,steps=24)
if __name__=='__main__':
    mods,hs=modules()
    d=start(sys.argv[1],protocol=hashlib.sha256(Path('validation.md').read_bytes()).hexdigest(),**hs)
    cases=[]
    for i in range(8):
        for h,m,top,n in [(2,10,2240,88),(4,16,1536,80),(8,16,1664,96),(4,12,2048,92)]:
            seed=1031120+107*i+n
            rng=random.Random(seed)
            ls=[rng.randint(top-96,top) for _ in range(m//h)]+[rng.randint(33,96) for _ in range((n-m)//h)]
            rng.shuffle(ls)
            cases.append((h,ls,seed,top-128))
    random.Random(3151).shuffle(cases)
    for case in cases:save(d,compare(mods,*case))
