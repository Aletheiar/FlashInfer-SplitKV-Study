"""Interleaved benchmark: stock FA2 and rotated block order share the same plan, addresses and graph length."""
from rotation import load
from common import *
from itertools import accumulate
def trials(seed):
    return [
      ('A8',[13312]+[384]*6+[769]),('B9',[13312]+[384]*6+[768,1]),
      ('A9',[13312]+[384]*7+[385]),('B10',[13312]+[384]*8+[1]),
      ('flat',[1824]*7+[1808]*2),
      ('short',[2048]+[64]*8),
      ('tail',[224]*8+[9471]),
      ('middle',[320]*4+[18341]+[320]*4),
      ('double',[7680,7680]+[192]*7),
      ('separate',[7680,192,192,7680]+[192]*5),
      ('mixed',[313,161,4103,819,2237,211,255,137,15643]),
      ('tiny',[512]+[16]*8)]
def allowed(lens,info):
    # Fixed-plan rule used only on this device. T counts tasks per head.
    cap=info['cap']
    tiles=[min(cap,l-i) for l in lens for i in range(0,l,cap)] if cap else lens
    return len(tiles)==9 and max(tiles)>=4*sorted(tiles)[-2]
def evaluate(seed,label,lens,orig,alt):
    torch.manual_seed(seed)
    # A/B pairs use the same backing Q and shuffled physical pages up through the final token.
    template=lens
    if label.startswith('A'):template=lens[:-1]+[lens[-1]-1,1]
    q0,kv,params=paged_inputs(template,True,seed)
    q=q0[:len(lens)]
    ids=lambda v:torch.tensor(v,device='cuda',dtype=torch.int32)
    args=(ids([0]+list(accumulate((l+15)//16 for l in lens))),params[1],ids([(l-1)%16+1 for l in lens]),*params[3:])
    ref=reference(q,kv,args)
    pool=[kv]+[kv.clone() for _ in range(3)]
    buf=torch.empty(48*1024**2,dtype=torch.uint8,device='cuda')
    ws,meta,calls={}, {}, {}
    y=torch.empty_like(q)
    mean=max(128,16*math.ceil(sum(lens)/144))
    two=max(256,128*math.ceil(sum(lens)/(128*18)))
    for k,c in [('auto',0),('shift',0),('off',0),('512',512),('1024',1024),('2048',2048),('mean',mean),('two',two)]:
        w=ws['auto'] if k=='shift' else plan(args,c,k=='off',buf=buf)
        w._cached_module=alt if k=='shift' else orig
        def run():
            for z in pool:w.run(q,z,out=y)
        calls[k]=graph(run,3)
        if k=='auto':base=y.clone()
        ws[k]=w
        meta[k]=dict(**w.m,err=error(y,ref),equal=torch.equal(base,y),fixed=c)
        if k=='shift':
            assert meta[k]['equal']
            w._cached_module=orig
    res=measure(calls,seed+sum(lens),12,rounds=23)
    for k,g in calls.items():
        y.fill_(float('nan'))
        g.replay()
        assert error(y,ref)==meta[k]['err'] and torch.equal(base,y)==meta[k]['equal']
    pick='shift' if allowed(lens,meta['auto']) else 'auto'
    print(seed,label,pick,[round(med(v),1) for v in res['us'].values()],flush=True)
    return dict(seed=seed,label=label,lens=lens,meta=meta,pick=pick,**res)
def mirror(seed,orig,alt):
    # Same elapsed-time round across the four workloads and controls.
    torch.manual_seed(seed)
    q,kv,args=paged_inputs([13312]+[384]*8+[1],True,seed)
    pool=[kv]+[kv.clone() for _ in range(3)]
    buf=torch.empty(48*1024**2,dtype=torch.uint8,device='cuda')
    ws,meta,calls={}, {}, {}
    ids=lambda v:torch.tensor(v,device='cuda',dtype=torch.int32)
    for name,lens in trials(seed)[:4]:
        a=(ids([0]+list(accumulate((l+15)//16 for l in lens))),args[1],ids([(l-1)%16+1 for l in lens]),*args[3:])
        x=q[:len(lens)]
        y=torch.empty_like(x)
        ref=reference(x,kv,a)
        for code,c in [('auto',0),('shift',0),('fix',6656),('1K',1024)]:
            k=name+'/'+code
            w=ws[name+'/auto'][0] if code=='shift' else plan(a,c,buf=buf)
            w._cached_module=alt if code=='shift' else orig
            def run():
                for z in pool:w.run(x,z,out=y)
            calls[k]=graph(run,2)
            if code=='auto':base=y.clone()
            if code=='shift':assert torch.equal(base,y)
            ws[k]=(w,x,a,y,ref)
            meta[k]=dict(**w.m,err=error(y,ref),lens=lens,equal=torch.equal(base,y))
    res=measure(calls,seed,8,rounds=31)
    for k,g in calls.items():
        y,ref=ws[k][-2:]
        y.fill_(float('nan'))
        g.replay()
        assert error(y,ref)==meta[k]['err']
    print('mirror',seed,[round(med(v)) for v in res['us'].values()],flush=True)
    return dict(seed=seed,label='mirror',meta=meta,**res)
if __name__=='__main__':
    orig,alt,hashes=load()
    folder=start(sys.argv[1],**hashes)
    for seed in [2083,3109,5323,6823,8191]:
        save(folder,mirror(seed,orig,alt))
        cases=trials(seed)
        random.Random(seed).shuffle(cases)
        for label,lens in cases:save(folder,evaluate(seed,label,lens,orig,alt))
