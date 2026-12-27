"""Collect the joint duration and cap experiment. Run from the repository root."""
from pathlib import Path
from time import perf_counter_ns as now
import sys
import json
import random
from design import KEYS, LEVELS, cases
from model import digest, predict

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT/'experiments/residency'), str(ROOT/'experiments')]
from policy import make, dispatch, table
from common import torch, DT, fi, graph, error, reference, SYNC, start, save
from loader import load


def compare(mods, group, seed, h, ls, p, stage, rep):
    assert dispatch(h, ls, p) == (1, 'plain', 512)
    q, kv, args = make(seed, h, ls)
    rows = [a for a,n in zip(args[0].tolist(), ls) if n >= p]
    for a in rows[1:]:
        args[1][a:a+p//16].copy_(args[1][rows[0]:rows[0]+p//16])
    qs = [q]+[torch.randn_like(q) for _ in range(31)]
    keys = [kv]+[torch.randn_like(kv) for _ in range(31)]
    ys = torch.empty((32,*q.shape), device='cuda', dtype=DT)
    refs = torch.stack([reference(a,b,args) for a,b in zip(qs,keys)])
    ws = {k:fi.BatchDecodeWithPagedKVCacheWrapper(
        torch.zeros(128*1024**2,device='cuda',dtype=torch.uint8),
        kv_layout='NHD',use_tensor_cores=True,backend='fa2') for k in KEYS}
    assert len({w._int_workspace_buffer.data_ptr() for w in ws.values()}) == 4

    def prepare(k):
        w = ws[k]
        sort, op, c = dispatch(h,ls,p) if k[0]=='F' else (0,'stock',int(k[1:]))
        if k=='F256':
            c = 256
        w._jit_module = mods['plain' if sort else 'stock']
        w.plan(*args,q_data_type=DT,kv_data_type=DT,fixed_split_size=c//16)
        w._jit_module = None
        w._cached_module = mods[op]

    rng = random.Random(seed + rep*10007)
    order = list(LEVELS[stage])
    rng.shuffle(order)
    levels, meta, pinned = {}, {}, {}
    a0, a1 = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for length in order:
        graphs, keep, err = {}, {}, {}
        out = ys[:length]
        for k in KEYS:
            prepare(k)
            w = ws[k]
            pinned[length,k] = (w._qo_indptr_buf,w._paged_kv_indptr_buf,
                                w._paged_kv_indices_buf,w._paged_kv_last_page_len_buf)

            def execute():
                for a,b,y in zip(qs,keys,out):
                    w.run(a,b,out=y)
            graphs[k] = graph(execute,1)
            out.fill_(float('nan'))
            graphs[k].replay()
            keep[k] = out.clone()
            err[k] = error(out,refs[:length])
            t = table(w,ls)
            assert t['cap']==int(k[1:])
            if k in meta:
                assert t==meta[k]
            meta[k] = t
            if k[0]=='F':
                base = 'S'+k[1:]
                assert torch.equal(keep[k].view(torch.int16),keep[base].view(torch.int16))
                assert t['tasks']==sorted(meta[base]['tasks'],key=lambda u:-u[2])
                assert t['info']==meta[base]['info']

        def collect(diag, warm, n):
            records = []
            versions = list(KEYS)
            for i in range(warm+n):
                rng.shuffle(versions)
                rec = {}
                for k in versions:
                    out.fill_(float('nan'))
                    SYNC()
                    if diag:
                        t0 = now()
                        prepare(k)
                        t1 = now()
                        a0.record()
                        graphs[k].replay()
                        a1.record()
                        t2 = now()
                        SYNC()
                        t3 = now()
                        rec[k] = [t1-t0,t2-t1,t3-t2,round(a0.elapsed_time(a1)*1e6)]
                    else:
                        t0 = now()
                        prepare(k)
                        graphs[k].replay()
                        SYNC()
                        rec[k] = now()-t0
                    assert torch.equal(out.view(torch.int16),keep[k].view(torch.int16))
                if i>=warm:
                    records.append(rec)
            return records

        levels[length] = dict(wall=collect(False,5,31),diag=collect(True,3,15),err=err)
        for k in KEYS:
            assert table(ws[k],ls)==meta[k]
    return dict(group=group,seed=seed,h=h,lens=ls,prefix=p,levels=levels,meta=meta)


if __name__=='__main__':
    folder, stage, rep = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
    assert stage in LEVELS and rep in (1,2) and __debug__
    frozen = None
    if stage=='test':
        path = folder/'predictions.json'
        assert json.loads(path.read_text())==predict(folder)
        frozen = digest(path)
    else:
        assert not (folder/'predictions.json').exists() and not (folder/'test').exists()
    files = ['followup/'+x for x in ('design.py','protocol.md','model.py','measure.py')]
    files += ['common.py','bench.py','probe.py']+['residency/'+x+'.py' for x in ('policy','patch','loader')]
    hashes = {x:digest(ROOT/'experiments'/x) for x in files}
    stock, plain, hs = load('plain')
    dst = start(folder/stage/str(rep),predictions=frozen,inputs=hashes,plain=hs)
    items = list(cases(stage))
    random.Random(41943+rep).shuffle(items)
    for idx,item in enumerate(items):
        save(dst,compare(dict(stock=stock,plain=plain),*item,stage,rep))
        print(stage,rep,idx+1,item[1],flush=True)
