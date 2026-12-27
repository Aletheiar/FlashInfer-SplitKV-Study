"""Same logical KV prefix: append to row 8 or start row 9."""
import argparse
from itertools import accumulate
from pathlib import Path
from statistics import median
import json
import platform
import random

BASE = [13312]+[384]*6+[768]
SEEDS = (4499, 5501, 6679)
ROUNDS = 25


def shapes():
    yield 'base', BASE
    for n in (1,2048):
        yield 'extend'+str(n), BASE[:-1]+[BASE[-1]+n]
        yield 'new'+str(n), BASE+[n]


def trial(seed):
    import torch
    from bench import paged_inputs, reference, DT, fi, SYNC
    from extra import capture, timed, err
    torch.manual_seed(seed)
    q,kv,args = paged_inputs(BASE+[2048],True,seed)
    pool = [kv]+[kv.clone() for _ in range(3)]
    graphs, keep, meta, orders = {}, {}, {}, []
    def ids(a):
        return torch.tensor(a,device='cuda',dtype=torch.int32)
    for shape,lens in shapes():
        ptr = [0]+list(accumulate((n+15)//16 for n in lens))
        tails = [(n-1)%16+1 for n in lens]
        plan = (ids(ptr),args[1][:ptr[-1]],ids(tails),*args[3:])
        query = q[:len(lens)]
        ref = reference(query,kv,plan)
        for mode in ('auto','off','1K'):
            key = shape+'/'+mode
            buf = torch.empty(32*1024**2,dtype=torch.uint8,device='cuda')
            w = fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
            w.plan(*plan,q_data_type=DT,kv_data_type=DT,disable_split_kv=mode=='off',
                   fixed_split_size=64 if mode=='1K' else None)
            out = torch.empty_like(query)
            graphs[key] = capture(lambda i:w.run(query,pool[i%4],out=out))
            info = list(map(int,w._plan_info))
            actual = w._int_workspace_buffer[info[9]:info[9]+4].view(torch.int32).item() if info[-1] else 0
            keep[key] = (w,buf,plan,out,ref)
            meta[key] = dict(lengths=lens,info=info,cap=actual,max_abs=err(out,ref),us=[])
    keys = list(graphs)
    rng = random.Random(seed)
    for i in range(4+ROUNDS):
        rng.shuffle(keys)
        if i>=4:
            orders.append(keys.copy())
        for name in keys:
            t = timed(graphs[name])
            if i>=4:
                meta[name]['us'].append(t)
    for name,(_,_,_,out,ref) in keep.items():
        out.fill_(float('nan'))
        graphs[name].replay()
        assert err(out,ref) == meta[name]['max_abs']
    SYNC()
    print(seed,{n:round(median(m['us']),2) for n,m in meta.items()},flush=True)
    return dict(seed=seed,meta=meta,orders=orders)


def run(folder):
    import torch
    from bench import fi
    folder.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.cuda.get_device_properties(0)
    assert dev.multi_processor_count == 36
    env = dict(gpu=dev.name,sm=dev.multi_processor_count,torch=torch.__version__,cuda=torch.version.cuda,
               flashinfer=fi.__version__,python=platform.python_version(),warmup=4,rounds=ROUNDS,inner=16,replays=4)
    (folder/'env.json').write_text(json.dumps(env,indent=2))
    records=[]
    for seed in SEEDS:
        records.append(trial(seed))
        (folder/'samples.json').write_text(json.dumps(records,allow_nan=False,indent=1))
        torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
