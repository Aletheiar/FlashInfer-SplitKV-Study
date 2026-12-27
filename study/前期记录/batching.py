"""One graph, same request set. Compare order, serial partitions, and a fixed cap."""
import argparse
from itertools import accumulate
from pathlib import Path
from statistics import median
import json
import random
import platform

SEEDS = (1310, 2417, 3971)
ROUNDS = 25
CASES = {
    'token': [13312] + [384]*6 + [768, 1],
    'skew': [13312] + [384]*8,
    'flat': [1824]*7 + [1808]*2,
    'many': [13312] + [96]*17 + [80]*18,
}


def designs(key):
    n = len(CASES[key])
    orig = list(range(n))
    def move(i):
        rows = orig[1:]
        rows.insert(i, 0)
        return rows
    # A slice boundary means two serial calls. The unpermuted splits write
    # to disjoint slices of one output tensor, so no scatter or concat is needed.
    specs = dict(whole=(orig,[n],None), middle=(move(n//2),[n],None),
                 last=(move(n-1),[n],None), long_alone=(orig,[1,n],None),
                 tail_alone=(orig,[n-1,n],None), cap1k=(orig,[n],64))
    if key == 'token':
        specs.update(prefix=(orig[:-1],[n-1],None), prefix1k=(orig[:-1],[n-1],64))
    if key == 'many':
        for pos in (4,8,9,13,17,22,26,27,31):
            specs[f'pos{pos+1}'] = (move(pos),[n],None)
        specs['last1k'] = (move(n-1),[n],64)
    return specs


def trial(key, seed):
    import torch
    from bench import paged_inputs, reference, DT, fi, SYNC
    from extra import capture, timed, err
    lens = CASES[key]
    torch.manual_seed(seed)
    q,kv,args = paged_inputs(lens,True,seed)
    pool = [kv]+[kv.clone() for _ in range(3)]
    ref = reference(q,kv,args)
    ptr = args[0].tolist()
    graphs, keep, meta, orders = {}, {}, {}, []
    def ids(rows):
        return torch.tensor(rows,device='cuda',dtype=torch.int32)

    def prepare(rows, stops, cap):
        query = q if rows == list(range(len(q))) else q.index_select(0,ids(rows))
        out = torch.empty_like(query)
        answer = ref.index_select(0,ids(rows))
        calls, plans = [], []
        start = 0
        for stop in stops:
            group = rows[start:stop]
            idx = torch.cat([args[1][ptr[r]:ptr[r+1]] for r in group])
            ind = ids([0]+list(accumulate(ptr[r+1]-ptr[r] for r in group)))
            tails = args[2].index_select(0,ids(group))
            plan = (ind,idx,tails,*args[3:])
            buf = torch.empty(32*1024**2, dtype=torch.uint8,device='cuda')
            wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',
                                                             use_tensor_cores=True,backend='fa2')
            wrapper.plan(*plan,q_data_type=DT,kv_data_type=DT,fixed_split_size=cap)
            info = list(map(int,wrapper._plan_info))
            actual = wrapper._int_workspace_buffer[info[9]:info[9]+4].view(torch.int32).item() if info[-1] else 0
            plans.append(dict(rows=group,info=info,cap=actual))
            calls.append((wrapper,query[start:stop],out[start:stop],plan,buf))
            start = stop
        def run(i):
            for w,x,y,_,_ in calls:
                w.run(x,pool[i%4],out=y)
        g = capture(run)
        return g,(calls,out,answer),dict(plans=plans,max_abs=err(out,answer),us=[])

    for name,spec in designs(key).items():
        graphs[name],keep[name],meta[name] = prepare(*spec)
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
    for name,(_,out,answer) in keep.items():
        out.fill_(float('nan'))
        graphs[name].replay()
        assert err(out,answer) == meta[name]['max_abs']
        rows = designs(key)[name][0]
        if name in ('middle','last') or name.startswith('pos'):
            assert torch.equal(out,keep['whole'][1].index_select(0,ids(rows)))
            meta[name]['equal_after_permutation'] = True
        if name == 'last1k':
            assert torch.equal(out,keep['cap1k'][1].index_select(0,ids(rows)))
            meta[name]['equal_after_permutation'] = True
    SYNC()
    print(seed,key,{n:round(median(m['us']),2) for n,m in meta.items()},flush=True)
    return dict(seed=seed,case=key,lengths=lens,meta=meta,orders=orders)


def run(folder):
    import torch
    from bench import fi
    folder.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32 = False
    dev = torch.cuda.get_device_properties(0)
    assert dev.multi_processor_count==36
    env = dict(gpu=dev.name,sm=dev.multi_processor_count,torch=torch.__version__,cuda=torch.version.cuda,
               flashinfer=fi.__version__,python=platform.python_version(),warmup=4,rounds=ROUNDS,inner=16,replays=4)
    (folder/'env.json').write_text(json.dumps(env,indent=2))
    records=[]
    for seed in SEEDS:
        keys=list(CASES)
        random.Random(seed).shuffle(keys)
        for key in keys:
            records.append(trial(key,seed))
            (folder/'samples.json').write_text(json.dumps(records,allow_nan=False,indent=1))
            torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,required=True)
    run(parser.parse_args().out)
