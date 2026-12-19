"""Paired KV rotation, two-stage Triton decode and plan timing. Run inside experiments/."""
import argparse, csv, json, math, platform, random, statistics, time
from pathlib import Path
import torch
import triton
import triton.language as tl
from bench import fi, P, H, G, D, DT, inputs, reference, SHAPES, SYNC
from model import automatic

@triton.jit
def partial(Q, KV, Pages, Indptr, Tasks, O, L):
    # Tasks contains (request, request-local start, exclusive end).
    t = tl.program_id(0)
    h = tl.program_id(1)
    row = tl.load(Tasks + 3*t)
    offset = tl.load(Indptr + row)
    lo = tl.load(Tasks + 3*t+1)
    hi = tl.load(Tasks + 3*t+2)
    d = tl.arange(0, 128)
    q = tl.load(Q + (row*32+h)*128 + d).to(tl.float32)
    m = -float("inf")
    den = 0.0
    acc = tl.zeros([128], tl.float32)
    for i in range(lo, hi, 32):
        j = i + tl.arange(0, 32)
        valid = j < hi
        page = tl.load(Pages + offset + j//16, valid, 0)
        addr = ((page*2*16 + j%16)*8 + h//4)*128
        k = tl.load(KV + addr[:, None] + d[None, :], valid[:, None], 0.).to(tl.float32)
        v = tl.load(KV + addr[:, None] + d[None, :] + 16384, valid[:, None], 0.).to(tl.float32)
        x = tl.where(valid, tl.sum(k * q[None, :], 1) * 0.08838834764831845, -float("inf"))
        new_m = tl.maximum(m, tl.max(x, 0))
        corr = tl.exp(m - new_m)
        prob = tl.exp(x - new_m)
        den = den*corr + tl.sum(prob, 0)
        acc = acc*corr + tl.sum(v*prob[:, None], 0)
        m = new_m
    tl.store(O + (t*32+h)*128 + d, acc / den)
    tl.store(L + t*32+h, m + tl.log(den))

@triton.jit
def _step(q, k, v, valid, m, z, u):
    scores = tl.sum(k*q[None,:],1) * 0.08838834764831845
    x = tl.where(valid, scores, -float("inf"))
    ref = tl.maximum(m, tl.max(x,0))
    r = tl.exp(m-ref)
    prob = tl.exp(x-ref)
    return ref, z*r+tl.sum(prob,0), u*r+tl.sum(v*prob[:,None],0)

@triton.jit
def partial_v2(Q, KV, Pages, Indptr, Tasks, O, L):
    # Four query heads share each logical K/V tile and keep separate online states.
    t, g = tl.program_id(0), tl.program_id(1)
    row = tl.load(Tasks + 3*t)
    offset = tl.load(Indptr + row)
    lo, hi = tl.load(Tasks+3*t+1), tl.load(Tasks+3*t+2)
    d = tl.arange(0,128)
    qbase = Q + (row*32+g*4)*128
    q0 = tl.load(qbase+d).to(tl.float32)
    q1 = tl.load(qbase+128+d).to(tl.float32)
    q2 = tl.load(qbase+256+d).to(tl.float32)
    q3 = tl.load(qbase+384+d).to(tl.float32)
    m0, m1, m2, m3 = -float("inf"), -float("inf"), -float("inf"), -float("inf")
    z0, z1, z2, z3 = 0., 0., 0., 0.
    u0 = tl.zeros([128], tl.float32)
    u1 = tl.zeros([128], tl.float32)
    u2 = tl.zeros([128], tl.float32)
    u3 = tl.zeros([128], tl.float32)
    for i in range(lo,hi,32):
        j = i + tl.arange(0,32)
        valid = j < hi
        page = tl.load(Pages + offset + j//16, valid, 0)
        addr = ((page*2*16+j%16)*8+g)*128
        base = KV + addr[:,None] + d[None,:]
        k = tl.load(base, valid[:,None], 0.).to(tl.float32)
        v = tl.load(base+16384, valid[:,None], 0.).to(tl.float32)
        m0,z0,u0 = _step(q0,k,v,valid,m0,z0,u0)
        m1,z1,u1 = _step(q1,k,v,valid,m1,z1,u1)
        m2,z2,u2 = _step(q2,k,v,valid,m2,z2,u2)
        m3,z3,u3 = _step(q3,k,v,valid,m3,z3,u3)
    p = t*32+g*4
    tl.store(O+p*128+d, u0/z0)
    tl.store(O+(p+1)*128+d, u1/z1)
    tl.store(O+(p+2)*128+d, u2/z2)
    tl.store(O+(p+3)*128+d, u3/z3)
    tl.store(L+p, m0+tl.log(z0))
    tl.store(L+p+1, m1+tl.log(z1))
    tl.store(L+p+2, m2+tl.log(z2))
    tl.store(L+p+3, m3+tl.log(z3))

@triton.jit
def merge(O, L, Starts, Out, N:tl.constexpr):
    r = tl.program_id(0)
    h = tl.program_id(1)
    j = tl.load(Starts+r) + tl.arange(0, N)
    mask = j < tl.load(Starts+r+1)
    s = tl.load(L + j*32+h, mask, -float('inf'))
    z = tl.exp(s - tl.max(s, 0))
    d = tl.arange(0, 128)
    o = tl.load(O + (j[:, None]*32+h)*128+d[None, :], mask[:, None], 0.)
    tl.store(Out + (r*32+h)*128 + d, tl.sum(o*z[:, None], 0)/tl.sum(z, 0))

def kernels(q, kv, pages, indptr, lengths, cap, version="v1"):
    tasks, starts = [], [0]
    for r, n in enumerate(lengths):
        tasks.extend((r, i, min(i+cap,n)) for i in range(0,n,cap))
        starts.append(len(tasks))
    n = len(tasks)
    block = triton.next_power_of_2(max(b-a for a,b in zip(starts, starts[1:])))
    tasks, starts = [torch.tensor(x,device='cuda',dtype=torch.int32) for x in (tasks,starts)]
    states = torch.empty((n,H,D),device='cuda')
    lse = torch.empty((n,H),device='cuda')
    out = torch.empty_like(q)
    assert version in ("v1","v2")
    fn,heads = (partial,H) if version=="v1" else (partial_v2,G)
    def part():
        return fn[(n,heads)](q,kv,pages,indptr,tasks,states,lse,num_warps=4)
    def reduce():
        merge[(len(q),H)](states,lse,starts,out,block,num_warps=4)
    def both():
        part()
        reduce()
    return dict(partial=part,merge=reduce,pipeline=both),out

def capture(fn):
    for i in range(4):
        fn(i)
    SYNC()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for i in range(16):
            fn(i)
    for _ in range(4):
        graph.replay()
    SYNC()
    return graph

def timed(graph):
    a,b = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
    a.record()
    for _ in range(4):
        graph.replay()
    b.record()
    b.synchronize()
    return a.elapsed_time(b)*1000/64

def err(out,ref):
    x = (out.float()-ref).abs()
    assert torch.isfinite(x).all() and x.max().item()<.002
    return x.max().item()

def probe(shape, rng):
    q,kv,args = inputs(SHAPES[shape])
    lengths = [x*1024 for x in SHAPES[shape]]
    ref = reference(q,kv,args)
    pool_n = 256//(sum(SHAPES[shape])*4)
    pool = [kv]+[kv.clone() for _ in range(pool_n-1)]
    assert len(set(x.data_ptr() for x in pool)) == pool_n
    graphs,errors,wrappers,outputs = {},{},{},{}
    rotate = shape in ('1x4','4-4-4-4','13-1-1-1')
    for mode in ('auto','off'):
        buf = torch.empty(128*1024**2,dtype=torch.uint8,device='cuda')
        w = fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
        kw = dict(q_data_type=DT,kv_data_type=DT,disable_split_kv=mode=='off')
        w.plan(*args,**kw)
        wrappers[mode]=(w,buf,kw)
        if mode=='auto':
            info = list(map(int,w._plan_info))
            cap = w._int_workspace_buffer[info[9]:info[9]+4].view(torch.int32).item()
            assert (cap,info[0])==automatic(lengths)
        for count in ([1,pool_n] if rotate else [1]):
            label = mode+('_fixed' if count==1 else '_rotate')
            out = torch.empty_like(q)
            outputs[label]=out
            graphs[label]=capture(lambda i: w.run(q,pool[i%count],out=out))
            errors[label]=err(out,ref)
    if shape!='1x4':
        ops,z = kernels(q,kv,args[1],args[0],lengths,cap)
        for name,fn in ops.items():
            graphs[name]=capture(lambda i:fn())
        errors['pipeline']=err(z,ref)
    seq = list(graphs)
    samples = {k:[] for k in seq}
    for i in range(35):
        rng.shuffle(seq)
        for k in seq:
            value = timed(graphs[k])
            if i>=4:
                samples[k].append(value)
    for name,out in outputs.items():
        assert err(out,ref)==errors[name]
    print(shape,cap,{k:round(statistics.median(v),3) for k,v in samples.items()},errors,flush=True)
    plans={}
    if shape=='13-1-1-1':
        w,buf,kw=wrappers['auto']
        # CPU time of the calling thread, wall time up to API return, explicit tail wait.
        # GPU metadata can induce internal transfers in plan(). Also time CPU-only model.
        cpu_args=tuple(x.cpu() if torch.is_tensor(x) else x for x in args)
        timings={'device':args,'host':cpu_args}
        plans={k:[] for k in (*timings,'model')}
        for i in range(111):
            keys=list(timings)
            rng.shuffle(keys)
            for k in keys:
                SYNC()
                t0=time.perf_counter_ns()
                c0=time.thread_time_ns()
                w.plan(*timings[k],**kw)
                c1=time.thread_time_ns()
                t1=time.perf_counter_ns()
                SYNC()
                t2=time.perf_counter_ns()
                if i>=10:
                    plans[k].append([(c1-c0)/1000,(t1-t0)/1000,(t2-t1)/1000])
            a=time.perf_counter_ns()
            for _ in range(50):
                automatic(lengths)
            if i>=10:
                plans['model'].append((time.perf_counter_ns()-a)/50000)
        print('plan',[(k,list(map(statistics.median,zip(*v)))) for k,v in plans.items() if k!='model'],flush=True)
    return dict(shape=shape,cap=cap,tiles=info[0],pool=pool_n if rotate else 1,
                times_us=samples,errors=errors,plans=plans)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    d=ap.parse_args().out
    d.mkdir(exist_ok=False)
    torch.manual_seed(1214)
    torch.backends.cuda.matmul.allow_tf32=False
    rng=random.Random(1214)
    dev=torch.cuda.get_device_properties(0)
    env=dict(gpu=dev.name,sm_count=dev.multi_processor_count,L2_bytes=dev.L2_cache_size,
             torch=torch.__version__,flashinfer=fi.__version__,triton=triton.__version__,
             cuda=torch.version.cuda,python=platform.python_version(),rounds=31,inner=16,replays=4,seed=1214)
    (d/'env.json').write_text(json.dumps(env,indent=2))
    raw=[]
    with (d/'summary.csv').open('w',newline='') as file:
        wr=csv.writer(file)
        wr.writerow('shape method median_us q1_us q3_us max_abs chunk_tokens tiles pool_mib'.split())
        for key in ('1x4','4-4-4-4','7-3-3-3','10-2-2-2','13-1-1-1'):
            record=probe(key,rng)
            for k,values in record['times_us'].items():
                v=sorted(values)
                wr.writerow([key,k,v[15],v[8],v[22],record['errors'].get(k,''),record['cap'] if not k.startswith('off') else 0,
                             record['tiles'] if not k.startswith('off') else len(SHAPES[key]),
                             256 if k.endswith('rotate') else sum(SHAPES[key])*4])
            raw.append(record)
            (d/'samples.json').write_text(json.dumps(raw,indent=2))
            file.flush()
            torch.cuda.empty_cache()
if __name__=='__main__':
    main()
