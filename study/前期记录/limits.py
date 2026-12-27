"""Controlled occupancy intervention, with a single Triton 3.6.0 binary."""
import argparse, ctypes, hashlib, json, platform, random
from pathlib import Path
from statistics import median
import torch, triton
from bench import inputs, reference, SYNC, fi
from extra import partial_v2, merge, err

SEEDS=(251,509,997)
ROUNDS=21
WARM=4
INNER=8
KIB=(1,28,40)


def capture(run):
    for _ in range(3): run()
    SYNC()
    graph=torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(INNER): run()
    graph.replay()
    SYNC()
    return graph


def interleave(graphs,seed):
    times={k:[] for k in graphs}
    order=[]
    keys=list(graphs)
    rng=random.Random(seed)
    a,b=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    for i in range(WARM+ROUNDS):
        rng.shuffle(keys)
        if i>=WARM: order.append(keys.copy())
        for k in keys:
            a.record()
            graphs[k].replay()
            b.record()
            b.synchronize()
            if i>=WARM: times[k].append(a.elapsed_time(b)*1000/INNER)
    return dict(times=times,order=order)


def driver_limit(fn,bytes_):
    out=ctypes.c_int()
    driver=ctypes.CDLL('libcuda.so.1')
    status=driver.cuOccupancyMaxActiveBlocksPerMultiprocessor(
        ctypes.byref(out),ctypes.c_void_p(fn.function),64,ctypes.c_size_t(bytes_))
    assert status==0
    return out.value


def run_one(seed):
    torch.manual_seed(seed)
    q,kv,args=inputs([16])
    ref=reference(q,kv,args)
    graphs,keep,meta={},{},{}
    def ids(xs):return torch.tensor(xs,device='cuda',dtype=torch.int32)
    def prepare(t,fn,kib,params,starts):
        assert fn.packed_metadata==(2,1,1024) and kib*1024>=fn.metadata.shared
        packed=(2,1,kib*1024)
        out=torch.empty_like(q)
        def run():
            stream=torch.cuda.current_stream().cuda_stream
            fn.run(t,8,1,stream,fn.function,packed,None,None,None,*params)
            merge[(1,32)](params[-2],params[-1],starts,out,triton.next_power_of_2(t),num_warps=4)
        return capture(run),out,run
    functions=set()
    for t in range(7,22):
        edges=[(512*j//t)*32 for j in range(t+1)]
        tasks=ids([(0,a,b) for a,b in zip(edges,edges[1:])])
        starts=ids([0,t])
        states=torch.empty((t,32,128),device='cuda')
        lse=torch.empty((t,32),device='cuda')
        params=(q,kv,args[1],args[0],tasks,states,lse)
        fn=partial_v2[(t,8)](*params,num_warps=2)
        functions.add(fn.function)
        for kib in KIB:
            label=f'{kib}/{t}'
            g,out,run=prepare(t,fn,kib,params,starts)
            graphs[label]=g
            keep[label]=(run,out)
            meta[label]=dict(max_abs=err(out,ref),blocks=8*t,smem_kib=kib,tiles=t)
    assert len(functions)==1
    occ={k:driver_limit(fn,k*1024) for k in KIB}
    assert list(occ.values())==[4,3,2],occ
    results=interleave(graphs,seed)
    for k,(_,out) in keep.items():
        out.fill_(float('nan'))
        graphs[k].replay()
        assert err(out,ref)==meta[k]['max_abs']
        assert torch.equal(out,keep['1/'+k.split('/')[1]][1])
    print(seed,occ,{k:[round(median(results['times'][f'{k}/{t}'])) for t in range(7,22)] for k in KIB},flush=True)
    return dict(seed=seed,occupancy=occ,registers=fn.n_regs,spills=fn.n_spills,identical=True,
                cubin=hashlib.sha256(fn.asm['cubin']).hexdigest(),meta=meta,**results)


def main(name,worker,seeds):
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',required=True,type=Path)
    dest=ap.parse_args().out
    dest.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32=False
    dev=torch.cuda.get_device_properties(0)
    assert dev.multi_processor_count==36
    env=dict(study=name,gpu=dev.name,sm=36,L2=dev.L2_cache_size,torch=torch.__version__,
             flashinfer=fi.__version__,triton=triton.__version__,cuda=torch.version.cuda,
             python=platform.python_version(),inner=INNER,rounds=ROUNDS,warmup=WARM)
    (dest/'env.json').write_text(json.dumps(env,indent=2))
    data=[]
    for seed in seeds:
        data.append(worker(seed))
        (dest/'samples.json').write_text(json.dumps(data,indent=1,allow_nan=False))
        torch.cuda.empty_cache()


if __name__=='__main__': main('limits',run_one,SEEDS)
