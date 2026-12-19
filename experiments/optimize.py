"""Run in experiments/ on the target GPU. Never replace a prior run."""
import argparse, csv, json, math, platform, random, statistics
from pathlib import Path
import torch, triton
from bench import DT, SHAPES, fi, inputs, paged_inputs, reference, SYNC
from extra import capture, timed, kernels, err
from model import automatic

SEED=1220
CAPS=[8192,4096,2224,2048,1024,512]
MAIN=['4-4-4-4','7-3-3-3','10-2-2-2','13-1-1-1']
def save(path, obj):
    path.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')

def library(q,kv,args):
    buf=torch.empty(128*1024**2,dtype=torch.uint8,device='cuda')
    w=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout='NHD',use_tensor_cores=True,backend='fa2')
    w.plan(*args,q_data_type=DT,kv_data_type=DT)
    out=torch.empty_like(q)
    def run():
        w.run(q,kv,out=out)
    run()
    info=list(map(int,w._plan_info))
    cap=w._int_workspace_buffer[info[9]:info[9]+4].view(torch.int32).item() if info[-1] else 0
    return run,out,cap,info

def correctness():
    tests=[]
    for lengths in ([32,64,272,1040],[19,63,257,1029]):
        for shuffle in (False,True):
            torch.manual_seed(SEED)
            q,kv,args=paged_inputs(lengths,shuffle,SEED)
            ref=reference(q,kv,args)
            if not shuffle:
                dense=ref.clone()
            assert torch.equal(ref,dense)
            run,lib,libcap,info=library(q,kv,args)
            e={'fa2':err(lib,ref)}
            outputs={}
            for ver in ['v1','v2']:
                ops,out=kernels(q,kv,args[1],args[0],lengths,256,ver)
                ops['pipeline']()
                e[ver]=err(out,ref)
                e[ver+'_fa2']=err(out,lib.float())
                outputs[ver]=out
            e['v1_v2']=err(outputs['v1'],outputs['v2'].float())
            tests.append(dict(lengths=lengths,shuffled=shuffle,cap=256,libcap=libcap,
                              indptr=args[0].tolist(),pages=args[1].tolist(),tail=args[2].tolist(),
                              ref_permutation_error=err(ref,dense),max_abs=e))
            print(lengths,shuffle,e,flush=True)
    return tests

def measure(key,rng):
    q,kv,args=inputs(SHAPES[key])
    lengths=[n*1024 for n in SHAPES[key]]
    ref=reference(q,kv,args)
    run,lib,auto,info=library(q,kv,args)
    assert automatic(lengths)==(auto,info[0])
    caps=CAPS if key==MAIN[-1] else [auto]
    if key==MAIN[-1]:assert auto==2224
    graphs,meta,lifetimes,outs={},{},[],{}
    def add(label,cap,fn,out=None):
        graphs[label]=capture(lambda _:fn())
        meta[label]=dict(cap=cap,tiles=sum(math.ceil(n/cap) for n in lengths))
        if out is not None:
            outs[label]=out
            meta[label]['max_abs']=err(out,ref)
    add('fa2',auto,run,lib)
    resources={}
    for ver in ['v1','v2']:
        for cap in ([auto] if ver=='v1' else caps):
            ops,z=kernels(q,kv,args[1],args[0],lengths,cap,ver)
            lifetimes.append((ops,z))
            launch=ops['partial']()
            resources[ver]=dict(registers=launch.n_regs,spills=launch.n_spills,
                                shared=launch.metadata.shared,warps=launch.metadata.num_warps)
            if ver=='v2':
                for stage in ['partial','merge']:
                    add(stage+'_'+str(cap),cap,ops[stage])
            add(ver+'_'+str(cap),cap,ops['pipeline'],z)
    times={k:[] for k in graphs}
    order=list(graphs)
    orders=[]
    for i in range(35):
        rng.shuffle(order)
        if i>=4:orders.append(order.copy())
        for k in order:
            value=timed(graphs[k])
            if i>=4:times[k].append(value)
    for label,out in outs.items():
        graphs[label].replay()
        assert err(out,ref)==meta[label]['max_abs']
    SYNC()
    print(key,resources,{k:round(statistics.median(t),4) for k,t in times.items()},flush=True)
    return dict(shape=key,auto=auto,plan=info,resources=resources,meta=meta,times_us=times,order=orders)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,required=True)
    dest=ap.parse_args().out
    dest.mkdir(exist_ok=False)
    torch.backends.cuda.matmul.allow_tf32=False
    dev=torch.cuda.get_device_properties(0)
    save(dest/'env.json',dict(gpu=dev.name,sm_count=dev.multi_processor_count,L2_bytes=dev.L2_cache_size,
         torch=torch.__version__,flashinfer=fi.__version__,triton=triton.__version__,cuda=torch.version.cuda,
         python=platform.python_version(),seed=SEED,rounds=31,warmups=4,inner=16,replays=4))
    save(dest/'correctness.json',correctness())
    torch.manual_seed(SEED)
    rng=random.Random(SEED)
    samples=[]
    with (dest/'summary.csv').open('w',newline='') as file:
        wr=csv.writer(file,lineterminator='\n')
        wr.writerow('shape kernel cap tiles median_us q1_us q3_us max_abs kv_GBs'.split())
        for key in MAIN:
            rec=measure(key,rng)
            samples.append(rec)
            save(dest/'samples.json',samples)
            for label,vals in rec['times_us'].items():
                v=sorted(vals)
                m=rec['meta'][label]
                # Only whole pipelines get a logical KV bandwidth.
                bw=64*2**20/(1000*v[15]) if 'max_abs' in m else ''
                wr.writerow([key,label,m['cap'],m['tiles'],v[15],v[8],v[22],m.get('max_abs',''),bw])
            file.flush()
            torch.cuda.empty_cache()
if __name__=='__main__':main()
