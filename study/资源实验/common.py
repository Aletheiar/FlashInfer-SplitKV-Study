import torch,random,json,time,platform,sys,math,hashlib
from pathlib import Path
from statistics import median as med
from bench import DT,fi,reference,paged_inputs,SYNC
torch.backends.cuda.matmul.allow_tf32=False
def start(folder,**kw):
    folder=Path(folder)
    folder.mkdir(exist_ok=False,parents=True)
    dev=torch.cuda.get_device_properties(0)
    assert dev.multi_processor_count==36 and fi.__version__=='0.7.6.post1'
    info=dict(gpu=dev.name,sm=dev.multi_processor_count,l2=dev.L2_cache_size,torch=torch.__version__,cuda=torch.version.cuda,
              triton=__import__('triton').__version__,fi=fi.__version__,driver=__import__('subprocess').check_output(['nvidia-smi','--query-gpu=driver_version','--format=csv,noheader']).decode().strip(),
              os=platform.release(),python=platform.python_version(),argv=sys.argv,time=time.strftime('%Y-%m-%d %H:%M:%S'),
              sha256={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('.').glob('*.py')},**kw)
    (folder/'env.json').write_text(json.dumps(info,indent=2))
    return folder
def save(folder,rec):
    with (folder/'raw.jsonl').open('a') as f:f.write(json.dumps(rec,allow_nan=False,separators=(',',':'))+'\n')
def plan(args,cap=None,off=False,layout='NHD',buf=None):
    if buf is None:buf=torch.empty(16*1024**2,device='cuda',dtype=torch.uint8)
    w=fi.BatchDecodeWithPagedKVCacheWrapper(buf,kv_layout=layout,use_tensor_cores=True,backend='fa2')
    w.plan(*args,q_data_type=DT,kv_data_type=DT,disable_split_kv=off,fixed_split_size=cap//16 if cap else None)
    info=list(map(int,w._plan_info))
    def at(i,n=1):return w._int_workspace_buffer[info[i]:info[i]+4*n].view(torch.int32)
    w.views=[at(i,info[0]) for i in (4,5,6)]
    w.m=dict(info=info,cap=at(9).item() if info[-1] else 0)
    return w
def error(out,ref):
    e=(out.float()-ref).abs().max().item()
    assert 0<=e<.002,e
    return e
def graph(func,inner):
    for i in range(3):func()
    SYNC()
    g=torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for i in range(inner):func()
    g.replay()
    SYNC()
    return g
def measure(calls,seed,div,rounds=21,warm=4,pre=None):
    order=list(calls)
    rng=random.Random(seed)
    events=[torch.cuda.Event(enable_timing=True) for _ in range(2)]
    vals={k:[] for k in calls}
    orders=[]
    for i in range(warm+rounds):
        rng.shuffle(order)
        if i>=warm: orders.append(order.copy())
        for k in order:
            if pre:pre(k)
            a,b=events
            a.record()
            calls[k].replay()
            b.record()
            b.synchronize()
            if i>=warm:vals[k].append(a.elapsed_time(b)*1e3/div)
    return dict(us=vals,orders=orders,div=div,warmup=warm,shuffle=seed)
