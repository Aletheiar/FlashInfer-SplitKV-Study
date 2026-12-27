"""Instrumentation in a private FlashInfer JIT workspace. No writes to installed headers."""
import os,hashlib,shutil
from pathlib import Path
def enable(mode='trace'):
    import importlib.util
    fi=Path(importlib.util.find_spec('flashinfer').origin).parent
    src=fi/'data/include'
    name='flashinfer/attention/prefill.cuh'
    s=(src/name).read_text()
    line='  BatchPrefillWithPagedKVCacheDevice<KTraits, SAME_KV_STRIDES>(params, smem_storage);'
    assert s.count(line)==1
    # Caller supplies a contiguous FP16 q view on a larger allocation with a dedicated trace tail.
    patch=r"""
  unsigned long long st, en;
  unsigned int sm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(st) :: "memory");
""" + line + r"""
  __syncthreads();
  if (!(threadIdx.x | threadIdx.y | threadIdx.z)) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(en) :: "memory");
    auto a = reinterpret_cast<unsigned long long*>(reinterpret_cast<char*>(params.q) + 4194304);
    auto i = (blockIdx.z*gridDim.x + blockIdx.x)*6;
    a[i]=sm; a[i+1]=st; a[i+2]=en;
    a[i+3]=params.request_indices[blockIdx.x]; a[i+4]=params.kv_tile_indices[blockIdx.x];
    a[i+5]=KTraits::CTA_TILE_KV;
  }
"""
    # Rotate task index only for heads 4..7; permute all tasks within a head.
    remap=r"""
  unsigned bxNew = blockIdx.x;
  unsigned step = STEP;
  if (blockIdx.z >= HALFH) {
    bxNew += step;
    if (bxNew >= gridDim.x) bxNew -= gridDim.x;
  }
  BatchPrefillWithPagedKVCacheDevice<KTraits, SAME_KV_STRIDES>(params, smem_storage, threadIdx, bxNew, blockIdx.z, gridDim.z);
"""
    remap=remap.replace('HALFH','(gridDim.z >> 1)' if mode in ('htrack','hmove') else '4')
    if mode in ('track','move','htrack','hmove'):
        shift='*(reinterpret_cast<const unsigned int*>(reinterpret_cast<const char*>(params.q) + 4194304 - 4))'
        changed=remap.replace('STEP',shift)
        patch=patch.replace(line,changed).replace('indices[blockIdx.x]','indices[bxNew]') if mode in ('track','htrack') else changed
    elif mode=='rotate':
        patch=remap.replace('STEP','1').replace('>= 4','>= (gridDim.z >> 1)')
    elif mode=='opposite':
        patch=remap.replace('STEP','(gridDim.x >> 1)').replace('>= 4','>= (gridDim.z >> 1)')
    elif mode=='extra':
        patch=remap.replace('STEP','(gridDim.x==11 ? 3 : 2)').replace('>= 4','>= (gridDim.z >> 1)')
    elif mode=='static':
        patch=remap.replace('STEP','(gridDim.x == 9 || gridDim.x == 6) ? 1 : 0')
    else:assert mode=='trace'
    mod=s.replace(line,patch)
    digest=hashlib.sha256(mod.encode()).hexdigest()
    root=Path.home()/'.cache'/('fi-course-probe-'+digest[:16])
    local=root/'include'
    if not (local/name).exists():
        shutil.copytree(src,local,dirs_exist_ok=True)
        (local/name).write_text(mod)
    os.environ['FLASHINFER_WORKSPACE_BASE']=str(root)
    from flashinfer.jit import env
    env.FLASHINFER_INCLUDE_DIR=local
    return dict(header=hashlib.sha256(s.encode()).hexdigest(),instrumented=digest)
def padded(q,blocks,step=0):
    import torch
    assert q.numel()*q.element_size()<=4194300 and q.dtype==torch.float16
    space=torch.empty(4194304+blocks*48,device='cuda',dtype=torch.uint8)
    query=space[:q.numel()*2].view(torch.float16).view_as(q)
    query.copy_(q)
    space[4194300:4194304].view(torch.int32).fill_(step)
    trace=space[4194304:].view(torch.int64).view(-1,6)
    trace.fill_(-1)
    return query,trace
if __name__=='__main__':
    print(enable(),flush=True)
    from bench import *
    q,k,args=inputs([13]+[1]*8)
    q,t=padded(q,72)
    w=fi.BatchDecodeWithPagedKVCacheWrapper(torch.empty(16*1024**2,device='cuda',dtype=torch.uint8),kv_layout='NHD',use_tensor_cores=True,backend='fa2')
    w.plan(*args,q_data_type=DT,kv_data_type=DT)
    for i in range(3):
        out=w.run(q,k)
        print(t[::9].cpu(), flush=True)
    assert t.min()>=0 and (out-reference(q,k,args)).abs().max()<.002

