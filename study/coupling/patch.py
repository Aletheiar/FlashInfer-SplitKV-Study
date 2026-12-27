"""Generate two local header variants, leaving installed files untouched."""
from pathlib import Path
import importlib.util,hashlib,shutil
def sha(s):return hashlib.sha256(s.encode()).hexdigest()
sort_code=r"""
  // Course experiment. Stable insertion sort on page count; preserve all output maps.
  if (!enable_cuda_graph && window_left < 0 && !disable_split_kv &&
      num_kv_heads % 2 == 0 && num_kv_heads*new_batch_size == 72 &&
      uniform_q_len == 1 && fixed_uniform_q_len) {
    int64_t weights[72];
    for (int u=0;u<(int)new_batch_size;++u) {
      auto req=request_indices[u];
      auto tile=kv_tile_indices[u];
      auto qtile=qo_tile_indices[u];
      int64_t weight=std::min(kv_chunk_size,kv_len_arr[req]-int64_t(tile)*kv_chunk_size);
      int v=u;
      while(v>0 && weights[v-1]<weight) {
        request_indices[v]=request_indices[v-1];
        kv_tile_indices[v]=kv_tile_indices[v-1];
        qo_tile_indices[v]=qo_tile_indices[v-1];
        weights[v]=weights[v-1];
        --v;
      }
      weights[v]=weight;
      request_indices[v]=req;
      kv_tile_indices[v]=tile;
      qo_tile_indices[v]=qtile;
    }
  }
"""
remap=r"""
  unsigned bxNew = blockIdx.x;
  if(gridDim.x*gridDim.z==72 && !(gridDim.z&1) && blockIdx.z >= gridDim.z/2)
    bxNew=gridDim.x-1-bxNew;
  BatchPrefillWithPagedKVCacheDevice<KTraits, SAME_KV_STRIDES>(params, smem_storage, threadIdx, bxNew, blockIdx.z, gridDim.z);
"""
def enable(mode):
    assert mode in ('mirror','record')
    src=Path(importlib.util.find_spec('flashinfer').origin).parent/'data/include'
    a='flashinfer/attention/scheduler.cuh'
    b='flashinfer/attention/prefill.cuh'
    h=(src/a).read_text()
    k=(src/b).read_text()
    anchor='  // step 4: multiply kv_chunk_size by page_size'
    line='  BatchPrefillWithPagedKVCacheDevice<KTraits, SAME_KV_STRIDES>(params, smem_storage);'
    assert h.count(anchor)==k.count(line)==1
    hh=h.replace(anchor,sort_code+anchor)
    patch=remap
    if mode=='record':
        patch=r"""
  unsigned sm; unsigned long long st,en;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(st) :: "memory");
""" + remap + r"""
  __syncthreads();
  if (!(threadIdx.x | threadIdx.y | threadIdx.z)) {
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(en) :: "memory");
    auto a = reinterpret_cast<unsigned long long*>(reinterpret_cast<char*>(params.q) + 4194304);
    auto i = (blockIdx.z*gridDim.x + blockIdx.x)*6;
    a[i]=sm; a[i+1]=st; a[i+2]=en; a[i+3]=params.request_indices[bxNew];
    a[i+4]=params.kv_tile_indices[bxNew]; a[i+5]=KTraits::CTA_TILE_KV;
  }
"""
    kk=k.replace(line,patch)
    digest=sha(hh+kk)
    from flashinfer.jit import env
    local=Path.home()/'.cache'/('fi-course-pair-'+digest[:16])/'include'
    if not (local/b).exists() or (local/b).read_text()!=kk:
        shutil.copytree(src,local,dirs_exist_ok=True)
        (local/a).write_text(hh)
        (local/b).write_text(kk)
    assert (local/a).read_text()==hh
    env.FLASHINFER_INCLUDE_DIR=local
    return dict(header=sha(h+k),instrumented=digest)

