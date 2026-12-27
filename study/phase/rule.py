from predict import pairs
def distance(h,t,k):
    def task(j):return (j%t+(j//t)*k)%t
    return min((min((task(i)-task(j))%t,(task(j)-task(i))%t) for i,j in pairs(h*t)),default=t)
def best(h,t):
    if not (2<=h<=8 and t<=36 and 36<h*t<=72):return 0
    return max(range(t),key=lambda k:distance(h,t,k))
def code():
    entries=[]
    for h in range(2,9):
        for t in range(1,37):
            k=best(h,t)
            if k:
                v=sum(((i*k)%t)<<(6*i) for i in range(h))
                entries.append('case %d: packed=%dULL; break;'%(t*16+h,v))
    return """
  unsigned bxNew=blockIdx.x;
  unsigned long long packed=0;
  if(gridDim.z<=8 && gridDim.x<=36){
    switch (gridDim.x*16+gridDim.z) {
      %s
      default: break;
    }
    bxNew += (packed>>(blockIdx.z*6)) & 63ULL;
    if (bxNew>=gridDim.x) bxNew-=gridDim.x;
  }
  BatchPrefillWithPagedKVCacheDevice<KTraits, SAME_KV_STRIDES>(params, smem_storage, threadIdx, bxNew, blockIdx.z, gridDim.z);
"""%'\n      '.join(entries)

