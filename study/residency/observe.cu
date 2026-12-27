#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
using U=unsigned long long;
struct Out{U sm,t,e;};
#define CK(call) do{auto x=(call);if(x!=cudaSuccess){fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(x));exit(2);}}while(0)
__device__ __forceinline__ U timer(){U t;asm volatile("mov.u64 %0, %%globaltimer;":"=l"(t)::"memory");return t;}
__global__ void observe(Out* out,int mark,int kind,int us){
  unsigned i=blockIdx.x+gridDim.x*(blockIdx.y+gridDim.y*blockIdx.z);
  unsigned sm;asm volatile("mov.u32 %0, %%smid;":"=r"(sm));
  U t=timer();
  int delay=kind==0?us:((kind==1?(i%36)==mark:(i%36)!=mark)?8*us:us);
  if(!threadIdx.x){
    while(timer()-t<delay*1000ull){}
    out[i]={sm,t,timer()};
  }
  __syncthreads();
}
int main(){
 int device=0,version,drv,maxsm;
 CK(cudaRuntimeGetVersion(&version));CK(cudaDriverGetVersion(&drv));
 cudaDeviceProp prop;CK(cudaGetDeviceProperties(&prop,0));
 CK(cudaDeviceGetAttribute(&maxsm,cudaDevAttrMaxSharedMemoryPerBlockOptin,0));
 fprintf(stderr,"%s CUDA %d driver %d SM %d shared %d\n",prop.name,version,drv,prop.multiProcessorCount,maxsm);
 CK(cudaFuncSetAttribute(observe,cudaFuncAttributeMaxDynamicSharedMemorySize,maxsm));
 Out *p;CK(cudaMalloc(&p,sizeof(Out)*2048));
 int n,b,sh,d,y,m,k,us,rep;
 while(scanf("%d%d%d%d%d%d%d%d%d",&n,&b,&sh,&d,&y,&m,&k,&us,&rep)==9){
   if(n>2048||n<=0||n%y||y<1||rep<1||us>500)return 4;
   dim3 grid(n/y,d==2?y:1,d==3?y:1);
   int occ;
   CK(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&occ,observe,b,sh));
   std::vector<Out> h(n);
   for(int r=-1;r<rep;r++){
     observe<<<grid,b,sh>>>(p,m,k,us);CK(cudaGetLastError());
     CK(cudaMemcpy(h.data(),p,n*sizeof(Out),cudaMemcpyDeviceToHost));
     if(r<0)continue;
     U t=h[0].t; for(auto a:h)t=std::min(a.t,t);
     printf("{\"n\":%d,\"b\":%d,\"sh\":%d,\"axis\":%d,\"y\":%d,\"mark\":%d,\"kind\":%d,\"us\":%d,\"rep\":%d,\"occ\":%d,\"cta\":[",n,b,sh,d,y,m,k,us,r,occ);
     for(int j=0;j<n;j++)printf("%s[%llu,%llu,%llu]",j?",":"",h[j].sm,h[j].t-t,h[j].e-t);
     puts("]}");
   }
 }
 CK(cudaFree(p));
}