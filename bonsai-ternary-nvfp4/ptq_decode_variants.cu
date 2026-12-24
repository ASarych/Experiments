// SPDX-License-Identifier: MIT
// Independent PTQ1_0 decode kernels: arithmetic, lookup, and signed masks.
// Inputs: FP32 activations [N,K], original PTQ1_0 weights [M,K/128].
// Outputs: FP32 [N,M]. No global decompression buffer.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "contracts.h"
struct Block { uint8_t qs[24], qh[2]; __half d; };
static_assert(sizeof(Block)==28);
// Each CUDA module/context receives initialized constant storage. No first-use
// copy, mutable initialization flag, device/stream ordering or reset race.
static __constant__ uint32_t trit_lut[256] = {
#include "trit_lut.inc"
};
// Keep the former ABI for callers that initialized explicitly.
extern "C" cudaError_t ptq_init_lut(){ return cudaSuccess; }
template<int Mode> __device__ __forceinline__ float dot(const Block &b,const float *x){
 float s=0;
 #pragma unroll
 for(int j=0;j<26;j++){
  unsigned v=j<24?b.qs[j]:b.qh[j-24];
  unsigned code=0;
  if constexpr(Mode!=0) code=trit_lut[v];
  int base=j<16?j:j<24?80+j-16:120+j-24;
  int stride=j<16?16:j<24?8:2;
  int count=j<24?5:4;
  if constexpr(Mode==2){
   unsigned pos=0,neg=0;
   for(int t=0;t<count;t++){unsigned q=(code>>(2*t))&3;pos|=unsigned(q==2)<<t;neg|=unsigned(q==0)<<t;}
   while(pos){int t=__ffs(pos)-1;s+=x[base+t*stride];pos&=pos-1;}
   while(neg){int t=__ffs(neg)-1;s-=x[base+t*stride];neg&=neg-1;}
  }else{
   for(int t=0;t<count;t++){unsigned q;if constexpr(Mode==0){v*=3;q=v>>8;v&=255;}else q=(code>>(2*t))&3;
    s=fmaf(float(int(q)-1),x[base+t*stride],s);}
  }
 }
 return s*__half2float(b.d);
}
template<int Mode> __global__ void matvec(const Block *w,const float *x,float *y,int m,int n,int k){
 int row=blockIdx.x*4+threadIdx.x/32,col=blockIdx.y,lane=threadIdx.x%32;
 if(row>=m)return;
 int nb=k/128;float s=0;
 for(int b=lane;b<nb;b+=32)s+=dot<Mode>(w[size_t(row)*nb+b],x+size_t(col)*k+b*128);
 for(int d=16;d;d/=2)s+=__shfl_down_sync(0xffffffff,s,d);
 if(!lane)y[size_t(col)*m+row]=s;
}
extern "C" cudaError_t launch_ptq_variants(const Block*w,const float*x,float*y,int m,int n,int k,int mode,cudaStream_t stream){
 if(!w||!x||!y||!ptq_contract::matrix(m,n,k,128,1))return cudaErrorInvalidValue;
 dim3 grid(ptq_contract::tiles(m,4),n);
 switch(mode){case 0:matvec<0><<<grid,128,0,stream>>>(w,x,y,m,n,k);break;
 case 1:matvec<1><<<grid,128,0,stream>>>(w,x,y,m,n,k);break;
 case 2:matvec<2><<<grid,128,0,stream>>>(w,x,y,m,n,k);break;
 default:return cudaErrorInvalidValue;}
 return cudaGetLastError();
}
