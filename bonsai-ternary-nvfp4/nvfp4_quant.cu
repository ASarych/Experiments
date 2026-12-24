// SPDX-License-Identifier: MIT
// NVFP4 activation preparation: E2M1 values, unsigned E4M3 block scales.
// One warp processes two independent 16-element blocks.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "contracts.h"
__device__ __forceinline__ unsigned e2m1(float x){
 const float a=fabsf(x);
 unsigned q;
 if(a<=0.25f)q=0;
 else if(a<0.75f)q=1;
 else if(a<=1.25f)q=2;
 else if(a<1.75f)q=3;
 else if(a<=2.5f)q=4;
 else if(a<3.5f)q=5;
 else if(a<=5.0f)q=6;
 else q=7;
 return q|(signbit(x)&&q?8u:0u);
}
__global__ void quantize_nvfp4(const float*x,uint8_t*q,uint8_t*s,int k,int n,float global_scale){
 int lane=threadIdx.x%32;
 size_t group=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)/16;
 size_t groups=size_t(k)/16;
 if(group>=groups*size_t(n))return;
 int i=lane%16;
 unsigned mask=lane<16?0xffffu:0xffff0000u;
 float v=x[group*16+i]/global_scale;
 // A nonfinite activation (or FP32 normalization overflow) cannot be
 // represented in E2M1. Mark the entire group with UE4M3 NaN, not a
 // silent finite +/-6. Callers can detect 0x7f in the scale buffer.
 if(__any_sync(mask,!isfinite(v))){
  if(!(i&1))q[group*8+i/2]=0;
  if(i==0)s[group]=0x7f;
  return;
 }
 float a=fabsf(v);
 for(int d=8;d;d/=2)a=fmaxf(a,__shfl_xor_sync(mask,a,d,16));
 float target=fminf(a/6.f,448.f);
 __nv_fp8_e4m3 scale(target);
 if(a>0.f && float(scale)==0.f)scale=__nv_fp8_e4m3(0.001953125f);
 float actual=float(scale);
 unsigned digit=e2m1(actual>0.f?v/actual:0.f);
 unsigned other=__shfl_xor_sync(mask,digit,1,16);
 if(!(i&1))q[size_t(group)*8+i/2]=uint8_t(digit|(other<<4));
 if(i==0)s[group]=scale.__x;
}
extern "C" cudaError_t launch_nvfp4_quant(const float*x,uint8_t*q,uint8_t*s,int k,int n,float global_scale,cudaStream_t stream){
 if(!x||!q||!s||!ptq_contract::quant(k,n)||!ptq_contract::finite_positive(global_scale))return cudaErrorInvalidValue;
 size_t count=size_t(k)*n;
 quantize_nvfp4<<<unsigned(count/256+(count%256!=0)),256,0,stream>>>(x,q,s,k,n,global_scale);
 return cudaGetLastError();
}
