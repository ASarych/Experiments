// SPDX-License-Identifier: MIT
// Quantize original and its reconstruction residual in one per-16-group kernel.
#include <cuda_runtime.h>
#include <cuda_fp8.h>
#include <stdint.h>
#include "contracts.h"
namespace {
__device__ __forceinline__ unsigned digit(float x){
 float a=fabsf(x); unsigned q;
 if(a<=.25f)q=0;else if(a<.75f)q=1;else if(a<=1.25f)q=2;
 else if(a<1.75f)q=3;else if(a<=2.5f)q=4;else if(a<3.5f)q=5;
 else if(a<=5.f)q=6;else q=7;
 return q|(signbit(x)&&q?8u:0u);
}
__device__ __forceinline__ float value(unsigned q){
 unsigned m=q&7;float v=m<4?0.5f*m:m==4?2.f:m==5?3.f:m==6?4.f:6.f;
 return q&8?-v:v;
}
__device__ __forceinline__ float quant16(float v,unsigned mask,int i,size_t group,uint8_t*q,uint8_t*s){
 float a=fabsf(v);for(int d=8;d;d/=2)a=fmaxf(a,__shfl_xor_sync(mask,a,d,16));
 __nv_fp8_e4m3 scale(fminf(a/6.f,448.f));
 if(a>0.f&&float(scale)==0.f)scale=__nv_fp8_e4m3(.001953125f);
 float sc=float(scale);unsigned d=digit(sc>0.f?v/sc:0.f);
 unsigned other=__shfl_xor_sync(mask,d,1,16);
 if(!(i&1))q[group*8+i/2]=uint8_t(d|(other<<4));
 if(i==0)s[group]=scale.__x;
 return sc*value(d);
}
}
__global__ void quantize_residual(const float*x,uint8_t*q0,uint8_t*s0,uint8_t*q1,uint8_t*s1,int k,int n,float global){
 int lane=threadIdx.x%32,i=lane%16;size_t group=(size_t(blockIdx.x)*blockDim.x+threadIdx.x)/16;
 if(group>=size_t(k/16)*n)return;
 unsigned mask=lane<16?0xffffu:0xffff0000u;float v=x[group*16+i]/global;
 if(__any_sync(mask,!isfinite(v))){
  if(!(i&1)){q0[group*8+i/2]=0;q1[group*8+i/2]=0;}if(i==0){s0[group]=0x7f;s1[group]=0x7f;}return;
 }
 float x0=quant16(v,mask,i,group,q0,s0);quant16(v-x0,mask,i,group,q1,s1);
}
extern "C" cudaError_t launch_nvfp4_residual_quant(const float*x,uint8_t*q0,uint8_t*s0,uint8_t*q1,uint8_t*s1,int k,int n,float global,cudaStream_t stream){
 if(!x||!q0||!s0||!q1||!s1||!ptq_contract::quant(k,n)||!ptq_contract::finite_positive(global))return cudaErrorInvalidValue;
 size_t count=size_t(k)*n;
 quantize_residual<<<unsigned(count/256+(count%256!=0)),256,0,stream>>>(x,q0,s0,q1,s1,k,n,global);
 return cudaGetLastError();
}
