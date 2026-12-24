// SPDX-License-Identifier: MIT
// SWAR PTQ1_0 decode, four independent bytes per 32-bit word.
// Split each byte into low seven bits and high bit before multiplying
// to prevent carries between byte lanes.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "contracts.h"
struct Block {uint8_t qs[24],qh[2]; __half d;};
static_assert(sizeof(Block)==28);
__device__ __forceinline__ uint32_t load4(const uint8_t*p){
 return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);
}
// Two 16-bit lanes per word: products are <=765, no cross-lane carry.
__device__ __forceinline__ uint32_t next4(uint32_t &v){
 uint32_t lo=(v&0x00ff00ffu)*3u;
 uint32_t hi=((v>>8)&0x00ff00ffu)*3u;
 uint32_t digits=((lo>>8)&0x00030003u)|(hi&0x03000300u);
 v=(lo&0x00ff00ffu)|((hi&0x00ff00ffu)<<8);
 return digits;
}
__global__ void swar_ptq(const Block*w,const float*x,float*y,int m,int n,int k){
 int row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32,col=blockIdx.y;
 if(row>=m)return;
 int nb=k/128;float total=0;
 for(int b=lane;b<nb;b+=32){
 const Block &z=w[size_t(row)*nb+b];const float*p=x+size_t(col)*k+b*128;
 float sum=0;
 #pragma unroll
 for(int j=0;j<24;j+=4){
 uint32_t v=load4(z.qs+j);
 int base=j<16?j:80+j-16,stride=j<16?16:8;
 #pragma unroll
 for(int t=0;t<5;t++){
 uint32_t d=next4(v);
 #pragma unroll
 for(int i=0;i<4;i++)sum=fmaf(float(int((d>>(8*i))&3)-1),p[base+t*stride+i],sum);
 }}
 uint32_t v=uint32_t(z.qh[0])|(uint32_t(z.qh[1])<<8);
 #pragma unroll
 for(int t=0;t<4;t++){
 uint32_t d=next4(v);
 sum=fmaf(float(int(d&3)-1),p[120+t*2],sum);
 sum=fmaf(float(int((d>>8)&3)-1),p[121+t*2],sum);
 }
 total=fmaf(sum,__half2float(z.d),total);
 }
 for(int d=16;d;d/=2)total+=__shfl_down_sync(0xffffffff,total,d);
 if(!lane)y[size_t(col)*m+row]=total;
}
extern "C" cudaError_t launch_ptq_swar(const Block*w,const float*x,float*y,int m,int n,int k,cudaStream_t stream){
 if(!w||!x||!y||!ptq_contract::matrix(m,n,k,128,1))return cudaErrorInvalidValue;
 swar_ptq<<<dim3(ptq_contract::tiles(m,4),n),128,0,stream>>>(w,x,y,m,n,k);
 return cudaGetLastError();
}
