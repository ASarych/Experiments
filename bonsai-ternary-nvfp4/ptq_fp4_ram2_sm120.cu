// SPDX-License-Identifier: MIT
// Host-RAM 2-bit ternary MMA-fragment layout, original FP16 scales.
// No disk checkpoint or global FP4 expansion; each lane loads its own compact fragment.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "nvfp4_launch_guard.cuh"
namespace {
__device__ __forceinline__ void mmq_mma(float (&d)[4],const uint32_t (&a)[4],const uint32_t (&b)[2], uint32_t sb){
#if defined(__CUDA_ARCH__)
    // UE4M3 unit scale (0x38), four scale bytes per operand.
    uint32_t s=0x38383838u;
    asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(s), "r"(sb), "h"(uint16_t(0)));
#endif
}

constexpr int I=128,KPART=2,WS=I+8;
__device__ __forceinline__ uint32_t expand2(uint32_t x){
 // 00=0, 01=+1, 11=-1; 10 reserved. Spread eight 2-bit codes to FP4 nibbles.
 x&=0xffffu; x=(x|(x<<8))&0x00ff00ffu; x=(x|(x<<4))&0x0f0f0f0fu; x=(x|(x<<2))&0x33333333u;
 return ((x&0x11111111u)<<1)|((x&0x22222222u)<<2);
}
__device__ __forceinline__ uint32_t load_word(const uint8_t*p){return *reinterpret_cast<const uint32_t*>(p);}
template<int J,int NS>
__global__ void fp4_ram2(const uint32_t*w,const uint16_t*wd,const uint8_t*x0,const uint8_t*s0,const uint8_t*x1,const uint8_t*s1,float global,float*y,float*partials,int M,int N,int K,int splits){
 constexpr int JT=J/8,BS=((J+31)/32)*32+8;
 // Word-major swizzle stride mod 32=8 makes lane group/t accesses
 // conflict-free on the A fragment gathers. Only 4-bit W in shared.

 __shared__ uint32_t X[NS][KPART][16][BS];
 __shared__ uint32_t S[NS][KPART][2][J];
 int tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4;
 const int rm=blockIdx.x*I,cn=blockIdx.y*J;
 const int nb=K/128,part=int(blockIdx.z),mt=(M-1)/16+1,wt=rm/16+warp;
 const bool wvalid=wt<mt;
 const int begin=int((int64_t(nb)*part)/splits);
 const int end=int((int64_t(nb)*(part+1))/splits);
 float sum[JT][4]={};
 for(int base=begin;base<end;base+=KPART){
  // Weight fragments are addressed directly from coalesced compact GPU RAM; only B is staged.
  // Load packed B values and scales once per CTA, shared across all 8 row warps.
  // Each task reads consecutive global words, stores into the lane swizzle.
  for(int job=tid;job<NS*KPART*J*18;job+=blockDim.x){
   int pass=job/(KPART*J*18),j=job%(KPART*J*18);
   int pk=j/(J*18),col=(j/18)%J,word=j%18,kb=base+pk;
   const uint8_t*x=pass?x1:x0;const uint8_t*s=pass?s1:s0;
   bool valid=cn+col<N&&kb<end;
   if(word<16)X[pass][pk][word][col]=valid?load_word(x+size_t(cn+col)*(K/2)+kb*64+word*4):0u;
   else S[pass][pk][word-16][col]=valid?load_word(s+size_t(cn+col)*(K/16)+kb*8+(word-16)*4):0x38383838u;
  }
  __syncthreads();
  #pragma unroll
  for(int pk=0;pk<KPART;pk++){
   if(base+pk>=end)break;
   int r0=warp*16+g,r1=r0+8;
   float d[JT][4]={};
   #pragma unroll
   for(int h=0;h<2;h++){
    int word=h*8+t;
    // A stays in registers while all N subtiles and activation slices use it.
    size_t wpos=(size_t(base+pk)*mt+wt)*128+h*64+lane;
    uint32_t a01=wvalid?w[wpos]:0, a23=wvalid?w[wpos+32]:0;
    uint32_t a[4]={expand2(a01),expand2(a01>>16),expand2(a23),expand2(a23>>16)};
    #pragma unroll
    for(int jt=0;jt<JT;jt++){
     int c=jt*8+g;
     #pragma unroll
     for(int pass=0;pass<NS;pass++){
      uint32_t b[2]={X[pass][pk][word][c],X[pass][pk][word+4][c]};
      mmq_mma(d[jt],a,b,S[pass][pk][h][c]);
     }
    }
   }
   size_t dpos=(size_t(base+pk)*mt+wt)*16+g;
   float d0=wvalid?__half2float(__ushort_as_half(wd[dpos])):0.f,d1=wvalid?__half2float(__ushort_as_half(wd[dpos+8])):0.f;
   #pragma unroll
   for(int jt=0;jt<JT;jt++){
    sum[jt][0]+=d[jt][0]*d0;sum[jt][1]+=d[jt][1]*d0;
    sum[jt][2]+=d[jt][2]*d1;sum[jt][3]+=d[jt][3]*d1;
   }
  }
  __syncthreads();
 }
 #pragma unroll
 for(int jt=0;jt<JT;jt++)for(int i=0;i<4;i++){
  int r=rm+warp*16+g+(i/2)*8,c=cn+jt*8+t*2+i%2;
  if(r<M&&c<N){
   size_t pos=size_t(c)*M+r;
   if(splits>1)partials[size_t(part)*M*N+pos]=sum[jt][i];
   else y[pos]=sum[jt][i]*global;
  }
 }
}
__global__ void reduce_split(const float*p,float*y,size_t count,int splits,float global){
 for(size_t i=size_t(blockIdx.x)*blockDim.x+threadIdx.x;i<count;i+=size_t(blockDim.x)*gridDim.x){
  float v=0;for(int s=0;s<splits;s++)v+=p[size_t(s)*count+i];y[i]=v*global;
 }
}
template<int J,int NS>
cudaError_t launch(const uint32_t*w,const uint16_t*wd,const uint8_t*x0,const uint8_t*s0,const uint8_t*x1,const uint8_t*s1,float global,float*y,float*p,int m,int n,int k,int splits,cudaStream_t stream){
 dim3 grid(ptq_contract::tiles(m,I),ptq_contract::tiles(n,J),splits);
 fp4_ram2<J,NS><<<grid,256,0,stream >>>(w,wd,x0,s0,x1,s1,global,y,p,m,n,k,splits);
 cudaError_t e=cudaGetLastError();if(e!=cudaSuccess||splits==1)return e;
 size_t count=size_t(m)*n,blocks=count/256+(count%256!=0);if(blocks>65535)blocks=65535;
 reduce_split<<<unsigned(blocks),256,0,stream>>>(p,y,count,splits,global);
 return cudaGetLastError();
}
bool aligned4(const void*p){return p&&(reinterpret_cast<uintptr_t>(p)&3u)==0;}
}
extern "C" cudaError_t launch_ptq_fp4_ram2(const uint32_t*w,const uint16_t*wd,const uint8_t*x0,const uint8_t*s0,const uint8_t*x1,const uint8_t*s1,float global,float*y,float*partials,int m,int n,int k,int slices,int splits,cudaStream_t stream){
 int j=n<=8?8:n<=32?32:64;
 if((slices!=1&&slices!=2)||(splits!=1&&splits!=2)||splits>k/128||!aligned4(w)||!wd||(reinterpret_cast<uintptr_t>(wd)&1u)||!aligned4(x0)||!aligned4(s0)||!y||
    (slices==2&&(!aligned4(x1)||!aligned4(s1)))||(splits>1&&!partials)||!ptq_contract::matrix(m,n,k,128,j)||!ptq_contract::finite_positive(global))return cudaErrorInvalidValue;
 cudaError_t e=check_nvfp4_device();if(e!=cudaSuccess)return e;
 #define RUN(J,NS) launch<J,NS>(w,wd,x0,s0,x1,s1,global,y,partials,m,n,k,splits,stream)
 if(j==8)return slices==1?RUN(8,1):RUN(8,2);
 if(j==32)return slices==1?RUN(32,1):RUN(32,2);
 return slices==1?RUN(64,1):RUN(64,2);
 #undef RUN
}
