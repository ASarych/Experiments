// SPDX-License-Identifier: MIT
// MMQ-like FP4 PTQ1_0: 128 output rows, J tokens (8/32/64), K tiles
// of 256. Decode base-3 words with SWAR directly into final packed FP4
// shared layout. No expanded global W; FP16 block scale/FP32 accumulation.
// Optional balanced split-K=2, explicit FP32 partial buffer + reduction.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "nvfp4_launch_guard.cuh"
namespace {
struct PtqBlock {uint8_t qs[24],qh[2]; __half d;};
static_assert(sizeof(PtqBlock)==28);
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
struct Digits4{uint32_t lo,hi;};
__device__ __forceinline__ Digits4 seed(uint32_t v){return {v&0x00ff00ffu,(v>>8)&0x00ff00ffu};}
__device__ __forceinline__ uint32_t next4(Digits4&v){
 uint32_t lo=v.lo*3u,hi=v.hi*3u;
 v.lo=lo&0x00ff00ffu;v.hi=hi&0x00ff00ffu;
 return ((lo>>8)&0x00030003u)|(hi&0x03000300u);
}
__device__ __forceinline__ uint32_t e2m1_pack4(uint32_t q){
 // q bytes 0,1,2 => E2M1 nibbles 10,0,2, without per-digit branching.
 const uint32_t nonzero=(~q)&0x01010101u;
 const uint32_t neg=nonzero&~(q>>1);
 uint32_t c=(nonzero<<1)|(neg<<3);
 c=(c|(c>>4))&0x00ff00ffu;
 return (c|(c>>8))&0xffffu;
}
__device__ __forceinline__ uint32_t load_word(const uint8_t*p){return *reinterpret_cast<const uint32_t*>(p);}
template<int J,int NS>
__global__ void fp4_mmq(const PtqBlock*w,const uint8_t*x0,const uint8_t*s0,const uint8_t*x1,const uint8_t*s1,float global,float*y,float*partials,int M,int N,int K,int splits){
 constexpr int JT=J/8,BS=((J+31)/32)*32+8;
 // Word-major swizzle stride mod 32=8 makes lane group/t accesses
 // conflict-free on the A fragment gathers. Only 4-bit W in shared.
 __shared__ uint32_t W[KPART][16][WS];
 __shared__ float WD[KPART][I];
 __shared__ uint32_t X[NS][KPART][16][BS];
 __shared__ uint32_t S[NS][KPART][2][J];
 int tid=threadIdx.x,lane=tid%32,warp=tid/32,g=lane/4,t=lane%4;
 const int rm=blockIdx.x*I,cn=blockIdx.y*J;
 const int nb=K/128,part=int(blockIdx.z);
 const int begin=int((int64_t(nb)*part)/splits);
 const int end=int((int64_t(nb)*(part+1))/splits);
 float sum[JT][4]={};
 for(int base=begin;base<end;base+=KPART){
  // Direct SWAR decode: four threads per row, each handles two adjacent
  // four-byte qs words (8 input bytes), or the two qh bytes + half scale.
  // Each task writes its own final FP4 words, no decoded intermediate tile.
  for(int job=tid;job<KPART*I*4;job+=blockDim.x){
   int part_k=job/(I*4),r=(job/4)%I,grp=job%4,kb=base+part_k;
   bool valid=rm+r<M&&kb<end;
   const uint32_t* p=valid?reinterpret_cast<const uint32_t*>(w+ptq_contract::block_index(rm+r,nb,kb)):nullptr;
   if(grp<3){
    Digits4 a=seed(p?p[2*grp]:0u),b=seed(p?p[2*grp+1]:0u);
    #pragma unroll
    for(int j=0;j<5;j++){
     uint32_t d=e2m1_pack4(next4(a))|(e2m1_pack4(next4(b))<<16);
     int word=grp<2?2*j+grp:10+j;
     W[part_k][word][r]=valid?d:0u;
    }
   }else{
    uint32_t q=p?p[6]:0u;Digits4 v=seed(q&0xffffu);
    uint32_t d=0;
    #pragma unroll
    for(int j=0;j<4;j++)d|=(e2m1_pack4(next4(v))&255u)<<(8*j);
    W[part_k][15][r]=valid?d:0u;
    WD[part_k][r]=valid?__half2float(__ushort_as_half(uint16_t(q>>16))):0.f;
   }
  }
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
    uint32_t a[4]={W[pk][word][r0],W[pk][word][r1],W[pk][word+4][r0],W[pk][word+4][r1]};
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
   float d0=WD[pk][r0],d1=WD[pk][r1];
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
cudaError_t launch(const PtqBlock*w,const uint8_t*x0,const uint8_t*s0,const uint8_t*x1,const uint8_t*s1,float global,float*y,float*p,int m,int n,int k,int splits,cudaStream_t stream){
 dim3 grid(ptq_contract::tiles(m,I),ptq_contract::tiles(n,J),splits);
 fp4_mmq<J,NS><<<grid,256,0,stream>>>(w,x0,s0,x1,s1,global,y,p,m,n,k,splits);
 cudaError_t e=cudaGetLastError();if(e!=cudaSuccess||splits==1)return e;
 size_t count=size_t(m)*n,blocks=count/256+(count%256!=0);if(blocks>65535)blocks=65535;
 reduce_split<<<unsigned(blocks),256,0,stream>>>(p,y,count,splits,global);
 return cudaGetLastError();
}
bool aligned4(const void*p){return p&&(reinterpret_cast<uintptr_t>(p)&3u)==0;}
}
extern "C" cudaError_t launch_ptq_fp4_mmq(const PtqBlock*w,const uint8_t*x0,const uint8_t*s0,const uint8_t*x1,const uint8_t*s1,float global,float*y,float*partials,int m,int n,int k,int slices,int splits,cudaStream_t stream){
 int j=n<=8?8:n<=32?32:64;
 if((slices!=1&&slices!=2)||(splits!=1&&splits!=2)||splits>k/128||!aligned4(w)||!aligned4(x0)||!aligned4(s0)||!y||
    (slices==2&&(!aligned4(x1)||!aligned4(s1)))||(splits>1&&!partials)||!ptq_contract::matrix(m,n,k,128,j)||!ptq_contract::finite_positive(global))return cudaErrorInvalidValue;
 cudaError_t e=check_nvfp4_device();if(e!=cudaSuccess)return e;
 #define RUN(J,NS) launch<J,NS>(w,x0,s0,x1,s1,global,y,partials,m,n,k,splits,stream)
 if(j==8)return slices==1?RUN(8,1):RUN(8,2);
 if(j==32)return slices==1?RUN(32,1):RUN(32,2);
 return slices==1?RUN(64,1):RUN(64,2);
 #undef RUN
}
