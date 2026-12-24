// SPDX-License-Identifier: MIT
// Residual activation slices; decode ternary W once, issue two real FP4 MMAs.
// Both activation slices share one finite global multiplier but have independent
// per-16 UE4M3 scales. Original PTQ FP16 W multiplier is applied exactly as before.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "nvfp4_launch_guard.cuh"
namespace {

struct PtqBlock { uint8_t qs[24], qh[2]; __half d; };
static_assert(sizeof(PtqBlock)==28);
__device__ __forceinline__ unsigned trit(const PtqBlock &b, int k) {
    unsigned v; int t;
    if(k<80){v=b.qs[k%16];t=k/16;}
    else if(k<120){k-=80;v=b.qs[16+k%8];t=k/8;}
    else {k-=120;v=b.qh[k%2];t=k/2;}
    for(int i=0;i<=t;++i){v=(v&255u)*3u;}
    return v>>8;
}
__device__ __forceinline__ uint32_t pack_w(const PtqBlock &b,int k){
    uint32_t r=0;
    #pragma unroll
    for(int i=0;i<8;++i){
        unsigned t=trit(b,k+i);
        r|=(t==0?10u:t==2?2u:0u)<<(4*i);
    }
    return r;
}
__device__ __forceinline__ uint32_t pack_a(const uint8_t *p,int k){
    uint32_t r=0;
    #pragma unroll
    for(int i=0;i<4;++i) r|=uint32_t(p[k/2+i])<<(8*i);
    return r;
}
__device__ __forceinline__ void res_mma(float (&d)[4],const uint32_t (&a)[4],const uint32_t (&b)[2], uint32_t sb){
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

}
__global__ void ptq_residual_mma(const PtqBlock*w,const uint8_t*x0,const uint8_t*s0,
 const uint8_t*x1,const uint8_t*s1,float global,float*y,int M,int N,int K){
 int lane=threadIdx.x,g=lane/4,t=lane%4,row=blockIdx.x*16+g,col=blockIdx.y*8+g,nb=K/128;
 float sum[4]={};
 for(int kb=0;kb<nb;kb++){
  PtqBlock zero{};
  const PtqBlock& w0=row<M?w[ptq_contract::block_index(row,nb,kb)]:zero;
  const PtqBlock& w1=row+8<M?w[ptq_contract::block_index(row+8,nb,kb)]:zero;
  float d[4]={};
  for(int h=0;h<2;h++){
   int k=h*64+t*8;
   uint32_t a[4]={row<M?pack_w(w0,k):0u,row+8<M?pack_w(w1,k):0u,
                  row<M?pack_w(w0,k+32):0u,row+8<M?pack_w(w1,k+32):0u};
   // Same A fragment for x0 and x1, no additional weight decode.
   #pragma unroll
   for(int pass=0;pass<2;pass++){
    const uint8_t* xp=pass?x1:x0; const uint8_t*sp=pass?s1:s0;
    const uint8_t* q=col<N?xp+size_t(col)*(K/2)+kb*64:nullptr;
    uint32_t b[2]={q?pack_a(q,k):0u,q?pack_a(q,k+32):0u};
    uint32_t sb=0x38383838u;
    if(col<N){const uint8_t* v=sp+size_t(col)*(K/16)+kb*8+h*4;
     sb=uint32_t(v[0])|(uint32_t(v[1])<<8)|(uint32_t(v[2])<<16)|(uint32_t(v[3])<<24);}
    res_mma(d,a,b,sb);
   }
  }
  float d0=__half2float(w0.d),d1=__half2float(w1.d);
  sum[0]+=d[0]*d0;sum[1]+=d[1]*d0;sum[2]+=d[2]*d1;sum[3]+=d[3]*d1;
 }
 for(int i=0;i<4;i++){int r=row+(i/2)*8,c=blockIdx.y*8+t*2+i%2;if(r<M&&c<N)y[size_t(c)*M+r]=sum[i]*global;}
}
extern "C" cudaError_t launch_ptq_residual(const PtqBlock*w,const uint8_t*x0,const uint8_t*s0,
 const uint8_t*x1,const uint8_t*s1,float global,float*y,int m,int n,int k,cudaStream_t stream){
 if(!w||!x0||!s0||!x1||!s1||!y||!ptq_contract::matrix(m,n,k,128,8)||!ptq_contract::finite_positive(global))return cudaErrorInvalidValue;
 cudaError_t e=check_nvfp4_device();if(e!=cudaSuccess)return e;
 ptq_residual_mma<<<dim3(ptq_contract::tiles(m,16),ptq_contract::tiles(n,8)),32,0,stream>>>(w,x0,s0,x1,s1,global,y,m,n,k);
 return cudaGetLastError();
}
