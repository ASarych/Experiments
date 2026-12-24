// Experimental SM120 PTQ1_0 fused FP4 MMA prototype.
// Input activations: E2M1 packed, column-major [N][K/2], per-16 E4M3 scales (optional).
// Output: row-major [N][M]. K multiple of 128. No expanded weight buffer.
// PTQ blocks use 24 qs bytes, 2 qh bytes and a binary16 scale.
// SPDX-License-Identifier: MIT
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "nvfp4_launch_guard.cuh"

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
__device__ __forceinline__ void mma_fp4(float (&d)[4],const uint32_t (&a)[4],const uint32_t (&b)[2], uint32_t sb){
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
struct Fragment {uint32_t a[4],b[2],sb;};
__device__ __forceinline__ Fragment prepare(const PtqBlock &w0,const PtqBlock &w1,const uint8_t*p,const uint8_t*sp,int h,int t,bool valid0,bool valid1){
 int k=h*64+t*8;
 Fragment f;
 f.a[0]=valid0?pack_w(w0,k):0; f.a[1]=valid1?pack_w(w1,k):0;
 f.a[2]=valid0?pack_w(w0,k+32):0; f.a[3]=valid1?pack_w(w1,k+32):0;
 f.b[0]=p?pack_a(p,k):0; f.b[1]=p?pack_a(p,k+32):0;
 f.sb=sp?(uint32_t(sp[h*4])|(uint32_t(sp[h*4+1])<<8)|(uint32_t(sp[h*4+2])<<16)|(uint32_t(sp[h*4+3])<<24)):0x38383838u;
 return f;
}
__global__ void ptq_pipeline(const PtqBlock*w,const uint8_t*x,const uint8_t*scales,float global,float*y,int M,int N,int K){
 int lane=threadIdx.x,g=lane/4,t=lane%4,row=blockIdx.x*16+g,col=blockIdx.y*8+g,nb=K/128;
 PtqBlock zero{};
 float sum[4]={};
 PtqBlock w0=row<M?w[size_t(row)*nb]:zero,w1=row+8<M?w[size_t(row+8)*nb]:zero;
 const uint8_t*p=col<N?x+size_t(col)*(K/2):nullptr;
 const uint8_t*sp=col<N?scales+size_t(col)*(K/16):nullptr;
 Fragment first=prepare(w0,w1,p,sp,0,t,row<M,row+8<M);
 for(int kb=0;kb<nb;kb++){
  Fragment second=prepare(w0,w1,p,sp,1,t,row<M,row+8<M);
  float d[4]={};
  mma_fp4(d,first.a,first.b,first.sb);
  PtqBlock next0=zero,next1=zero;
  Fragment next{};
  if(kb+1<nb){
   if(row<M)next0=w[size_t(row)*nb+kb+1];
   if(row+8<M)next1=w[size_t(row+8)*nb+kb+1];
   next=prepare(next0,next1,p?p+64:nullptr,sp?sp+8:nullptr,0,t,row<M,row+8<M);
  }
  mma_fp4(d,second.a,second.b,second.sb);
  float a=__half2float(w0.d),b=__half2float(w1.d);
  sum[0]=fmaf(d[0],a,sum[0]);sum[1]=fmaf(d[1],a,sum[1]);
  sum[2]=fmaf(d[2],b,sum[2]);sum[3]=fmaf(d[3],b,sum[3]);
  first=next;w0=next0;w1=next1;
  if(p)p+=64;if(sp)sp+=8;
 }
 for(int i=0;i<4;i++){int r=row+(i/2)*8,c=blockIdx.y*8+t*2+i%2;if(r<M&&c<N)y[size_t(c)*M+r]=sum[i]*global;}
}
extern "C" cudaError_t launch_ptq_pipeline(const PtqBlock*w,const uint8_t*x,const uint8_t*scales,float global,float*y,int m,int n,int k,cudaStream_t stream){
 if(!w||!x||!scales||!y||!ptq_contract::matrix(m,n,k,128,8)||!ptq_contract::finite_positive(global))return cudaErrorInvalidValue;
 cudaError_t e=check_nvfp4_device();if(e!=cudaSuccess)return e;
 ptq_pipeline<<<dim3(ptq_contract::tiles(m,16),ptq_contract::tiles(n,8)),32,0,stream>>>(w,x,scales,global,y,m,n,k);
 return cudaGetLastError();
}
