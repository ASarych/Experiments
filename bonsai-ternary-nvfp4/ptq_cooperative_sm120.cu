// SPDX-License-Identifier: MIT
// Cooperative STAGED PTQ->E2M1 register fragments, multi-warp N tile.
// No global expanded W. Packed PTQ is asynchronously staged two K128 blocks
// in shared, decoded once per CTA, and reused across 2/4/8 N-warps.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <stdint.h>
#include "nvfp4_launch_guard.cuh"
namespace {
struct PtqBlock {uint8_t qs[24],qh[2]; __half d;};
static_assert(sizeof(PtqBlock)==28);
__device__ __forceinline__ void coop_mma(float (&d)[4],const uint32_t (&a)[4],const uint32_t (&b)[2], uint32_t sb){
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

__device__ __forceinline__ void prefetch_ptq(uint32_t*dst,const PtqBlock*w,int base,int M,int nb,int kb,int tid){
 // 16 rows x seven aligned uint32 chunks; PTQ row-block stride is 28.
 for(int j=tid;j<112;j+=blockDim.x){
  int row=j/7,word=j%7;
  if(base+row<M){
   const uint32_t*src=reinterpret_cast<const uint32_t*>(w+ptq_contract::block_index(base+row,nb,kb))+word;
   uint32_t addr=static_cast<uint32_t>(__cvta_generic_to_shared(dst+j));
   asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(addr),"l"(src):"memory");
  }else dst[j]=0;
 }
 asm volatile("cp.async.commit_group;" ::: "memory");
}
__device__ __forceinline__ void wait_ptq(){asm volatile("cp.async.wait_group 0;" ::: "memory");}
__device__ __forceinline__ uint32_t decode_byte(unsigned v){
 uint32_t r=0;
 #pragma unroll
 for(int t=0;t<5;t++){v*=3;unsigned a=v>>8;v&=255u;r|=(a==0?10u:a==2?2u:0u)<<(4*t);}
 return r;
}
__device__ __forceinline__ uint32_t pack8(const uint32_t*row,int k){
 // k always multiple 8. Each decoded packed byte now contains 5 FP4 digits.
 uint32_t r=0;int j,t;
 if(k<80){j=k%16;t=k/16;}
 else if(k<120){j=16;t=(k-80)/8;}
 else{
  #pragma unroll
  for(int i=0;i<8;i++)r|=((row[24+(i&1)]>>(4*(i/2)))&15u)<<(4*i);
  return r;
 }
 #pragma unroll
 for(int i=0;i<8;i++)r|=((row[j+i]>>(4*t))&15u)<<(4*i);
 return r;
}
__device__ __forceinline__ uint32_t load_word(const uint8_t*p){return *reinterpret_cast<const uint32_t*>(p);}
template<int NW,int NS>
__global__ void cooperative_ptq(const PtqBlock*w,const uint8_t*x0,const uint8_t*s0,
 const uint8_t*x1,const uint8_t*s1,float global,float*y,int M,int N,int K){
 static_assert(NW==2||NW==4||NW==8);
 static_assert(NS==1||NS==2);
 __shared__ __align__(16) uint32_t compressed[2][16][7];
 // Pad the decoded byte-grid row stride; fragment arrays are lane-major
 // within each register, enabling 32 different banks per warp load.
 __shared__ uint32_t decoded[16][27];
 __shared__ uint32_t frag[2][4][32];
 int tid=threadIdx.x,lane=tid&31,warp=tid/32,g=lane/4,t=lane%4;
 int base=blockIdx.x*16,colbase=blockIdx.y*(NW*8)+warp*8,col=colbase+g;
 int nb=K/128;float sum[4]={};
 prefetch_ptq(&compressed[0][0][0],w,base,M,nb,0,tid);
 wait_ptq();__syncthreads();
 for(int kb=0;kb<nb;kb++){
  int cur=kb&1;
  if(kb+1<nb)prefetch_ptq(&compressed[1-cur][0][0],w,base,M,nb,kb+1,tid);
  // Each original encoded byte is independently decoded once.
  for(int j=tid;j<16*26;j+=NW*32){
   int r=j/26,b=j%26;
   uint32_t v=compressed[cur][r][b/4];
   decoded[r][b]=decode_byte((v>>(8*(b&3)))&255u);
  }
  __syncthreads();
  for(int j=tid;j<2*4*32;j+=NW*32){
   int ln=j&31,reg=(j/32)&3,h=j/128;
   int r=ln/4+(reg&1)*8;int k=h*64+(ln&3)*8+(reg/2)*32;
   frag[h][reg][ln]=base+r<M?pack8(decoded[r],k):0u;
  }
  __syncthreads();
  // All N-warps reuse the same already packed A fragments. Each warp still
  // participates in every CTA barrier, even if its N tile is all padding.
  if(colbase<N){
   float d[4]={};
   for(int h=0;h<2;h++){
    uint32_t a[4]={frag[h][0][lane],frag[h][1][lane],frag[h][2][lane],frag[h][3][lane]};
    int k=h*64+t*8;
    #pragma unroll
    for(int pass=0;pass<NS;pass++){
     const uint8_t*x=pass?x1:x0;const uint8_t*s=pass?s1:s0;
     const uint8_t*q=col<N?x+size_t(col)*(K/2)+kb*64:nullptr;
     uint32_t b[2]={q?load_word(q+k/2):0u,q?load_word(q+(k+32)/2):0u};
     uint32_t sb=col<N?load_word(s+size_t(col)*(K/16)+kb*8+h*4):0x38383838u;
     coop_mma(d,a,b,sb);
    }
   }
   float d0=__half2float(__ushort_as_half(uint16_t(compressed[cur][g][6]>>16)));
   float d1=__half2float(__ushort_as_half(uint16_t(compressed[cur][g+8][6]>>16)));
   // Identical FP32 partial accumulation and original FP16 block scales.
   sum[0]+=d[0]*d0;sum[1]+=d[1]*d0;sum[2]+=d[2]*d1;sum[3]+=d[3]*d1;
  }
  // Since every warp has finished consuming current shared fragments,
  // quiesce before swapping staging buffers / decoding the next block.
  if(kb+1<nb)wait_ptq();
  __syncthreads();
 }
 for(int i=0;i<4;i++){int r=base+g+(i/2)*8,c=colbase+t*2+i%2;if(r<M&&c<N)y[size_t(c)*M+r]=sum[i]*global;}
}
template<int NW,int NS>
cudaError_t launch(const PtqBlock*w,const uint8_t*x0,const uint8_t*s0,const uint8_t*x1,const uint8_t*s1,float global,float*y,int m,int n,int k,cudaStream_t stream){
 cooperative_ptq<NW,NS><<<dim3(ptq_contract::tiles(m,16),ptq_contract::tiles(n,NW*8)),NW*32,0,stream>>>(w,x0,s0,x1,s1,global,y,m,n,k);
 return cudaGetLastError();
}
bool aligned4(const void*p){return p&&(reinterpret_cast<uintptr_t>(p)&3u)==0;}
}
// nwarps=0 selects 2/4/8 based on N; explicit values for stand experiments.
extern "C" cudaError_t launch_ptq_cooperative(const PtqBlock*w,const uint8_t*x0,const uint8_t*s0,const uint8_t*x1,const uint8_t*s1,float global,float*y,int m,int n,int k,int slices,int nwarps,cudaStream_t stream){
 if(nwarps==0)nwarps=n<=16?2:n<=32?4:8;
 if((nwarps!=2&&nwarps!=4&&nwarps!=8)||(slices!=1&&slices!=2)||!aligned4(w)||!aligned4(x0)||!aligned4(s0)||!y||
    (slices==2&&(!aligned4(x1)||!aligned4(s1)))||!ptq_contract::matrix(m,n,k,128,nwarps*8)||!ptq_contract::finite_positive(global))return cudaErrorInvalidValue;
 cudaError_t e=check_nvfp4_device();if(e!=cudaSuccess)return e;
 #define RUN(NW,NS) launch<NW,NS>(w,x0,s0,x1,s1,global,y,m,n,k,stream)
 if(nwarps==2)return slices==1?RUN(2,1):RUN(2,2);
 if(nwarps==4)return slices==1?RUN(4,1):RUN(4,2);
 return slices==1?RUN(8,1):RUN(8,2);
 #undef RUN
}
