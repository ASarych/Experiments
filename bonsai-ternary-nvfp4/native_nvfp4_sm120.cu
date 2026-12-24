// Native packed NVFP4 baseline; no ternary unpacking.
// Both operands row-packed along K, scales per 16, output [N,M].
#include <cuda_runtime.h>
#include <stdint.h>
__device__ __forceinline__ uint32_t pack_a(const uint8_t *p,int k){
    uint32_t r=0;
    #pragma unroll
    for(int i=0;i<4;++i) r|=uint32_t(p[k/2+i])<<(8*i);
    return r;
}
__device__ __forceinline__ void mma_fp4(float (&d)[4],const uint32_t (&a)[4],const uint32_t (&b)[2], uint32_t sa,uint32_t sb){
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
    // UE4M3 unit scale (0x38), four scale bytes per operand.
    uint32_t s=0x38383838u;
    asm volatile(
      "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
      "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3}, {%10}, {%12,%12}, {%11}, {%12,%12};"
      : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3])
      : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]),"r"(b[0]),"r"(b[1]),"r"(sa), "r"(sb), "h"(uint16_t(0)));
#else
    asm volatile("trap;");
#endif
}

__device__ uint32_t scale4(const uint8_t*p){return uint32_t(p[0])|(uint32_t(p[1])<<8)|(uint32_t(p[2])<<16)|(uint32_t(p[3])<<24);}
__global__ void native_nvfp4(const uint8_t*w,const uint8_t*x,const uint8_t*ws,const uint8_t*xs,float*y,int m,int n,int k,float global){
 int lane=threadIdx.x,g=lane/4,t=lane%4,r=blockIdx.x*16+g,c=blockIdx.y*8+g;
 float d[4]={};
 for(int h=0;h<k;h+=64){
 int j=h+t*8;
 const uint8_t *p=r<m?w+size_t(r)*k/2:nullptr,*p1=r+8<m?w+size_t(r+8)*k/2:nullptr,*q=c<n?x+size_t(c)*k/2:nullptr;
 uint32_t a[4]={p?pack_a(p,j):0,p1?pack_a(p1,j):0,p?pack_a(p,j+32):0,p1?pack_a(p1,j+32):0};
 uint32_t b[2]={q?pack_a(q,j):0,q?pack_a(q,j+32):0};
 // A scale fragment selects the upper/lower eight rows by lane parity.
 int sr=r+(t%2)*8;
 uint32_t sa=sr<m?scale4(ws+size_t(sr)*(k/16)+h/16):0;
 uint32_t sb=c<n?scale4(xs+size_t(c)*(k/16)+h/16):0;
 mma_fp4(d,a,b,sa,sb);
 }
 for(int i=0;i<4;i++){int rr=r+(i/2)*8,cc=blockIdx.y*8+t*2+i%2;if(rr<m&&cc<n)y[size_t(cc)*m+rr]=d[i]*global;}
}
extern "C" cudaError_t launch_native_nvfp4(const uint8_t*w,const uint8_t*x,const uint8_t*ws,const uint8_t*xs,float*y,int m,int n,int k,float global,cudaStream_t stream){
 if(!w||!x||!ws||!xs||!y||m<=0||n<=0||k<=0||k%64)return cudaErrorInvalidValue;
 native_nvfp4<<<dim3((m+15)/16,(n+7)/8),32,0,stream>>>(w,x,ws,xs,y,m,n,k,global);
 return cudaGetLastError();
}
