// SPDX-License-Identifier: MIT
// Standalone hardware oracle and timing experiment. No model or host runtime is modified.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>
#ifdef PTQ_WITH_GGML
#define NOMINMAX
#include <windows.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#endif
struct Block { uint8_t qs[24], qh[2]; __half d; };
static_assert(sizeof(Block)==28);
extern "C" cudaError_t launch_ptq_variants(const Block*,const float*,float*,int,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_ptq_swar(const Block*,const float*,float*,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_ptq_fp4(const Block*,const uint8_t*,float*,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_ptq_nvfp4(const Block*,const uint8_t*,const uint8_t*,float,float*,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_ptq_pipeline(const Block*,const uint8_t*,const uint8_t*,float,float*,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_native_nvfp4(const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,float*,int,int,int,float,cudaStream_t);
extern "C" cudaError_t launch_nvfp4_quant(const float*,uint8_t*,uint8_t*,int,int,float,cudaStream_t);
static void ck(cudaError_t e,const char *where){if(e!=cudaSuccess)throw std::runtime_error(std::string(where)+": "+cudaGetErrorString(e));}
static void cb(cublasStatus_t e,const char*where){if(e!=CUBLAS_STATUS_SUCCESS)throw std::runtime_error(std::string(where)+" CUBLAS="+std::to_string(int(e)));}
#define CK(x) ck((x),#x)
#define CB(x) cb((x),#x)
#define REQ(x) do{if(!(x))throw std::runtime_error("assert: " #x);}while(0)
using clk=std::chrono::steady_clock;
template<class T> struct Dev {
 T *p=nullptr; size_t n;
 explicit Dev(size_t count):n(count){CK(cudaMalloc((void**)&p,count*sizeof(T)));}
 ~Dev(){if(p)cudaFree(p);}
 Dev(const Dev&)=delete; Dev&operator=(const Dev&)=delete;
 void set(const std::vector<T>&v){REQ(v.size()==n);CK(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));}
 std::vector<T> get(){std::vector<T> v(n);CK(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost));return v;}
};
static uint32_t rng=0x7129f03u;
static uint32_t rnd(){rng^=rng<<13;rng^=rng>>17;rng^=rng<<5;return rng;}
static uint8_t canon(unsigned raw){return uint8_t((raw*256+242)/243);}
static int reftrit(const Block &b,int i){
  unsigned a,t;
  if(i<80){a=b.qs[i%16];t=i/16;}
  else if(i<120){a=b.qs[16+(i-80)%8];t=(i-80)/8;}
  else {a=b.qh[(i-120)%2];t=(i-120)/2;}
  constexpr unsigned p[]={1,3,9,27,81};
  return int((((a*p[t])&255u)*3u)>>8)-1;
}
static float dec8(unsigned b){
 if(b==127)return std::numeric_limits<float>::quiet_NaN();
 unsigned e=b>>3,m=b&7;
 return e?std::ldexp(1.f+float(m)/8.f,int(e)-7):std::ldexp(float(m),-9);
}
static unsigned enc8(float v){
 unsigned best=0; float err=std::numeric_limits<float>::infinity();
 for(unsigned i=0;i<=126;++i){float e=std::fabs(v-dec8(i));if(e<err||(e==err&&!(i&1))){best=i;err=e;}}
 return best;
}
static const float fp4[]={0,.5f,1,1.5f,2,3,4,6};
static unsigned enc4(float v){
 unsigned best=0;float err=std::numeric_limits<float>::infinity();
 for(unsigned i=0;i<8;++i){float e=std::fabs(std::fabs(v)-fp4[i]);if(e<err||(e==err&&!(i&1))){best=i;err=e;}}
 return best|((std::signbit(v)&&best)?8u:0u);
}
static float dec4(unsigned code){return (code&8)?-fp4[code&7]:fp4[code&7];}
static unsigned nib(const std::vector<uint8_t>&q,size_t i){return (q[i/2]>>(4*(i%2)))&15;}
static void setnib(std::vector<uint8_t>&q,size_t i,unsigned d){q[i/2]|=uint8_t(d<<(4*(i%2)));}
static const float scales[]={.125f,.25f,.5f,1.f,2.f,4.f};
struct Fixture {
 int m,n,k; float global;
 std::vector<Block>w; std::vector<float>x;
 std::vector<uint8_t>wq,ws;
 std::vector<__nv_bfloat16>wb,xb;
 Fixture(int M,int N,int K,bool large):m(M),n(N),k(K),global(large?1.f:.5f),
   w(size_t(M)*(K/128)), x(size_t(N)*K), wq(size_t(M)*K/2),ws(size_t(M)*K/16),
   wb(size_t(M)*K),xb(size_t(N)*K){
   rng=0x7129f03u;
   for(size_t b=0;b<w.size();b++){
    auto &z=w[b];
    for(auto &v:z.qs)v=canon(rnd()%243);
    for(auto &v:z.qh)v=canon(3*(rnd()%81));
    if(b==0){for(auto &v:z.qs)v=128;for(auto &v:z.qh)v=canon(120);}
    const float d= b%19==0?0.f:scales[rnd()%6];
    z.d=__float2half(d);
    for(int i=0;i<128;++i){
     int t=reftrit(z,i);size_t pos=b*128+i;
     setnib(wq,pos,t<0?10:t>0?2:0);
     wb[pos]=__float2bfloat16(d*t);
    }
    for(int i=0;i<8;i++)ws[b*8+i]=uint8_t(enc8(d));
   }
   for(size_t i=0;i<x.size();++i){
    float v;
    if(large){int a=0;for(int j=0;j<4;j++)a+=int(rnd()%2048)-1024;v=float(a)/1024.f;}
    else v=(float(int(rnd()%65)-32)/8.f)*scales[(i/16)%6];
    if(i/16==0)v=0;
    x[i]=v;xb[i]=__float2bfloat16(v);
   }
 }
 void quant_ref(std::vector<uint8_t>&q,std::vector<uint8_t>&s,std::vector<float>&dst)const{
  q.assign(x.size()/2,0);s.resize(x.size()/16);dst.resize(x.size());
  for(size_t b=0;b<s.size();++b){
   float a=0;for(int i=0;i<16;i++)a=std::max(a,std::fabs(x[b*16+i]/global));
   unsigned code=enc8(std::min(a/6.f,448.f));if(a>0&&!code)code=1;
   s[b]=uint8_t(code);float sc=dec8(code);
   for(int i=0;i<16;i++){size_t j=b*16+i;unsigned c=enc4(sc>0?x[j]/global/sc:0);setnib(q,j,c);dst[j]=dec4(c)*sc*global;}
  }
 }
 std::vector<float> oracle(const std::vector<float>&in)const{
  std::vector<float> y(size_t(m)*n);
  for(int c=0;c<n;c++)for(int r=0;r<m;r++){
   double sum=0;
   for(int b=0;b<k/128;b++){const auto&z=w[size_t(r)*(k/128)+b];double d=__half2float(z.d);
    for(int i=0;i<128;i++)sum+=d*reftrit(z,i)*in[size_t(c)*k+b*128+i];}
   y[size_t(c)*m+r]=float(sum);
  }
  return y;
 }
};
struct Err{double maxa=0,nrmse=0,cos=0;size_t bitdiff=0;};
static Err errors(const std::vector<float>&ref,const std::vector<float>&v){
 REQ(ref.size()==v.size());Err e;double d2=0,r2=0,v2=0,xy=0;
 for(size_t i=0;i<v.size();i++){REQ(std::isfinite(v[i])&&std::isfinite(ref[i]));double d=double(v[i])-ref[i];e.maxa=std::max(e.maxa,std::fabs(d));d2+=d*d;r2+=double(ref[i])*ref[i];v2+=double(v[i])*v[i];xy+=double(ref[i])*v[i];e.bitdiff+=std::memcmp(&ref[i],&v[i],sizeof(float))!=0;}
 e.nrmse=std::sqrt(d2/std::max(r2,1e-30));e.cos=r2&&v2?xy/std::sqrt(r2*v2):1;return e;
}
static void report(const char*label,const Err&e){std::printf("ERR %s max=%.8g nrmse=%.8g cos=%.9f bitdiff=%zu\n",label,e.maxa,e.nrmse,e.cos,e.bitdiff);}
struct Gpu {
 Fixture &f;Dev<Block>w;Dev<float>x,y;Dev<uint8_t>q,s,wq,ws;Dev<__nv_bfloat16>wb,xb;
 cublasHandle_t blas{};cudaStream_t stream{};
 Gpu(Fixture&F):f(F),w(F.w.size()),x(F.x.size()),y(size_t(F.m)*F.n),q(F.x.size()/2),s(F.x.size()/16),wq(F.wq.size()),ws(F.ws.size()),wb(F.wb.size()),xb(F.xb.size()){
  CK(cudaStreamCreate(&stream));CB(cublasCreate(&blas));CB(cublasSetStream(blas,stream));
  auto a=clk::now();w.set(f.w);x.set(f.x);auto b=clk::now();
  wq.set(f.wq);ws.set(f.ws);wb.set(f.wb);xb.set(f.xb);
  auto c=clk::now();std::printf("TRANSFER PTQ+FP32_H2D bytes=%zu wall_ms=%.3f other_formats_H2D bytes=%zu wall_ms=%.3f\n",f.w.size()*28+f.x.size()*4,std::chrono::duration<double,std::milli>(b-a).count(),f.wq.size()+f.ws.size()+2*(f.wb.size()+f.xb.size()),std::chrono::duration<double,std::milli>(c-b).count());
 }
 ~Gpu(){if(blas)cublasDestroy(blas);if(stream)cudaStreamDestroy(stream);}
 void quant(){CK(launch_nvfp4_quant(x.p,q.p,s.p,f.k,f.n,f.global,stream));}
 void scalar(int mode){CK(launch_ptq_variants(w.p,x.p,y.p,f.m,f.n,f.k,mode,stream));}
 void swar(){CK(launch_ptq_swar(w.p,x.p,y.p,f.m,f.n,f.k,stream));}
 void direct(){CK(launch_ptq_nvfp4(w.p,q.p,s.p,f.global,y.p,f.m,f.n,f.k,stream));}
 void pipeline(){CK(launch_ptq_pipeline(w.p,q.p,s.p,f.global,y.p,f.m,f.n,f.k,stream));}
 void native(){CK(launch_native_nvfp4(wq.p,q.p,ws.p,s.p,y.p,f.m,f.n,f.k,f.global,stream));}
 void raw(){CK(launch_ptq_fp4(w.p,q.p,y.p,f.m,f.n,f.k,stream));}
 void gemm(){float a=1,b=0;CB(cublasGemmEx(blas,CUBLAS_OP_T,CUBLAS_OP_N,f.m,f.n,f.k,&a,wb.p,CUDA_R_16BF,f.k,xb.p,CUDA_R_16BF,f.k,&b,y.p,CUDA_R_32F,f.m,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));}
 std::vector<float> output(){CK(cudaStreamSynchronize(stream));return y.get();}
};
static void run_small(int m,int n,int k){
 std::printf("SMALL M=%d N=%d K=%d\n",m,n,k);Fixture f(m,n,k,false);Gpu g(f);
 auto expected=f.oracle(f.x);
 for(int i=0;i<3;i++){g.scalar(i);auto e=errors(expected,g.output());report(("scalar_"+std::to_string(i)).c_str(),e);REQ(e.nrmse<1e-6);}
 g.swar();auto es=errors(expected,g.output());report("swar",es);REQ(es.nrmse<1e-6);
 std::vector<uint8_t> q,s;std::vector<float>xq;f.quant_ref(q,s,xq);
 g.quant();CK(cudaStreamSynchronize(g.stream));auto aq=g.q.get();auto as=g.s.get();
 REQ(aq==q);REQ(as==s);
 auto exact_q=f.oracle(xq);report("activation_quant_error",errors(expected,exact_q));
 g.direct();auto d=errors(exact_q,g.output());report("direct",d);REQ(d.nrmse<5e-5);
 g.pipeline();auto p=errors(exact_q,g.output());report("pipeline",p);REQ(p.nrmse<5e-5);
 g.native();auto v=errors(exact_q,g.output());report("native",v);REQ(v.nrmse<5e-5);
 for(size_t i=0;i<xq.size();i++)xq[i]=dec4(nib(q,i));g.raw();auto rr=errors(f.oracle(xq),g.output());report("raw",rr);REQ(rr.nrmse<5e-5);
 auto y=f.x; y[0]=std::numeric_limits<float>::infinity(); if(y.size()>16)y[16]=std::numeric_limits<float>::quiet_NaN();g.x.set(y);
 g.quant();CK(cudaStreamSynchronize(g.stream));auto mq=g.q.get();auto ms=g.s.get();REQ(ms[0]==127&&ms[1]==127);
 for(int i=0;i<16;i++)REQ(mq[i]==0);
 auto inf=std::numeric_limits<float>::infinity(), nan=std::numeric_limits<float>::quiet_NaN();
 for(float bad:{0.f,-1.f,inf,-inf,nan}){
  REQ(launch_nvfp4_quant(g.x.p,g.q.p,g.s.p,k,n,bad,g.stream)==cudaErrorInvalidValue);
  REQ(launch_ptq_nvfp4(g.w.p,g.q.p,g.s.p,bad,g.y.p,m,n,k,g.stream)==cudaErrorInvalidValue);
  REQ(launch_ptq_pipeline(g.w.p,g.q.p,g.s.p,bad,g.y.p,m,n,k,g.stream)==cudaErrorInvalidValue);
  REQ(launch_native_nvfp4(g.wq.p,g.q.p,g.ws.p,g.s.p,g.y.p,m,n,k,bad,g.stream)==cudaErrorInvalidValue);
 }
 REQ(launch_ptq_variants(g.w.p,g.x.p,g.y.p,m,n,k,3,g.stream)==cudaErrorInvalidValue);
 REQ(launch_ptq_swar(g.w.p,g.x.p,g.y.p,m,65536,k,g.stream)==cudaErrorInvalidValue);
 REQ(launch_ptq_nvfp4(g.w.p,g.q.p,g.s.p,1.f,g.y.p,m,524281,k,g.stream)==cudaErrorInvalidValue);
 REQ(launch_ptq_nvfp4(g.w.p,g.q.p,g.s.p,1.f,g.y.p,m,n,k-1,g.stream)==cudaErrorInvalidValue);
 std::puts("SMALL PASS quant byte parity + LUT without init + invalid global/shape/group");
}
static void tim(const char*label,cudaStream_t s,const std::function<void()>&op){
 cudaEvent_t a,b;CK(cudaEventCreate(&a));CK(cudaEventCreate(&b));
 op();CK(cudaStreamSynchronize(s));
 CK(cudaEventRecord(a,s));op();CK(cudaEventRecord(b,s));CK(cudaEventSynchronize(b));float once=0;CK(cudaEventElapsedTime(&once,a,b));
 int reps=std::clamp(int(20.f/std::max(.001f,once)),2,30);
 auto start=clk::now();CK(cudaEventRecord(a,s));for(int i=0;i<reps;i++)op();CK(cudaEventRecord(b,s));CK(cudaEventSynchronize(b));auto stop=clk::now();
 float elapsed;CK(cudaEventElapsedTime(&elapsed,a,b));double wall=std::chrono::duration<double,std::milli>(stop-start).count();
 CK(cudaEventDestroy(a));CK(cudaEventDestroy(b));std::printf("TIME %s reps=%d gpu_ms=%.6f wall_ms=%.6f\n",label,reps,elapsed/reps,wall/reps);
}
#ifdef PTQ_WITH_GGML
struct Ggml {
 HMODULE base{}, core{}, cuda{};
 template<class T>T f(const char*name){FARPROC p=nullptr;for(auto h:{base,core,cuda})if(h&&(p=GetProcAddress(h,name)))break;if(!p)throw std::runtime_error(std::string("missing symbol ")+name);return reinterpret_cast<T>(p);}
 Ggml(const wchar_t*dir){
  std::wstring d(dir);SetDllDirectoryW(d.c_str());
  base=LoadLibraryW((d+L"\\ggml-base.dll").c_str());core=LoadLibraryW((d+L"\\ggml.dll").c_str());cuda=LoadLibraryW((d+L"\\ggml-cuda.dll").c_str());
  if(!base||!core||!cuda)throw std::runtime_error("ggml dll load error "+std::to_string(GetLastError()));
 }
 ~Ggml(){/* keep runtime modules loaded through process exit */}
 void run(Fixture &z,const std::vector<float>&reference){
  #define FN(x) auto p_##x=f<decltype(&x)>(#x)
  FN(ggml_init);FN(ggml_free);FN(ggml_new_tensor_2d);FN(ggml_mul_mat);FN(ggml_new_graph);FN(ggml_build_forward_expand);
  FN(ggml_backend_cuda_init);FN(ggml_backend_free);FN(ggml_backend_alloc_ctx_tensors);FN(ggml_backend_buffer_free);
  FN(ggml_backend_tensor_set);FN(ggml_backend_tensor_get);FN(ggml_backend_graph_compute_async);FN(ggml_backend_synchronize);
  #undef FN
  auto backend=p_ggml_backend_cuda_init(0);REQ(backend);
  ggml_init_params params{1024*1024,nullptr,true};auto ctx=p_ggml_init(params);REQ(ctx);
  auto w=p_ggml_new_tensor_2d(ctx,GGML_TYPE_PTQ1_0,z.k,z.m);
  auto x=p_ggml_new_tensor_2d(ctx,GGML_TYPE_F32,z.k,z.n);auto y=p_ggml_mul_mat(ctx,w,x);
  auto graph=p_ggml_new_graph(ctx);p_ggml_build_forward_expand(graph,y);
  auto buf=p_ggml_backend_alloc_ctx_tensors(ctx,backend);REQ(buf);
  p_ggml_backend_tensor_set(w,z.w.data(),0,z.w.size()*28);
  p_ggml_backend_tensor_set(x,z.x.data(),0,z.x.size()*sizeof(float));
  auto call=[&](){REQ(p_ggml_backend_graph_compute_async(backend,graph)==GGML_STATUS_SUCCESS);};
  call();p_ggml_backend_synchronize(backend);
  auto a=clk::now();call();p_ggml_backend_synchronize(backend);auto b=clk::now();
  double once=std::chrono::duration<double,std::milli>(b-a).count();int reps=std::clamp(int(20/std::max(.001,once)),2,30);
  a=clk::now();for(int i=0;i<reps;i++)call();p_ggml_backend_synchronize(backend);b=clk::now();
  std::printf("TIME ggml_production_PTQ1_0 reps=%d wall_ms=%.6f (graph, activation preparation included)\n",reps,std::chrono::duration<double,std::milli>(b-a).count()/reps);
  std::vector<float> result(reference.size());p_ggml_backend_tensor_get(y,result.data(),0,result.size()*sizeof(float));report("ggml_vs_original_bf16",errors(reference,result));
  p_ggml_backend_buffer_free(buf);p_ggml_free(ctx);p_ggml_backend_free(backend);
 }
};
#endif
static void large(int m,int n,int k
#ifdef PTQ_WITH_GGML
,Ggml*prod
#endif
){
 std::printf("SHAPE M=%d N=%d K=%d\n",m,n,k);Fixture f(m,n,k,true);Gpu g(f);
 // All performance measurements use resident weights. Activation upload and
 // quantization are separate; the combined measurement includes quantization.
 g.gemm();auto ref=g.output();
 std::vector<uint8_t> q,s;std::vector<float>xq;f.quant_ref(q,s,xq);
 g.quant();CK(cudaStreamSynchronize(g.stream));REQ(g.q.get()==q&&g.s.get()==s);
 std::vector<__nv_bfloat16> bx(xq.size());for(size_t i=0;i<bx.size();i++)bx[i]=__float2bfloat16(xq[i]);
 g.xb.set(bx);g.gemm();auto refq=g.output();g.xb.set(f.xb);
 report("quant_loss_bf16",errors(ref,refq));
 g.direct();auto ed=errors(refq,g.output());report("direct_vs_quant_ref",ed);REQ(ed.nrmse<2e-4);
 g.pipeline();auto ep=errors(refq,g.output());report("pipeline_vs_quant_ref",ep);REQ(ep.nrmse<2e-4);
 g.native();auto en=errors(refq,g.output());report("native_vs_quant_ref",en);REQ(en.nrmse<2e-4);
 g.swar();auto sw=errors(ref,g.output());report("swar_vs_original_bf16",sw);
 tim("swar",g.stream,[&]{g.swar();});
 if(n<=8)for(int mode=0;mode<3;mode++)tim(("scalar_"+std::to_string(mode)).c_str(),g.stream,[&]{g.scalar(mode);});
 tim("cublas_bf16_original",g.stream,[&]{g.gemm();});
 tim("quant_only",g.stream,[&]{g.quant();});
 tim("direct_only",g.stream,[&]{g.direct();});
 tim("pipeline_only",g.stream,[&]{g.pipeline();});
 tim("native_only",g.stream,[&]{g.native();});
 tim("direct_with_quant",g.stream,[&]{g.quant();g.direct();});
 tim("pipeline_with_quant",g.stream,[&]{g.quant();g.pipeline();});
 tim("native_with_quant",g.stream,[&]{g.quant();g.native();});
 auto a=clk::now();auto out=g.y.get();auto b=clk::now();std::printf("TRANSFER output_D2H bytes=%zu wall_ms=%.3f\n",out.size()*sizeof(float),std::chrono::duration<double,std::milli>(b-a).count());
#ifdef PTQ_WITH_GGML
 if(prod)prod->run(f,ref);
#endif
}
int main(int argc,char**argv){
 try{int dev=0;CK(cudaGetDevice(&dev));cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,dev));std::printf("DEVICE %s CC=%d.%d\n",p.name,p.major,p.minor);
  size_t free,total;CK(cudaMemGetInfo(&free,&total));std::printf("VRAM free=%zu total=%zu\n",free,total);REQ(free>(size_t(1)<<30));
  const std::string mode=argc>1?argv[1]:"small";
  if(mode=="small"){run_small(1,1,128);run_small(7,3,256);run_small(9,7,128);run_small(16,8,384);run_small(17,9,256);run_small(33,17,128);std::puts("ALL SMALL PASS");return 0;}
#ifdef PTQ_WITH_GGML
  Ggml *prod=nullptr; if(argc>=6){std::string d=argv[5];std::wstring wd(d.begin(),d.end());prod=new Ggml(wd.c_str());}
#endif
  REQ(argc>=5&&mode=="bench");large(std::atoi(argv[2]),std::atoi(argv[3]),std::atoi(argv[4])
#ifdef PTQ_WITH_GGML
   ,prod
#endif
  );std::puts("BENCH PASS");
 }catch(const std::exception&e){std::fprintf(stderr,"FAILED: %s\n",e.what());return 1;}return 0;
}
