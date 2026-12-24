// SPDX-License-Identifier: MIT
// Short CUPTI activity trace of the actual ggml CUDA backend graph using
// synthetic PTQ1_0 weights and FP32 activations. No model or runtime changes.
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cupti.h>
#include <cupti_runtime_cbid.h>
#include "ggml.h"
#include "ggml-backend.h"
#include "ggml-alloc.h"
#include "ggml-cuda.h"
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <string>
#include <vector>
#include <mutex>
#include <map>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <numeric>
#include <cstring>
#include <stdexcept>
static void cucheck(CUptiResult e,const char*w){if(e!=CUPTI_SUCCESS){const char*s=nullptr;cuptiGetResultString(e,&s);throw std::runtime_error(std::string(w)+": "+(s?s:"CUPTI error"));}}
#define CQ(x) cucheck((x),#x)
#define REQ(x) do{if(!(x))throw std::runtime_error("assert " #x);}while(0)
struct Rec{std::string name;uint64_t start,end;int gx,gy,gz,bx,by,bz,regs,sm,dm;};
static std::vector<Rec> records;
static std::mutex lock;
static size_t dropped=0;
static int graph_launches=0;
static void CUPTIAPI request(uint8_t**buf,size_t*size,size_t*max){*size=1u<<20;*buf=(uint8_t*)_aligned_malloc(*size,8);*max=0;}
static void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t*buf,size_t,size_t valid){
 std::lock_guard<std::mutex> g(lock);
 if(valid){CUpti_Activity*record=nullptr;while(cuptiActivityGetNextRecord(buf,valid,&record)==CUPTI_SUCCESS){
  if(record->kind==CUPTI_ACTIVITY_KIND_RUNTIME){auto*a=(CUpti_ActivityAPI*)record;if(a->cbid==CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_v10000||a->cbid==CUPTI_RUNTIME_TRACE_CBID_cudaGraphLaunch_ptsz_v10000)graph_launches++;}
  if(record->kind==CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL||record->kind==CUPTI_ACTIVITY_KIND_KERNEL){
   auto*k=(CUpti_ActivityKernel11*)record;
   records.push_back({k->name?k->name:"?",k->start,k->end,k->gridX,k->gridY,k->gridZ,k->blockX,k->blockY,k->blockZ,k->registersPerThread,k->staticSharedMemory,k->dynamicSharedMemory});
  }
 }}
 size_t lost=0;if(cuptiActivityGetNumDroppedRecords(ctx,stream,&lost)==CUPTI_SUCCESS)dropped+=lost;_aligned_free(buf);
}
struct Loader {
 HMODULE base{},core{},cuda{};
 template<class T>T f(const char*name){for(auto h:{base,core,cuda})if(h){auto p=GetProcAddress(h,name);if(p)return reinterpret_cast<T>(p);}throw std::runtime_error(std::string("missing symbol ")+name);}
 explicit Loader(const wchar_t*dir){std::wstring d(dir);SetDllDirectoryW(d.c_str());base=LoadLibraryW((d+L"\\ggml-base.dll").c_str());core=LoadLibraryW((d+L"\\ggml.dll").c_str());cuda=LoadLibraryW((d+L"\\ggml-cuda.dll").c_str());REQ(base&&core&&cuda);}
};
struct Block {uint8_t qs[24],qh[2];__half d;};
static_assert(sizeof(Block)==28);
static uint32_t state=0x7129f03u;
static uint32_t rnd(){state^=state<<13;state^=state>>17;state^=state<<5;return state;}
static uint8_t canon(unsigned b){return uint8_t((b*256+242)/243);}

// Joined immutable PTQ row groups: one graph mul_mat and non-owning output views.
// Original weight file untouched; no repeated concatenation inside graph replay.
// Model conversion is deliberately NOT part of this stand.
struct Inputs {
 int m,n,k,h=1024,rank=16;std::vector<Block>w0,w1;std::vector<float>x,rot,sign,gate;
 std::vector<__half>a0,a1,b0,b1;
 Inputs(int m,int n,int k):m(m),n(n),k(k),w0(size_t(m)*(k/128)),w1(w0.size()),x(size_t(n)*k),rot(h*h),sign(k),gate(rank),a0(k*rank),a1(a0.size()),b0(rank*m),b1(b0.size()){
  state=0x7129f03u;
  auto fill=[&](auto&w){const float d[]={0.f,.07123f,.0934f,.17f,.391f,.55f,.93f,1.13f,2.42f,3.79f};for(size_t b=0;b<w.size();b++){auto&z=w[b];for(auto&v:z.qs)v=canon(rnd()%243);for(auto&v:z.qh)v=canon(3*(rnd()%81));z.d=__float2half(d[b%10]*.125f);}};
  fill(w0);fill(w1);
  for(size_t i=0;i<x.size();i++){int a=0;for(int j=0;j<4;j++)a+=int(rnd()%2048)-1024;x[i]=i<16?0.f:float(a)/1024.f;}
  for(int i=0;i<k;i++)sign[i]=(rnd()&1)?1.f:-1.f;
  for(int i=0;i<h;i++)for(int j=0;j<h;j++){unsigned x=i&j;int parity=0;while(x){parity^=1;x&=x-1;}rot[size_t(i)*h+j]=(parity?-1.f:1.f)/32.f;}
  for(int i=0;i<rank;i++)gate[i]=1.f+float(int(i%5)-2)*.035f;
  for(auto*v:{&a0,&a1,&b0,&b1})for(auto&z:*v)z=__float2half(float(int(rnd()%129)-64)/2048.f);
 }
};
struct Result {std::vector<float> first,second;double wall;int records,quant,mmq,fixup,fwht;};
using Clock=std::chrono::steady_clock;
static uint64_t digest(const std::vector<float>&v){uint64_t h=14695981039346656037ull;for(size_t i=0;i<v.size()*4;i++){h^=((const uint8_t*)v.data())[i];h*=1099511628211ull;}return h;}
static Result trial(Loader&l,const Inputs&z,bool grouped,bool with_lora,bool use_fwht){
 #define FN(x) auto p_##x=l.f<decltype(&x)>(#x)
 FN(ggml_init);FN(ggml_free);FN(ggml_new_tensor_2d);FN(ggml_mul_mat);FN(ggml_new_graph);FN(ggml_build_forward_expand);
 FN(ggml_mul);FN(ggml_reshape_2d);FN(ggml_mul_mat_set_hint);FN(ggml_view_2d);FN(ggml_add);FN(ggml_scale);FN(ggml_cont);FN(ggml_swiglu_split);
 FN(ggml_backend_cuda_init);FN(ggml_backend_free);FN(ggml_backend_alloc_ctx_tensors);FN(ggml_backend_buffer_free);
 FN(ggml_backend_tensor_set);FN(ggml_backend_tensor_get);FN(ggml_backend_graph_compute_async);FN(ggml_backend_synchronize);
 #undef FN
 int m=z.m,n=z.n,k=z.k,h=z.h,r=z.rank;
 auto backend=p_ggml_backend_cuda_init(0);REQ(backend);
 ggml_init_params params{4*1024*1024,nullptr,true};auto ctx=p_ggml_init(params);REQ(ctx);
 auto tensor=[&](ggml_type t,int a,int b){return p_ggml_new_tensor_2d(ctx,t,a,b);};
 auto x=tensor(GGML_TYPE_F32,k,n);ggml_tensor*rot=nullptr,*sign=nullptr,*xr=x;
 if(use_fwht){rot=tensor(GGML_TYPE_F32,h,h);sign=tensor(GGML_TYPE_F32,k,1);
  auto signed_x=p_ggml_mul(ctx,x,sign);auto rsh=p_ggml_reshape_2d(ctx,signed_x,h,k/h*n);
  auto rot_mm=p_ggml_mul_mat(ctx,rot,rsh);p_ggml_mul_mat_set_hint(rot_mm,GGML_HINT_SRC0_IS_HADAMARD);
  xr=p_ggml_reshape_2d(ctx,rot_mm,k,n);}
 auto w0=tensor(GGML_TYPE_PTQ1_0,k,grouped?m*2:m),w1=grouped?nullptr:tensor(GGML_TYPE_PTQ1_0,k,m);
 ggml_tensor *g0=nullptr,*g1=nullptr;
 if(grouped){
  auto joint=p_ggml_mul_mat(ctx,w0,xr);
  // Views retain the same backing buffer and per-token stride. No D2D copy.
  g0=p_ggml_view_2d(ctx,joint,m,n,joint->nb[1],0);g1=p_ggml_view_2d(ctx,joint,m,n,joint->nb[1],sizeof(float)*m);
 }else {g0=p_ggml_mul_mat(ctx,w0,xr);g1=p_ggml_mul_mat(ctx,w1,xr);}
 ggml_tensor *a0=nullptr,*a1=nullptr,*b0=nullptr,*b1=nullptr,*slot_gate=nullptr;
 auto y0=g0,y1=g1;
 if(with_lora){
  a0=tensor(GGML_TYPE_F16,k,r);a1=tensor(GGML_TYPE_F16,k,r);b0=tensor(GGML_TYPE_F16,r,m);b1=tensor(GGML_TYPE_F16,r,m);
  slot_gate=tensor(GGML_TYPE_F32,r,1);
  // Preserve primal x (not rotated x), independent LoRA A/B, per-rank loop multiplier and scale.
  auto add_delta=[&](ggml_tensor*base,ggml_tensor*a,ggml_tensor*b){
   auto h0=p_ggml_mul_mat(ctx,a,x);auto h1=p_ggml_mul(ctx,h0,slot_gate);auto d=p_ggml_mul_mat(ctx,b,h1);
   return p_ggml_add(ctx,base,p_ggml_scale(ctx,d,.5f));};
  y0=add_delta(g0,a0,b0);y1=add_delta(g1,a1,b1);
 }else if(grouped){
  // Downstream SwiGLU accepts contiguous inputs in supported builds.
  // Keep copies if needed (counted by the trace). Do not silently drop them.
  y0=p_ggml_cont(ctx,g0);y1=p_ggml_cont(ctx,g1);
 }
 auto y=p_ggml_swiglu_split(ctx,y0,y1);auto graph=p_ggml_new_graph(ctx);p_ggml_build_forward_expand(graph,y);
 auto buf=p_ggml_backend_alloc_ctx_tensors(ctx,backend);REQ(buf);
 auto upload=[&](ggml_tensor*t,const auto&v){p_ggml_backend_tensor_set(t,v.data(),0,v.size()*sizeof(v[0]));};
 if(grouped){
  // Exact contiguous row copies once before execution (fixture only). Actual
  // deployment should allocate joined tensor at load, not keep both copies.
  p_ggml_backend_tensor_set(w0,z.w0.data(),0,z.w0.size()*sizeof(Block));
  p_ggml_backend_tensor_set(w0,z.w1.data(),z.w0.size()*sizeof(Block),z.w1.size()*sizeof(Block));
 }else {upload(w0,z.w0);upload(w1,z.w1);}
 if(use_fwht){upload(rot,z.rot);upload(sign,z.sign);}
 if(with_lora){upload(a0,z.a0);upload(a1,z.a1);upload(b0,z.b0);upload(b1,z.b1);upload(slot_gate,z.gate);}
 upload(x,z.x);
 auto call=[&](){REQ(p_ggml_backend_graph_compute_async(backend,graph)==GGML_STATUS_SUCCESS);};
 for(int i=0;i<5;i++){call();p_ggml_backend_synchronize(backend);}
 Result res;res.first.resize(size_t(m)*n);res.second.resize(res.first.size());
 p_ggml_backend_tensor_get(y,res.first.data(),0,res.first.size()*sizeof(float));
 // Timing outside the CUPTI capture region. Same graph, repeated calls.
 auto t0=Clock::now();for(int i=0;i<20;i++)call();p_ggml_backend_synchronize(backend);auto t1=Clock::now();
 res.wall=std::chrono::duration<double,std::micro>(t1-t0).count()/20.;
 CQ(cuptiActivityFlushAll(0));{std::lock_guard<std::mutex>g(lock);records.clear();dropped=0;graph_launches=0;}
 CQ(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_RUNTIME));call();p_ggml_backend_synchronize(backend);CQ(cuptiActivityFlushAll(0));CQ(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_RUNTIME));
 res.records=res.quant=res.mmq=res.fixup=res.fwht=0;
 {std::lock_guard<std::mutex>g(lock);for(auto&q:records){
  res.records++;res.quant+=q.name.find("quantize_mmq_q8_1")!=std::string::npos;
  res.fixup+=q.name.find("mul_mat_q_stream_k_fixup")!=std::string::npos;
  res.mmq+=(q.name.find("mul_mat_q")!=std::string::npos&&q.name.find("fixup")==std::string::npos);
  res.fwht+=q.name.find("fwht")!=std::string::npos;
  std::printf("KERNEL mode=%s us=%.4f grid=%d,%d,%d %s\n",grouped?"joined":"separate",(q.end-q.start)/1000.,q.gx,q.gy,q.gz,q.name.c_str());
 }std::printf("TRACE dropped=%zu records=%d cudaGraphLaunch=%d\n",dropped,res.records,graph_launches);REQ(!dropped&&res.records>0);}
 // Same graph/address, same initialized weights, change input after warm replay.
 // Captured quantization must be recomputed, not stale cache across steps.
 auto x2=z.x;for(size_t i=0;i<x2.size();i++)x2[i]=.75f*x2[i]+(i%11==0?.12f:-.03f);
 upload(x,x2);call();p_ggml_backend_synchronize(backend);p_ggml_backend_tensor_get(y,res.second.data(),0,res.second.size()*sizeof(float));
 std::printf("RESULT mode=%s lora=%d fwht=%d M=%d N=%d K=%d wall_us=%.3f kernels=%d explicit_q8=%d mmq_main=%d fixup=%d fwht_kernels=%d\n",grouped?"joined":"separate",with_lora,use_fwht,m,n,k,res.wall,res.records,res.quant,res.mmq,res.fixup,res.fwht);
 std::printf("DIGEST mode=%s original=%016llx changed=%016llx\n",grouped?"joined":"separate",(unsigned long long)digest(res.first),(unsigned long long)digest(res.second));
 p_ggml_backend_buffer_free(buf);p_ggml_free(ctx);p_ggml_backend_free(backend);return res;
}
static double nrmse(const std::vector<float>&a,const std::vector<float>&b,const char*tag,bool compare=true){
 REQ(a.size()==b.size());double s=0,e=0,ma=0;size_t bit=0;
 for(size_t i=0;i<a.size();i++){REQ(std::isfinite(a[i])&&std::isfinite(b[i]));double v=a[i],d=double(b[i])-v;s+=v*v;e+=d*d;ma=std::max(ma,std::abs(d));bit+=memcmp(&a[i],&b[i],4)!=0;}
 double err=std::sqrt(e/std::max(s,1e-30));std::printf("PARITY %s NRMSE=%.9g maxabs=%.9g bitdiff=%zu/%zu\n",tag,err,ma,bit,a.size());if(compare)REQ(err<2e-5);return err;
}
int main(int argc,char**argv){
 try{
  REQ(argc>=4);std::string s=argv[1];std::wstring ws(s.begin(),s.end());int m=std::atoi(argv[2]),n=std::atoi(argv[3]),k=5120;bool with_lora=argc<5||std::atoi(argv[4]),fwht=argc<6||std::atoi(argv[5]);
  REQ(m>0&&n>0);CQ(cuptiActivityRegisterCallbacks(request,complete));CQ(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));Loader l(ws.c_str());
  Inputs z(m,n,k);auto a=trial(l,z,false,with_lora,fwht),b=trial(l,z,true,with_lora,fwht);
  nrmse(a.first,b.first,"original_input");nrmse(a.second,b.second,"changed_input");REQ(nrmse(a.first,a.second,"input_changed",false)>.01);
  std::printf("PAIR speedup=%.5f baseline_us=%.3f joined_us=%.3f kernel_delta=%d explicit_q8_delta=%d\n",a.wall/b.wall,a.wall,b.wall,a.records-b.records,a.quant-b.quant);
  CQ(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));std::puts("GROUPED Q8 PASS");
 }catch(const std::exception&e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}return 0;
}
