// SPDX-License-Identifier: MIT
// Short CUPTI activity trace of the actual ggml CUDA backend graph using
// synthetic PTQ1_0 weights and FP32 activations. No model or runtime changes.
#define NOMINMAX
#include <windows.h>
#include <cuda_runtime_api.h>
#include <cuda_fp16.h>
#include <cupti.h>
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
#include <stdexcept>
static void cucheck(CUptiResult e,const char*w){if(e!=CUPTI_SUCCESS){const char*s=nullptr;cuptiGetResultString(e,&s);throw std::runtime_error(std::string(w)+": "+(s?s:"CUPTI error"));}}
#define CQ(x) cucheck((x),#x)
#define REQ(x) do{if(!(x))throw std::runtime_error("assert " #x);}while(0)
struct Rec{std::string name;uint64_t start,end;int gx,gy,gz,bx,by,bz,regs,sm,dm;};
static std::vector<Rec> records;
static std::mutex lock;
static size_t dropped=0;
static void CUPTIAPI request(uint8_t**buf,size_t*size,size_t*max){*size=1u<<20;*buf=(uint8_t*)_aligned_malloc(*size,8);*max=0;}
static void CUPTIAPI complete(CUcontext ctx,uint32_t stream,uint8_t*buf,size_t,size_t valid){
 std::lock_guard<std::mutex> g(lock);
 if(valid){CUpti_Activity*record=nullptr;while(cuptiActivityGetNextRecord(buf,valid,&record)==CUPTI_SUCCESS){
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
static void trace(Loader&l,int n){
 #define FN(x) auto p_##x=l.f<decltype(&x)>(#x)
 FN(ggml_init);FN(ggml_free);FN(ggml_new_tensor_2d);FN(ggml_mul_mat);FN(ggml_new_graph);FN(ggml_build_forward_expand);
 FN(ggml_backend_cuda_init);FN(ggml_backend_free);FN(ggml_backend_alloc_ctx_tensors);FN(ggml_backend_buffer_free);
 FN(ggml_backend_tensor_set);FN(ggml_backend_graph_compute_async);FN(ggml_backend_synchronize);
 #undef FN
 const int m=5120,k=5120;state=0x7129f03u;
 std::vector<Block>w(size_t(m)*(k/128)); std::vector<float>x(size_t(n)*k);
 const float d[]={0.f,.07123f,.0934f,.17f,.391f,.55f,.93f,1.13f,2.42f,3.79f};
 for(size_t b=0;b<w.size();b++){
  auto&z=w[b];for(auto&v:z.qs)v=canon(rnd()%243);for(auto&v:z.qh)v=canon(3*(rnd()%81));
  if(b==0){for(auto&v:z.qs)v=128;for(auto&v:z.qh)v=canon(120);}
  if(b%19!=0)(void)rnd();z.d=__float2half(d[b%10]);
 }
 for(size_t i=0;i<x.size();i++){int a=0;for(int j=0;j<4;j++)a+=int(rnd()%2048)-1024;x[i]=i<16?0.f:float(a)/1024.f;}
 auto backend=p_ggml_backend_cuda_init(0);REQ(backend);
 ggml_init_params params{1024*1024,nullptr,true};auto ctx=p_ggml_init(params);REQ(ctx);
 auto wt=p_ggml_new_tensor_2d(ctx,GGML_TYPE_PTQ1_0,k,m),xt=p_ggml_new_tensor_2d(ctx,GGML_TYPE_F32,k,n);
 auto y=p_ggml_mul_mat(ctx,wt,xt);auto graph=p_ggml_new_graph(ctx);p_ggml_build_forward_expand(graph,y);
 auto buf=p_ggml_backend_alloc_ctx_tensors(ctx,backend);REQ(buf);
 p_ggml_backend_tensor_set(wt,w.data(),0,w.size()*sizeof(Block));p_ggml_backend_tensor_set(xt,x.data(),0,x.size()*sizeof(float));
 auto call=[&](){REQ(p_ggml_backend_graph_compute_async(backend,graph)==GGML_STATUS_SUCCESS);};
 for(int i=0;i<4;i++){call();p_ggml_backend_synchronize(backend);}CQ(cuptiActivityFlushAll(0));
 {std::lock_guard<std::mutex>g(lock);records.clear();dropped=0;}
 for(int i=0;i<5;i++){call();p_ggml_backend_synchronize(backend);}
 CQ(cuptiActivityFlushAll(0));
 std::printf("TRACE M=%d N=%d K=%d 5 warmed graph operations\n",m,n,k);
 {std::lock_guard<std::mutex>g(lock);
  struct Agg{Rec r;int count=0;double total=0;};std::map<std::string,Agg> groups;
  for(auto&r:records){REQ(r.end>=r.start);std::string key=r.name+" grid="+std::to_string(r.gx)+","+std::to_string(r.gy)+","+std::to_string(r.gz)+" block="+std::to_string(r.bx)+","+std::to_string(r.by)+","+std::to_string(r.bz);auto&i=groups[key];i.r=r;i.count++;i.total+=(r.end-r.start)/1000.;}
  for(auto&[key,v]:groups)std::printf("KERNEL count=%d mean_us=%.5f regs=%d static_shared=%d dynamic_shared=%d %s\n",v.count,v.total/v.count,v.r.regs,v.r.sm,v.r.dm,key.c_str());
  std::printf("RECORDS %zu dropped=%zu\n",records.size(),dropped);REQ(!dropped&&records.size()>0);
 }
 p_ggml_backend_buffer_free(buf);p_ggml_free(ctx);p_ggml_backend_free(backend);
}
int main(int argc,char**argv){
 try{REQ(argc>=2);std::string s=argv[1];std::wstring ws(s.begin(),s.end());CQ(cuptiActivityRegisterCallbacks(request,complete));CQ(cuptiActivityEnable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));Loader l(ws.c_str());
 for(int n:{8,32,64})trace(l,n);
 CQ(cuptiActivityDisable(CUPTI_ACTIVITY_KIND_CONCURRENT_KERNEL));std::puts("TRACE PASS");}
 catch(const std::exception&e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}return 0;
}
