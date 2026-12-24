// SPDX-License-Identifier: MIT
// MMQ-like direct shared pack/K256 tile and split-K benchmark.
#define main original_hw_bench_main
#include "hw_bench.cu"
#undef main
extern "C" cudaError_t launch_ptq_residual(const Block*,const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,float,float*,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_ptq_cooperative(const Block*,const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,float,float*,int,int,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_ptq_fp4_mmq(const Block*,const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,float,float*,float*,int,int,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_nvfp4_residual_quant(const float*,uint8_t*,uint8_t*,uint8_t*,uint8_t*,int,int,float,cudaStream_t);
static void irregular(Fixture&f){
 const float d[]={0.f,.07123f,.0934f,.17f,.391f,.55f,.93f,1.13f,2.42f,3.79f};
 for(size_t b=0;b<f.w.size();b++){
  auto&z=f.w[b];z.d=__float2half(d[b%10]);float s=__half2float(z.d);
  for(int i=0;i<128;i++)f.wb[b*128+i]=__float2bfloat16(s*reftrit(z,i));
 }
}
static Err sampled_oracle(const Fixture&f,const std::vector<float>&x,const std::vector<float>&y){
 std::vector<float> r,g;
 for(int row: {0,1,7,f.m/2,f.m-1})for(int col: {0,f.n/2,f.n-1}){
  if(row>=f.m||col>=f.n)continue;
  double sum=0;for(int kb=0;kb<f.k/128;kb++){
   const auto&w=f.w[size_t(row)*(f.k/128)+kb];double d=__half2float(w.d);
   for(int i=0;i<128;i++)sum+=d*reftrit(w,i)*x[size_t(col)*f.k+kb*128+i];
  }
  r.push_back(float(sum));g.push_back(y[size_t(col)*f.m+row]);
 }
 return errors(r,g);
}
static void run_case(int m,int n,int k
#ifdef PTQ_WITH_GGML
,Ggml*prod
#endif
){
 std::printf("MMQ-LIKE M=%d N=%d K=%d synthetic arbitrary FP16 scales\n",m,n,k);
 Fixture f(m,n,k,true);irregular(f);Gpu g(f);Dev<float> partial(size_t(m)*n*2);
 Dev<uint8_t>q1(f.x.size()/2),s1(f.x.size()/16);
 std::vector<uint8_t>q0ref,s0ref,q1ref,s1ref;std::vector<float>x0,x1,x01;
 f.quant_ref(q0ref,s0ref,x0);auto saved=f.x;
 for(size_t i=0;i<f.x.size();i++)f.x[i]-=x0[i];f.quant_ref(q1ref,s1ref,x1);f.x=std::move(saved);
 x01.resize(x0.size());for(size_t i=0;i<x0.size();i++)x01[i]=x0[i]+x1[i];
 auto quant2=[&]{CK(launch_nvfp4_residual_quant(g.x.p,g.q.p,g.s.p,q1.p,s1.p,k,n,f.global,g.stream));};
 auto fused=[&]{CK(launch_ptq_residual(g.w.p,g.q.p,g.s.p,q1.p,s1.p,f.global,g.y.p,m,n,k,g.stream));};
 quant2();CK(cudaStreamSynchronize(g.stream));REQ(g.q.get()==q0ref&&g.s.get()==s0ref&&q1.get()==q1ref&&s1.get()==s1ref);
 std::puts("PASS both GPU packed slices/scales exactly match independent CPU reference");
 report("activation_single",errors(f.x,x0));report("activation_residual",errors(f.x,x01));
 g.gemm();auto bf=g.output();g.direct();auto y0=g.output();fused();auto y01=g.output();
 report("output_single_vs_original_BF16",errors(bf,y0));report("output_residual_vs_original_BF16",errors(bf,y01));
 auto e0=sampled_oracle(f,x0,y0),e1=sampled_oracle(f,x01,y01);report("hardware_single_vs_cpu_sample",e0);report("hardware_residual_vs_cpu_sample",e1);
 REQ(e0.nrmse<1e-5&&e1.nrmse<1e-5);
 tim("single_quant_only",g.stream,[&]{g.quant();});
 tim("residual_quant_only",g.stream,quant2);
 tim("single_mma_only",g.stream,[&]{g.direct();});
 tim("residual_fused_mma_only",g.stream,fused);
 tim("single_with_quant",g.stream,[&]{g.quant();g.direct();});
 tim("residual_fused_with_quant",g.stream,[&]{quant2();fused();});
#ifdef PTQ_WITH_GGML
 if(prod)prod->run(f,bf);
#endif
 int nw=n<=32?4:8;
 auto co=[&](int ns){CK(launch_ptq_cooperative(g.w.p,g.q.p,g.s.p,q1.p,s1.p,f.global,g.y.p,m,n,k,ns,nw,g.stream));};
 co(1);auto ec0=errors(y0,g.output());report("coop_single_vs_direct",ec0);REQ(ec0.nrmse<1e-6);
 co(2);auto ec1=errors(y01,g.output());report("coop_residual_vs_fused",ec1);REQ(ec1.nrmse<1e-6);
 if(m>129){
  tim("coop_single_only",g.stream,[&]{co(1);});
  tim("coop_residual_only",g.stream,[&]{co(2);});
  tim("coop_single_with_quant",g.stream,[&]{g.quant();co(1);});
  tim("coop_residual_with_quant",g.stream,[&]{quant2();co(2);});
 }
 for(int split: {1,2}){
  if(split>k/128||(n>64&&split==2))continue;
  auto mmq=[&](int ns){CK(launch_ptq_fp4_mmq(g.w.p,g.q.p,g.s.p,q1.p,s1.p,f.global,g.y.p,partial.p,m,n,k,ns,split,g.stream));};
  mmq(1);auto a=g.output();auto e=errors(y0,a);report(("mmq_single_vs_direct_split"+std::to_string(split)).c_str(),e);REQ(e.nrmse<1e-5);
  mmq(2);auto b=g.output();auto e2=errors(y01,b);report(("mmq_residual_vs_fused_split"+std::to_string(split)).c_str(),e2);REQ(e2.nrmse<1e-5);
  if(m<=129){
   auto c=errors(f.oracle(x0),a),d=errors(f.oracle(x01),b);
   report(("mmq_single_CPU_split"+std::to_string(split)).c_str(),c);report(("mmq_residual_CPU_split"+std::to_string(split)).c_str(),d);
   REQ(c.nrmse<1e-5&&d.nrmse<1e-5);
  }else{
   tim(("mmq_single_only_split"+std::to_string(split)).c_str(),g.stream,[&]{mmq(1);});
   tim(("mmq_residual_only_split"+std::to_string(split)).c_str(),g.stream,[&]{mmq(2);});
   tim(("mmq_single_with_quant_split"+std::to_string(split)).c_str(),g.stream,[&]{g.quant();mmq(1);});
   tim(("mmq_residual_with_quant_split"+std::to_string(split)).c_str(),g.stream,[&]{quant2();mmq(2);});
  }
 }
 std::puts("MMQ-LIKE PASS");
}
int main(int argc,char**argv){
 try{
  REQ(argc>=4);
  int dev=0;CK(cudaGetDevice(&dev));cudaDeviceProp p;CK(cudaGetDeviceProperties(&p,dev));std::printf("DEVICE %s CC=%d.%d\n",p.name,p.major,p.minor);
#ifdef PTQ_WITH_GGML
  Ggml*prod=nullptr;if(argc>=5){std::string s=argv[4];std::wstring w(s.begin(),s.end());prod=new Ggml(w.c_str());}
#endif
  run_case(std::atoi(argv[1]),std::atoi(argv[2]),std::atoi(argv[3])
#ifdef PTQ_WITH_GGML
  ,prod
#endif
  );
 }catch(const std::exception&e){std::fprintf(stderr,"FAIL %s\n",e.what());return 1;}return 0;
}
