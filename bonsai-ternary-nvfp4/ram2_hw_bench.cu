// SPDX-License-Identifier: MIT
// Transient host-RAM MMA-native ternary packing benchmark.
#define main original_hw_bench_main
#include "hw_bench.cu"
#undef main
extern "C" cudaError_t launch_ptq_residual(const Block*,const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,float,float*,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_ptq_cooperative(const Block*,const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,float,float*,int,int,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_ptq_fp4_mmq(const Block*,const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,float,float*,float*,int,int,int,int,int,cudaStream_t);
extern "C" cudaError_t launch_ptq_fp4_ram2(const uint32_t*,const uint16_t*,const uint8_t*,const uint8_t*,const uint8_t*,const uint8_t*,float,float*,float*,int,int,int,int,int,cudaStream_t);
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
// Layout [K block][16-row warp tile][K half][register pair][lane].
struct RamPacked {std::vector<uint32_t> w;std::vector<uint16_t> d;};
static RamPacked repack(const Fixture&f){
 int mt=(f.m-1)/16+1,nb=f.k/128;
 RamPacked z;z.w.resize(size_t(mt)*nb*128);z.d.resize(size_t(mt)*nb*16);
 auto word=[&](int r,int kb,int i){uint32_t u=0;if(r>=f.m)return u;const Block&b=f.w[size_t(r)*nb+kb];for(int j=0;j<8;j++){int t=reftrit(b,i+j);REQ(t>=-1&&t<=1);u|=uint32_t(t<0?3:t>0?1:0)<<(2*j);}return u;};
 for(int kb=0;kb<nb;kb++)for(int tile=0;tile<mt;tile++){
  size_t base=(size_t(kb)*mt+tile);
  for(int row=0;row<16;row++)if(tile*16+row<f.m) {const Block&b=f.w[size_t(tile*16+row)*nb+kb];uint16_t d;memcpy(&d,&b.d,2);z.d[base*16+row]=d;}
  for(int h=0;h<2;h++)for(int lane=0;lane<32;lane++){
   int g=lane/4,t=lane%4,r=tile*16+g,i=h*64+t*8;
   size_t a=base*128+h*64+lane;
   z.w[a]=word(r,kb,i)|(word(r+8,kb,i)<<16);
   z.w[a+32]=word(r,kb,i+32)|(word(r+8,kb,i+32)<<16);
  }
 }
 return z;
}
static void validate_ram(const Fixture&f,const RamPacked&z){
 int mt=(f.m-1)/16+1,nb=f.k/128;
 // Independent traversal reverses layout and compares each trit + scale.
 for(int kb=0;kb<nb;kb++)for(int r=0;r<f.m;r++){
  auto&b=f.w[size_t(r)*nb+kb];uint16_t d;memcpy(&d,&b.d,2);size_t base=(size_t(kb)*mt+r/16);REQ(z.d[base*16+r%16]==d);
  for(int i=0;i<128;i++){int h=i/64,v=(i%64)/8,lane=(r%8)*4+v%4;unsigned u=z.w[base*128+h*64+(v>=4?32:0)+lane];unsigned q=(u>>((r%16>=8?16:0)+2*(i%8)))&3u;REQ(q!=2&&((q==3)?-1:(q==1)?1:0)==reftrit(b,i));}
 }
}
static void run_case(int m,int n,int k
#ifdef PTQ_WITH_GGML
,Ggml*prod
#endif
){
 std::printf("RAM2 M=%d N=%d K=%d synthetic arbitrary FP16 scales\n",m,n,k);
 Fixture f(m,n,k,true);irregular(f);
 auto t0=clk::now();auto ram=repack(f);auto t1=clk::now();validate_ram(f,ram);auto tv=clk::now();
 Dev<uint32_t> rw(ram.w.size());Dev<uint16_t> rd(ram.d.size());
 auto t2=clk::now();rw.set(ram.w);rd.set(ram.d);auto t3=clk::now();
 std::printf("RAM_PACK input_bytes=%zu packed_bytes=%zu cpu_repack_ms=%.3f validate_ms=%.3f H2D_ms=%.3f\n",f.w.size()*sizeof(Block),ram.w.size()*4+ram.d.size()*2,std::chrono::duration<double,std::milli>(t1-t0).count(),std::chrono::duration<double,std::milli>(tv-t1).count(),std::chrono::duration<double,std::milli>(t3-t2).count());
 Gpu g(f);Dev<float> partial(size_t(m)*n*2);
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
#ifdef PTQ_WITH_GGML
 if(prod)prod->run(f,bf);
#endif
 for(int split: {1,2}){
  if(split>k/128||(n>64&&split==2))continue;
  auto mmq=[&](int ns){CK(launch_ptq_fp4_mmq(g.w.p,g.q.p,g.s.p,q1.p,s1.p,f.global,g.y.p,partial.p,m,n,k,ns,split,g.stream));};
  auto ram2=[&](int ns){CK(launch_ptq_fp4_ram2(rw.p,rd.p,g.q.p,g.s.p,q1.p,s1.p,f.global,g.y.p,partial.p,m,n,k,ns,split,g.stream));};
  mmq(1);auto a=g.output();auto e=errors(y0,a);report(("mmq_single_vs_direct_split"+std::to_string(split)).c_str(),e);REQ(e.nrmse<1e-5);
  mmq(2);auto b=g.output();auto e2=errors(y01,b);report(("mmq_residual_vs_fused_split"+std::to_string(split)).c_str(),e2);REQ(e2.nrmse<1e-5);
  ram2(1);auto c0=g.output();auto e3=errors(a,c0);report(("ram2_single_vs_mmq_split"+std::to_string(split)).c_str(),e3);REQ(e3.bitdiff==0);
  ram2(2);auto c1=g.output();auto e4=errors(b,c1);report(("ram2_residual_vs_mmq_split"+std::to_string(split)).c_str(),e4);REQ(e4.bitdiff==0);
  if(m<=129){
   auto c=errors(f.oracle(x0),a),d=errors(f.oracle(x01),b);
   report(("mmq_single_CPU_split"+std::to_string(split)).c_str(),c);report(("mmq_residual_CPU_split"+std::to_string(split)).c_str(),d);
   REQ(c.nrmse<1e-5&&d.nrmse<1e-5);
  }else{
   tim(("ram2_single_only_split"+std::to_string(split)).c_str(),g.stream,[&]{ram2(1);});
   tim(("ram2_residual_only_split"+std::to_string(split)).c_str(),g.stream,[&]{ram2(2);});
   tim(("ram2_single_with_quant_split"+std::to_string(split)).c_str(),g.stream,[&]{g.quant();ram2(1);});
   tim(("ram2_residual_with_quant_split"+std::to_string(split)).c_str(),g.stream,[&]{quant2();ram2(2);});
   tim(("mmq_single_only_split"+std::to_string(split)).c_str(),g.stream,[&]{mmq(1);});
   tim(("mmq_residual_only_split"+std::to_string(split)).c_str(),g.stream,[&]{mmq(2);});
   tim(("mmq_single_with_quant_split"+std::to_string(split)).c_str(),g.stream,[&]{g.quant();mmq(1);});
   tim(("mmq_residual_with_quant_split"+std::to_string(split)).c_str(),g.stream,[&]{quant2();mmq(2);});
  }
 }
 std::puts("RAM2 PASS");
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
