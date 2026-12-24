
from pathlib import Path
import re, sys
src=Path(sys.argv[1])
h=(src/'ggml/src/ggml-cuda/fattn-htrc.cuh').read_text()
g=(src/'src/llama-graph.cpp').read_text()
expr=re.search(r'if\((pair\.epoch==loop_epoch.*?pair\.cache_revision==revision\)\)\))\s*\{',h,re.S)
if not expr: raise SystemExit("pair condition not found")
expr=expr.group(1)
# Strip trailing ')' that closes if(), preserving nested journal condition.
if expr.count(')')>expr.count('('): expr=expr[:-1]
role=re.search(r'const int role = (il >= first.*?: 0);',g,re.S).group(1)
cpp=r'''#include <cstdint>
#include <cstddef>
#include <cassert>
#include <cstdio>
struct Tensor { void * data; void * buffer; int type; long long ne[4]; size_t nb[4]; };
struct Pair {
 uint64_t epoch; const Tensor * mask_node;
 void *mask,*key,*key_buffer,*stream;
 int kt,vt,n_q,n_kv,kv_len,D,gqa,max_sel; size_t mask_stride,krow,khead,vrow,vhead;
 bool journaled; uint64_t cache_identity,cache_revision;
};
static int checks=0;
int physical(int nphys,int first,int span,int il,int &out) {
 int r=ROLE;
 out=(r==1?il:first+il-nphys);
 return r;
}
bool match(Pair pair,Tensor *mask,Tensor *K,Tensor *V,void *st,int n_q,int kv_len,int D,int gqa,int max_sel,bool journaled,uint64_t identity,uint64_t revision,uint64_t loop_epoch) {
 return COND;
}
int main(){
 for(int il=0;il<96;++il){
   int p=0;int role=physical(64,24,16,il,p);
   assert(role==(il>=24&&il<40?1:il>=64&&il<80?2:0));
   if(role==1) assert(p==il);
   if(role==2) assert(p==24+il-64);
   ++checks;
 }
 int mem[8]{};
 Tensor m{&mem[0],&mem[2],1,{256,16,1,1},{2,512,8192,8192}};
 Tensor k{&mem[1],&mem[2],2,{256,23424,4,1},{1,272,6371328,0}};
 Tensor v{&mem[3],&mem[2],3,{256,23424,4,1},{1,144,3373056,0}};
 for(int q=1;q<=16;++q){
  Pair p{11,&m,m.data,&mem[4],k.buffer,&mem[6],k.type,v.type,q,4,23424,256,6,146,m.nb[1],k.nb[1],k.nb[2],v.nb[1],v.nb[2],true,7,12};
  auto valid=[&](Pair x){return match(x,&m,&k,&v,&mem[6],q,23424,256,6,146,true,7,12,11);};
  assert(valid(p));++checks;
  auto t=p; t.epoch=10;assert(!valid(t));++checks;
  t=p;t.mask_node=&k;assert(!valid(t));++checks;
  t=p;t.mask=&mem[5];assert(!valid(t));++checks;
  t=p;t.key=k.data;assert(!valid(t));++checks;
  t=p;t.key_buffer=&mem[5];assert(!valid(t));++checks;
  t=p;t.stream=&mem[7];assert(!valid(t));++checks;
  t=p;t.n_q=q+1;assert(!valid(t));++checks;
  t=p;t.n_kv=3;assert(!valid(t));++checks;
  t=p;t.kv_len=23423;assert(!valid(t));++checks;
  t=p;t.D=128;assert(!valid(t));++checks;
  t=p;t.gqa=4;assert(!valid(t));++checks;
  t=p;t.kt=3;assert(!valid(t));++checks;
  t=p;t.vt=2;assert(!valid(t));++checks;
  t=p;t.krow--;assert(!valid(t));++checks;
  t=p;t.khead--;assert(!valid(t));++checks;
  t=p;t.vrow--;assert(!valid(t));++checks;
  t=p;t.vhead--;assert(!valid(t));++checks;
  t=p;t.max_sel=145;assert(!valid(t));++checks;
  t=p;t.mask_stride--;assert(!valid(t));++checks;
  t=p;t.journaled=false;assert(!valid(t));++checks;
  t=p;t.cache_identity++;assert(!valid(t));++checks;
  t=p;t.cache_revision++;assert(!valid(t));++checks;
 }
 std::printf("PASS %d extracted-contract assertions (Q=1..16)\n",checks);
}
'''
cpp=cpp.replace('ROLE',role).replace('COND',expr)
Path(sys.argv[2]).write_text(cpp,encoding='utf-8')
print('generated from exact guard expression',expr)

