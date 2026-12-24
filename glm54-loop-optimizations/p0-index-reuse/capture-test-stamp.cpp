#include <cstdint>
#include <cstddef>
struct HtrcLoopStamp {
    unsigned long long epoch=0;
    uintptr_t mask_node=0,mask=0,key=0,key_buffer=0;
    size_t mask_stride=0,krow=0,khead=0,vrow=0,vhead=0;
    int n_q=0,n_kv=0,kv_len=0,D=0,gqa=0,max_sel=0,kt=0,vt=0,phys=0;
};
bool htrc_loop_stamp_matches(const HtrcLoopStamp & prior,const HtrcLoopStamp & cur,unsigned long long epoch) {
    return epoch!=0 && prior.epoch==epoch && prior.mask_node==cur.mask_node &&
        prior.mask==cur.mask && prior.key!=cur.key && prior.key_buffer==cur.key_buffer &&
        prior.mask_stride==cur.mask_stride && prior.krow==cur.krow && prior.khead==cur.khead &&
        prior.vrow==cur.vrow && prior.vhead==cur.vhead && prior.n_q==cur.n_q &&
        prior.n_kv==cur.n_kv && prior.kv_len==cur.kv_len && prior.D==cur.D &&
        prior.gqa==cur.gqa && prior.max_sel==cur.max_sel && prior.kt==cur.kt &&
        prior.vt==cur.vt && prior.phys==cur.phys;
}

#include <cassert>
#include <cstdio>
int main(){
  unsigned long long checks=0;
  HtrcLoopStamp a{17,1,2,3,4,5,6,7,8,9,16,4,128007,128,8,128,2,3,27};
  HtrcLoopStamp b=a; b.key=13;
  auto yes=[&](const HtrcLoopStamp& x,const HtrcLoopStamp& y,unsigned long long e){assert(htrc_loop_stamp_matches(x,y,e));checks++;};
  auto no=[&](const HtrcLoopStamp& x,const HtrcLoopStamp& y,unsigned long long e){assert(!htrc_loop_stamp_matches(x,y,e));checks++;};
  for(unsigned long long e=1;e<4097;e++){
    a.epoch=e; yes(a,b,e); no(a,b,e+1); no(a,b,0); no(a,a,e);
    #define CHECK(F) {auto c=b;c.F++; no(a,c,e);}
    CHECK(mask_node); CHECK(mask); CHECK(key_buffer); CHECK(mask_stride); CHECK(krow); CHECK(khead); CHECK(vrow); CHECK(vhead);
    CHECK(n_q); CHECK(n_kv); CHECK(kv_len); CHECK(D); CHECK(gqa); CHECK(max_sel); CHECK(kt); CHECK(vt); CHECK(phys);
    #undef CHECK
  }
  printf("actual stamp contract: %llu assertions PASS\n",checks);
}
