from pathlib import Path
import subprocess
p=Path(__file__).parent
s=(p/'src/ggml/src/ggml-cuda/fattn-htrc.cuh').read_text()
a=s.index('struct HtrcLoopStamp {'); b=s.index('__global__ void htrc_loop_epoch_next',a)
code=s[a:b].replace('__device__ ','')
# Compile the actual C++ contract, not a reconstructed expression.
main=r'''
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
'''
(p/'test-stamp.cpp').write_text('#include <cstdint>\n#include <cstddef>\n'+code+main)
cp=subprocess.run(['cl','/nologo','/EHsc','/std:c++17',str(p/'test-stamp.cpp'),'/Fe:'+str(p/'test-stamp.exe'),'/Fo:'+str(p/'test-stamp.obj')],cwd=p,check=True,creationflags=0x4000)
subprocess.run([str(p/'test-stamp.exe')],cwd=p,check=True,creationflags=0x4000)
# Structural contracts: no stale pair consumption if a producer fails guard.
assert 'if(n<=0 || n>max_sel)ok=0;' in s
assert 'if(row[i]<0 || row[i]>=n_pages) atomicAnd(&ok,0);' in s
assert 'if(ok && copy)out_n[h]=n;' in s
assert s.count('if constexpr(GUARDED) { if(guard[kh]) return; }')==6
print('device list bounds, all six independent fallback selector guards: present (source checks only)')
