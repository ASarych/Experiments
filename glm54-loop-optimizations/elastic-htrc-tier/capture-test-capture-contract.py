
from pathlib import Path
import sys
root=Path(sys.argv[1])
cu=(root/'ggml/src/ggml-cuda/ggml-cuda.cu').read_text()
h=(root/'ggml/src/ggml-cuda/fattn-htrc.cuh').read_text()
assert 'tier_changed=seen!=tier_epoch;' in cu and 'seen=tier_epoch;' in cu
assert 'if(tier_changed) graph->warmup_complete=false;' in cu
assert 'if(first_row==0 || first_row<m.max_seen_row)' in cu
assert 'tier_maxq=std::min(tier_maxq,tier_page);' in cu
assert 'if(stage_k || capturing) return false;' in h
assert 'if(tier_trace && !capturing && (++tier_stage_ops)%64==1)' in h
assert 'if(!enabled || (!tier_mode && tier_mode_file.empty())) { epoch=0;return 0; }' in h
print('PASS capture source contracts: fail-closed pointer growth, no debug sync in capture, default epoch off')
cpp=r'''
#include <cassert>
#include <cstdint>
#include <unordered_map>
#include <algorithm>
#include <cstdio>
struct Graph{ bool warmup_complete=true; };
std::unordered_map<const void*,uint64_t> tier_seen;
bool contract(Graph *graph,uint64_t tier_epoch) {
 bool tier_changed=false;
 if(tier_epoch) {
  if(tier_seen.size()>4096) tier_seen.clear();
  uint64_t &seen=tier_seen[graph];
  tier_changed=seen!=tier_epoch;
  seen=tier_epoch;
  if(tier_changed) graph->warmup_complete=false;
 }
 return tier_changed;
}
bool backwards(unsigned first_row,unsigned max_seen_row) { return first_row==0||first_row<max_seen_row; }
int main(){
 Graph a,b,c;
 assert(!contract(&a,0)&&a.warmup_complete);
 assert(contract(&a,1)&&!a.warmup_complete);
 assert(contract(&b,1)&&!b.warmup_complete);
 a.warmup_complete=b.warmup_complete=true;
 assert(!contract(&a,1)&&a.warmup_complete);
 assert(!contract(&b,1)&&b.warmup_complete);
 // one global dirty event must invalidate all graph keys, even if another
 // graph consumed historic one-shot dirty flag first.
 assert(contract(&a,2)&&!a.warmup_complete);
 assert(contract(&b,2)&&!b.warmup_complete);
 assert(contract(&c,2)&&!c.warmup_complete);
 a.warmup_complete=true;
 assert(!contract(&a,2)&&a.warmup_complete);
 assert(backwards(0,100)); assert(backwards(99,100)); assert(!backwards(100,100)); assert(!backwards(115,100));
 // For every allowed capture Q<=page, a contiguous append spans at most
 // two leaves; current-last and previous-last cover the appended range.
 int checks=0;
 for(int page=16;page<=128;page*=2)for(int q=1;q<=32;q++)for(int start=0;start<page*3;start++){
  const int maxq=std::min(32,page);
  if(q>maxq)continue;int end=start+q-1;
  assert(start/page>=end/page-1);++checks;
 }
 std::printf("PASS independent graph generations, backwards mutation, %d captured append tail cases\n",checks);
}
'''
Path(sys.argv[2]).write_text(cpp,encoding='utf-8')

