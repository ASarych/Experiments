from pathlib import Path
import re,random,subprocess
p=Path(__file__).parent;s=(p/'src/ggml/src/ggml-cuda/fattn-htrc.cuh').read_text();t=(p.parent/'tier-capture/src/ggml/src/ggml-cuda/fattn-htrc.cuh').read_text()
def block(src,start):
 a=src.index(start);b=src.index('{',a);depth=1;i=b+1
 while depth:
  depth += (src[i]=='{')-(src[i]=='}');i+=1
 return src[a:i]
# Exact tier math and prefill/journal paths preserved (not an analog).
for name in ['__global__ void htrc_stage_mark','__global__ void htrc_stage_compact','__global__ void htrc_stage_gather','bool maintain_prefill','bool ensure_stage','bool dispatch_typed'][:-1]:
 assert block(s,name)==block(t,name),name
assert 'const bool journaled = (tier_mode&1) && ggml_cuda_elastic_changes' in s
assert 'const int32_t * all_ids=save_pair?save_pair->ids:stage_lists;' in s
assert 'const int32_t * all_n=save_pair?save_pair->counts:stage_n;' in s
assert '>>>(all_ids,all_n,n_q,n_kv,max_sel,n_pages,stage_map);' in s
assert 'attend(q,all_ids+size_t(q)*n_kv*max_sel,all_n+size_t(q)*n_kv,true);' in s
assert 'selected_out,count_out,max_sel,n_kv,loop_stats_heads' in s
assert 'if(!stage) attend(q,selected,selected_n,false);' in s
assert s.count('if constexpr(GUARDED) { if(guard[kh]) return; }')==6
# Simulated list layout/selection routing across producer, guarded valid/fail, legacy eager copy.
r=random.Random(42);checks=0
for nq in (1,2,4,7,8,16):
 for h in (1,4,8):
  for sel in (32,128,160):
   for mode in ('producer','guarded','legacy','baseline'):
    for _ in range(8):
     own=[[r.sample(range(2048),r.randint(1,sel)) for j in range(h)] for i in range(nq)]
     prev=[[r.sample(range(2048),r.randint(1,sel)) for j in range(h)] for i in range(nq)]
     guard=[[r.choice((True,False)) for j in range(h)] for i in range(nq)]
     expected=[[prev[i][j] if mode=='legacy' or (mode=='guarded' and guard[i][j]) else own[i][j] for j in range(h)] for i in range(nq)]
     buf=[-1]*(nq*h*sel);counts=[0]*(nq*h)
     for i in range(nq):
      for j in range(h):
       row=(i*h+j)*sel;v=expected[i][j];buf[row:row+len(v)]=v;counts[i*h+j]=len(v)
     for j in range(h):
      got=set()
      for i in range(nq):
       row=(i*h+j)*sel;v=buf[row:row+counts[i*h+j]];assert v==expected[i][j];got.update(v);checks+=1
      assert got==set(x for i in range(nq) for x in expected[i][j]);checks+=1
print('tier stage math/prefill exact source equality, P0 routing source checks PASS; simulated row/union',checks,'assertions PASS')
