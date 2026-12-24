from pathlib import Path
import re,shutil
p=Path(__file__).parent;t=p/'tier-capture/src/ggml/src/ggml-cuda';q=p/'p0-capture/src/ggml/src/ggml-cuda';o=p/'combined/src/ggml/src/ggml-cuda'
def part(s,a,b):return s[s.index(a):s.index(b,s.index(a))]
def change(s,a,b):assert a in s,a[:150];return s.replace(a,b,1)
T=(t/'fattn-htrc.cuh').read_text();P=(q/'fattn-htrc.cuh').read_text();s=T
# Guard additions only: replace six signatures and initial body with P0 equivalents (all other tier selector arithmetic unchanged).
for name in ['k_ggml_htrc_score_pages_1lvl','k_ggml_htrc_topk_pages_1lvl','k_ggml_htrc_score_macro','k_ggml_htrc_topk_macro','k_ggml_htrc_score_leaves_sparse','k_ggml_htrc_topk_leaves_sparse']:
 def head(x):
  n=x.index(' '+name+'(');a=x.rfind('template <',0,n);b=x.index('    if (kh >= n_kv) return;',n)+len('    if (kh >= n_kv) return;')
  if 'if constexpr(GUARDED)' in x[b:b+100]:b=x.index('    if constexpr(GUARDED) { if(guard[kh]) return; }',b)+len('    if constexpr(GUARDED) { if(guard[kh]) return; }')
  return x[a:b]
 s=change(s,head(T),head(P))
# Keep tier staging kernels, insert P0 kernels and pair storage.
s=change(s,'struct HtrcManager {',part(P,'// P0 list storage never aliases','struct HtrcManager {')+'struct HtrcManager {')
# Add separate P0 state, independent invalidation and init; leave tier manager methods unchanged.
s=change(s,'    // Shared scratch buffers',part(P,'    // Modes: baseline 0','    // Shared scratch buffers')+'    // Shared scratch buffers')
s=change(s,'        auto env_int =',part(P,'        if (const char * m=std::getenv("LLAMA_HTRC_LOOP_MODE"','        auto env_int =')+'        auto env_int =')
s=change(s,'        invalidate();\n        for (auto it = layers.begin();','        invalidate();\n        invalidate_loop_graphs();\n        for (auto it = layers.begin();')
s=change(s,'            release_stage();\n        }\n    }','            release_stage();\n'+part(P,'            for(auto & p:loop_pairs)','    bool ensure_scratch') .rstrip()+'\n')
# Invalidate P0 graph pointers whenever verified tier changes backing/capacity. Tier itself remains unmodified.
s=change(s,'if(tier_mode||!tier_mode_file.empty()) tier_epoch.fetch_add(1,std::memory_order_acq_rel);','if(tier_mode||!tier_mode_file.empty()) tier_epoch.fetch_add(1,std::memory_order_acq_rel);\n        invalidate_loop_graphs();')
# Add P0 parameters; tier attention/staging implementation retained.
s=change(s,'int first_page,bool stage,bool capturing) {','int first_page,bool stage,HtrcLoopPair * save_pair,HtrcLoopPair * use_pair,HtrcLoopStamp meta,bool capturing) {')
# Replace only selection loop; leave tier attend() and union mark/compact/gather unchanged.
a=s.index('        for (int q = 0; q < n_q; ++q) {',s.index('        auto attend ='));b=s.index('        if(stage) {',a)
sel=part(P,'        for (int q = 0; q < n_q; ++q) {','            k_ggml_htrc_attn_splitk<D, GQA, TYPE_K, TYPE_V>')
sel=sel.replace('            float * dst_q       = reinterpret_cast<float *>(static_cast<char *>(dst->data) + static_cast<size_t>(q) * dst->nb[2]);\n','')
sel=sel.replace('save_pair ? save_pair->row_ids(q) : d_sel_pages','save_pair ? save_pair->row_ids(q) : (stage?stage_lists+size_t(q)*n_kv*max_sel:d_sel_pages)')
sel=sel.replace('save_pair ? save_pair->row_counts(q) : d_n_sel','save_pair ? save_pair->row_counts(q) : (stage?stage_n+size_t(q)*n_kv:d_n_sel)')
sel=sel.replace('d_sel_pages,d_n_sel,max_sel,n_kv,loop_stats_heads','selected_out,count_out,max_sel,n_kv,loop_stats_heads')
sel+='''            if(stage && selected!=selected_out) {
                // Only legacy eager reuse has a distinct pointer. The tier union
                // must see exactly the selected list, including its per-head count.
                CUDA_CHECK(cudaMemcpyAsync(selected_out,selected,size_t(n_kv)*max_sel*sizeof(int32_t),cudaMemcpyDeviceToDevice,st));
                CUDA_CHECK(cudaMemcpyAsync(count_out,selected_n,size_t(n_kv)*sizeof(int32_t),cudaMemcpyDeviceToDevice,st));
            }
            if(!stage) attend(q,selected,selected_n,false);
        }
'''
s=s[:a]+sel+s[b:]
# Producer arrays have exact cap_heads/cap_sel and sufficient cap_rows. They can directly feed stage union, no copy.
s=change(s,'        if(stage) {\n            CUDA_CHECK(cudaMemsetAsync(stage_map','        if(stage) {\n            const int32_t * all_ids=save_pair?save_pair->ids:stage_lists;\n            const int32_t * all_n=save_pair?save_pair->counts:stage_n;\n            CUDA_CHECK(cudaMemsetAsync(stage_map')
s=change(s,'>>>(stage_lists,stage_n,n_q,n_kv,max_sel,n_pages,stage_map);','>>>(all_ids,all_n,n_q,n_kv,max_sel,n_pages,stage_map);')
# Avoid local all_n vector shadow; keep trace semantics.
s=change(s,'std::vector<int32_t> union_n(n_kv), all_n(size_t(n_q)*n_kv);','std::vector<int32_t> union_n(n_kv), all_counts(size_t(n_q)*n_kv);')
s=change(s,'cudaMemcpyAsync(all_n.data(),stage_n,all_n.size()*sizeof(int32_t)','cudaMemcpyAsync(all_counts.data(),all_n,all_counts.size()*sizeof(int32_t)')
s=change(s,'for(int v:all_n)a+=v;','for(int v:all_counts)a+=v;')
s=change(s,'attend(q,stage_lists+size_t(q)*n_kv*max_sel,stage_n+size_t(q)*n_kv,true);','attend(q,all_ids+size_t(q)*n_kv*max_sel,all_n+size_t(q)*n_kv,true);')
s=change(s,'        return true;\n    }\n\n    bool maintain_prefill',part(P,'        if(save_pair && loop_capture_safe && loop_epoch_ready','        return true;\n    }\n\n    bool try_run')+'        return true;\n    }\n\n    bool maintain_prefill')
# Add physical-slot guard setup before dispatch; actual tier journal remains authoritative.
s=change(s,'        auto run_type = [&](auto d_tag, auto gqa_tag) -> bool {',part(P,'        HtrcLoopPair * save_pair=nullptr, * use_pair=nullptr;','        auto run_type = [&](auto d_tag, auto gqa_tag) -> bool {')+'        auto run_type = [&](auto d_tag, auto gqa_tag) -> bool {')
s=s.replace('first_page, stage, capturing);','first_page, stage, save_pair, use_pair, meta, capturing);')
assert s.count('first_page, stage, save_pair, use_pair, meta, capturing);')==4
# Persist producer and consumer stamp use only when epoch events actually ready in capture-safe mode.
s=change(s,'if(loop_mode>=1 && loop_mode<=3 && (!capturing||loop_capture_safe) && loop_epoch && role','if(loop_mode>=1 && loop_mode<=3 && (!capturing||loop_capture_safe) && (!loop_capture_safe||loop_epoch_ready) && loop_epoch && role')
# Optional lightweight trace toggling for subsequent diagnostic only. No allocations when initially trace-off.
s=change(s,'    std::string loop_mode_file;','    std::string loop_mode_file,loop_trace_file;')
s=change(s,'        if(const char * v=std::getenv("LLAMA_HTRC_LOOP_TRACE")) loop_trace=std::strcmp(v,"1")==0;','        if(const char * v=std::getenv("LLAMA_HTRC_LOOP_TRACE")) loop_trace=std::strcmp(v,"1")==0;\n        if(const char * f=std::getenv("LLAMA_HTRC_LOOP_TRACE_FILE"))loop_trace_file=f;')
s=change(s,'        if(!loop_capture_safe || loop_mode<1 || loop_mode>3) return;','''        if(!loop_capture_safe || loop_mode<1 || loop_mode>3) return;
        if(!loop_trace_file.empty()) {
            std::ifstream f(loop_trace_file);std::string v;
            if(f>>v) {const bool next=v=="1"; if(next!=loop_trace){loop_trace=next;invalidate_loop_graphs();}}
        }''')
# Existing receipt initially allocated only when trace=1; allocate on later request if needed, before capture.
s=change(s,'        if(loop_trace && loop_receipts && loop_epoch%64==1) {','''        if(loop_trace && !loop_receipts) {
            if(cudaMalloc(&loop_receipts,2*sizeof(unsigned long long))==cudaSuccess) {
                CUDA_CHECK(cudaMemsetAsync(loop_receipts,0,2*sizeof(unsigned long long),cudaStreamPerThread));
                invalidate_loop_graphs();
            } else {cudaGetLastError();loop_receipts=nullptr;}
        }
        if(loop_trace && loop_receipts && loop_epoch%8==1) {''')
# Captured receipt pointer must be null when diagnostic disabled (even after a previous trace).
s=change(s,'selected_out,count_out,loop_guard,loop_mode==1,loop_receipts);','selected_out,count_out,loop_guard,loop_mode==1,loop_trace?loop_receipts:nullptr);')
assert '<<<<<<<' not in s and s.count('if constexpr(GUARDED) { if(guard[kh]) return; }')==6
(o/'fattn-htrc.cuh').write_text(s,newline='\n')
# Wrapper additions preserving original tier wrappers.
T=(t/'fattn.cu').read_text();P=(q/'fattn.cu').read_text();s=T
s=change(s,'#include "fattn.cuh"','#include "fattn.cuh"\n#include "ggml-cuda.h"')
a=part(P,'extern "C" GGML_BACKEND_API void ggml_backend_cuda_htrc_loop_begin_eval','void ggml_cuda_flash_attn_ext') if 'void ggml_cuda_flash_attn_ext' in P[P.index('extern "C" GGML_BACKEND_API void ggml_backend_cuda_htrc_loop_begin_eval'):] else None
# only functions through the explicit loop invalidate
start=P.index('extern "C" GGML_BACKEND_API void ggml_backend_cuda_htrc_loop_begin_eval');end=P.index('\n}',P.index('void ggml_cuda_htrc_loop_invalidate',start))+2
s=change(s,'void ggml_cuda_htrc_tier_invalidate(int device) {',P[start:end]+'\n\nvoid ggml_cuda_htrc_tier_invalidate(int device) {')
(o/'fattn.cu').write_text(s,newline='\n')
# CUDA graph lifecycle: combine flags independently. VMM journal untouched; tier invalidation now also bumps P0 generation.
T=(t/'ggml-cuda.cu').read_text();P=(q/'ggml-cuda.cu').read_text();s=T
prefix=part(P,'bool ggml_cuda_htrc_loop_disable_graphs(int device);','static enum ggml_status ggml_backend_cuda_graph_compute')
s=change(s,'static enum ggml_status ggml_backend_cuda_graph_compute',prefix+'static enum ggml_status ggml_backend_cuda_graph_compute')
s=change(s,'    bool use_cuda_graph             = false;','    const uint64_t loop_generation=ggml_cuda_htrc_loop_graph_generation(cuda_ctx->device);\n    if(loop_generation) ggml_cuda_htrc_loop_wait_eval(cuda_ctx->device,cuda_ctx->stream());\n\n    bool use_cuda_graph             = false;')
s=change(s,'    if (graph->is_enabled() && !tier_prefill) {',part(P,'    bool loop_changed=false;','    // Device epoch stamps')+'    if (graph->is_enabled() && !tier_prefill && !ggml_cuda_htrc_loop_disable_graphs(cuda_ctx->device)) {')
s=change(s,'const bool properties_changed=props || ggml_cuda_htrc_consume_dirty() || tier_changed;','const bool properties_changed=props || ggml_cuda_htrc_consume_dirty() || tier_changed || loop_changed;')
s=change(s,'ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);','ggml_cuda_graph_evaluate_and_capture(cuda_ctx, cgraph, use_cuda_graph, cuda_graph_update_required, graph_key);\n    if(loop_generation)ggml_cuda_htrc_loop_finish_eval(cuda_ctx->device,cuda_ctx->stream());')
(o/'ggml-cuda.cu').write_text(s,newline='\n')
print('combined source written; no conflict markers')
