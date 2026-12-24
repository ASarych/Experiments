# Capture-safe tier candidate (CPU-compiled, not runtime validated)

Apply `tier-capture-safe.patch` **after** `tier-eager.patch`. Exact stage-source and resulting hashes: `capture-source-hashes.json`. This is an experimental second implementation, not acceptance for production. No GPU/model launch after the owner's stop command.

## Independent flags

- `LLAMA_HTRC_ELASTIC_OPT=baseline|journal|stage|both` (default baseline), optional mode file `LLAMA_HTRC_ELASTIC_OPT_FILE` for idle-between-requests hot switching.
- `LLAMA_HTRC_ELASTIC_CAPTURE_SAFE=1` explicitly enables this candidate's CUDA graph support; unset/0 means disabled. Without this flag, eager diagnostics require `GGML_CUDA_DISABLE_GRAPHS=1` as before.
- `LLAMA_HTRC_ELASTIC_OPT_TRACE=1` separately enables receipts; unset/0 disables. No trace allocation, D2H copy, synchronization, or VMM-mapping traversal in baseline without trace. Staging traverses backing metadata only because it must determine whether any host tier exists. Trace never synchronizes/copies during capture. This is not a profiling-throughput flag and should be OFF for speed tests.
- The P0 cross-pass index-reuse implementation remains **separate**; this patch concerns elastic dirty-journal and Q-row exact-page union staging only. Do not combine without independent validation.

## CUDA graph lifetime changes

1. A separate per-device tier generation and per-CUDA-graph-instance seen generation replace reliance on one global dirty flag consumed by a single split. On mode change, VMM mapping/storage/box/scratch changes, buffer release, clear, or any backwards mutation, every affected cached graph loses warmed status and performs eager refresh/recapture before replay. Even an incompatible/eager graph loses old warm status. The generation table lives in CUDA host TU, not shared graph struct ABI.
2. Stage scratch is initially bounded (<=64MiB K/V, fixed per profile, map capacity at least8192 pages). It is never resized/freed merely because another shape arrives while cached graphs might hold old pointers; incompatible or unallocated capture falls back to direct raw reads. Buffer release invalidates generation. Captured stage mark/compact/gather and attention consume fresh device-generated selected lists per replay; no host list reuse.
3. Journal prefill attention splits remain eager so incremental GPU summaries are built as actual raw rows arrive. Other splits may capture. A captured decode append may span at most one page of rows (Q<=min(max_q,page_size)), so existing current/previous-leaf tail update covers it. Wider rows/dirty remap/rollback outside the tail take eager journal refresh. Any backwards write conservatively bumps generation. Exact causal mask and independent K/V remain.
4. Extend dirty history to4096 entries so a captured tail series does not silently overflow the original64-entry ring before the next eager journal refresh; ordinary single-slot padded-KV decode recaptures on shape growth. Identity mismatch/overflow/clear still forces full rebuild. Layer allocations and scratch changes invalidate generation to preclude stale pointer replay.
5. This design is a source/compile candidate: no claim of measured graph safety until actual DFlash Q1..16, rollback, mode-switch/shape/mapping replay, long-context quality and output parity pass on GPU. P0 captured cross-pass lists additionally need a **device logical-epoch stamp** and guarded independent selection if the producer skipped/fell back; that is not provided by this tier-only patch.

## Verified without GPU

- CUDA fattn.cu + ggml-cuda.cu compiled, previously verified llama-kv-cache.cpp object reused; both modified DLLs linked. Last hardening rebuild only graph glue, then link.
- Expanded real journal and partial-leaf append/rollback/shrink CPU tests PASS; independent graph generations/backwards mutation and 22,272 captured append-tail cases PASS. Static source checks pass for fallback on scratch resize, default generation OFF and no debug sync inside capture.
- PE export ABI name-set parity: ggml-cuda prod10/candidate10, llama prod306/candidate306, missing0. Candidate preserves exact Dec22 production server-impl/common/exe bytes. This is not runtime ABI execution; closest coherent ws40 unrelated cubins still differ, as already documented. Actual pinned baseline must be measured independently.
- See `capture-binary-provenance.json`, `capture-cpu-result.txt`, `capture-test-capture-contract.py`, `capture-test-journal.cpp`.

