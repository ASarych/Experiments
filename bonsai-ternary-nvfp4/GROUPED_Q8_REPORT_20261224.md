# Bonsai Looped shared Q8_1 / grouped projection experiment (2026-12-24)
**Decision:** actual prefill already reuses the prepared D4 Q8_1 activation; small verification width N8 misses it. Existing opt-in FWHT thread override restores that path without model or DLL changes. Row-group projection fusion preserves outputs and removes launches; small local improvement only, not worth model repack/integration yet.

## Exact production provenance / actual graph eligibility
Read-only inspection of `D:\Runtime\Start-OpenCode.cmd` → `OpenCode.ps1` → `Llama-Fast.ps1`: Mode=looped, LoRA on, loop passes=2 (default launcher), DFlash2 max7, HTRC enabled, standard CUDA Graph enabled, batch512/uBatch256, PTQ1_NVFP4=0. Actual installed ggml-cuda.dll SHA256 `2ee656d7c5099dd2409a32d736ef7f6dfbbacd985417e463c8a86c472ee0d377`. Source family c45a9a0f7743702db24878a7c9d226852bc3a1ea with uncommitted runtime changes including ggml-cuda.cu; source inspection does not identify exact installed binary. CUPTI confirms actual binary behavior for constructed graphs.
Only read original GGUF **header metadata**, not weights: Looped-v3.1 has architecture qwen35_looped, K5120, FFN M17408, 64 PTQ1_0 gate and 64 up tensors, all present in signed Hadamard list; H=1024 and explicit signs. GDN qkv M10240/attn_gate M6144 also PTQ and listed. Separate OpenCode LoRA header shows F16 rank16 A/B for both gate and up, original basis. The graph builder `src/llama-graph.cpp` build_hadamard_input caches by cur+rot; build_lora_mm uses transformed input for base, primal input for A/B. Loop overlay can also apply independent pass-gated rank factors; standalone bench stresses distinct A/B branches and rank multipliers but does not recreate full loop/adapter architecture.

Source findings:
- `ggml-cuda.cu:4171–4227,4388–4421` producer/consumer alias allows all MMQ PTQ/PQ2 uses of same transformed input to share a D4 Q8_1 buffer; graph-owned address or held pool buffer. `mmq.cu:214–222` consumes it for actual matmul. This already exists: do not duplicate.
- `ggml-cuda.cu:3020–3044` separate gate/up+GLU fusion is conditional (same shapes, no hints, efficient no-stream-k tiling). LoRA branches can block the consecutive/fusable base+GLU pattern. Here both projections have adapter paths.
- `ggml-cuda.cu:6625–6667` generic shared Q8 path is GB10-specific, excludes PTQ1_0 and width <32; unrelated to useful existing FWHT producer.
- `fwht.cuh:ggml_cuda_fwht_block_threads` selects 512 threads for H1024 when transforms <=64 (N8 yields K/H*N=40). `fwht.cu:430` rejects anything but 256 for fused D4 preparation; thus N8 fallback runs sign multiply + FWHT512 + a Q8_1 quant per MMQ. Existing `GGML_CUDA_FWHT_NT=256` selects 256 and reuses the optimized producer, proven in actual binary.

## Implemented missing grouping / validation contract
`grouped_q8_probe.cpp` constructs a graph with exact dimensions, separate synthetic immutable PTQ row weights, signed normalized Hadamard with cache/shared input, F16 rank16 adapters with independent A/B reading original x, rank gate & scaling, final SwiGLU. No model weights loaded. Baseline two base MMQs. Opt-in joined arm uploads identical PTQ rows into one 2M-row tensor once, invokes one MMQ and uses exact non-owning stride/offset output views for independent LoRA additions. No copying in timed graph with LoRA. New graph lifetimes and data are held in the ggml context through compute and buffer destruction. Adapter paths, signs, independent multipliers and SwiGLU preserved. Fused grouping requires matching input pointer, K, quant/dtype and transform/precision, immutable weights/no aliases, compatible output consumers, and no identifier-specific weight scale other than per-block stored scale. This standalone fixture is not a model loader or full runtime integration. A future model implementation must maintain original tensor names/LoRA mapping and precision, group weights directly into one buffer at loading, avoid keeping old/new copies; risk not justified by current perf. No persistent repacked checkpoint.

The actual CUDA backend DLL was loaded via ggml exported API. Warm graph timings use 20 replays, one activity capture per arm (zero dropped). Graph path independently verified at N8 via CUPTI runtime API: exactly one cudaGraphLaunch per selected replay. After warming/timing, replaced input contents at same tensor address, replayed graph, verified outputs changed and compared with separate arm; no stale Q8 across operations. For other widths first revision did not count runtime API, so actual graph launch verified explicitly only on targeted N8 A/B. The final source adds trace-only runtime count + FNV64 digest, otherwise graph unchanged (first executable replaced, first logs retained). Final exe SHA256 `923f3c6e9762c82bef2b55c993f3f4fa41601dec8258f07c557549beefbec941`. CUDA 13.2.86. GPU after testing 13579 MiB free, 0% utilization.

## Actual pair graph results, initial sweep (synthetic, NOT full model E2E)
M is per projection; K5120 each; time microseconds, complete pair graph including rank16 adapters/gating/GLU, no weight preparation, no attention/KV/DFlash execution.
|M|N|Separate wall|Joined wall|Separate→joined launch count|Explicit Q8 kernels|FWHT path|
|--:|--:|--:|--:|--:|--:|--|
|512|8|51.420|46.595|19→16|2→1|separate FWHT512|
|17408|8|159.705|156.055|17→15|2→1|separate FWHT512|
|17408|32|199.555|200.300|24→23|0→0|fused FWHT→D4 Q8 shared|
|17408|256|992.955|994.015|24→23|0→0|fused FWHT→D4 Q8 shared|

N8 full M grouping reduces ~2.3% latency; tiny M gate benefits from saved stream-K fixup (one fewer) and 10.4% speedup, not representative actual M. N32/256 zero quant duplication already, grouping removes one main kernel only and provides no net gain. Fewer launches do not imply equal cost or speed; output tile count doubles, both base GEMMs still compute same work and have same total weight traffic. First small gate NRMSE vs separate ≤1.51e-7 due to different Stream-K sum order; all three real M sizes **bitwise identical** on both original and changed inputs.

## One targeted N8 A/B: restore existing shared producer and optionally group
|Mode|Graph wall µs|Total kernels|Explicit Q8|MMQ main|graphLaunch|
|--|--:|--:|--:|--:|--:|
|stock separate (FWHT_NT unset)|155.210|17|2|2|1|
|stock joined|150.765|15|1|1|1|
|FWHT_NT=256 separate|150.715|14|0|2|1|
|FWHT_NT=256 joined|146.305|13|0|1|1|

Default actual signed FWHT kernel is 512 threads in this graph. Override trace instead reports `fwht_quantize_mmq_d4_block<1024,256,float,true,false>`, one fused producer and no per-projection Q8 launches. All four arms share original output FNV64 c21ef8710e9c477b and changed-input digest a56746429b5ed683; direct separate-vs-joined full comparison zero bitdiff at each setting. Hash is cross-process determinism evidence, not cryptographic proof against collisions. 2.9% wall reduction for reuse alone, 5.74% for reuse+group against separate stock, small synthetic **paired subgraph** gain only. Raw traces contain main timings; no full-model tokens/s claim. Extracted LoRA/DFlash/HTRC settings identify target, no model launch or real speculative acceptance quality measured. Global 256 override may regress N1 or other FWHT/MMVQ cases, so do not set it globally in D:/Runtime on micro-results.

## Narrow candidate opt-in
`fwht-small-mmq-optin.patch` targets unchanged upstream fwht.cu at c45a9a0 family and passed `git apply --check` against local source (not applied or compiled). It is a minimal **candidate** flag `GGML_CUDA_FWHT_MMQ_SMALL=1` which permits existing 256-thread producer just for H1024,K5120,N2..8, non-GLU, preferred512, leaving normal FWHT/MMVQ unaffected. Unlike global diagnostic override, this would target validated small MMQ range; no claim patch binary itself tested. Hardware-tested behavior is the existing global environment override for actual DLL at N8. Use it only in isolated test process. Future runtime trial can verify N1/8/full tokens/s with exact LoRA/looped/DFlash/HTRC, then decide whether compile a narrow patch. No production modifications now; no duplicated generic shared-Q8 implementation.

## Reproduction
`build_grouped_q8_probe.cmd` using CUDA_HOME/VSROOT/GGML_INCLUDE, then `grouped_q8_probe.exe "<DLL dir>" 17408 8 1 1` with GGML_CUDA_PTQ1_NVFP4=0. Repeat at N32/256 if needed; `run_grouped_q8_ab.cmd` demonstrates default/256 override, setlocal scope only, run on idle GPU. Raw logs stored in grouped-q8-logs-20261224.
