# Blackwell SM120 optimization research

Target: RTX 5070 Ti 16 GB, Windows 11, CUDA 13.x; HTRC attention, Bonsai decode/prefill, H3 diffusion. Status: research backlog, no local GPU measurements yet. Source: [GPU_NOTES](https://github.com/sokrypton/colabfold-agents/blob/main/GPU_NOTES.md), inspected blob 06ed92d4bb3e660e6b5066ebae207f631acb823e. Source PR links below; PR implementations not independently audited. Do not transfer speedups as predictions.

## P0 — direct SM120 evidence

| ID | Hypothesis and experiment | Upstream evidence |
|---|---|---|
| BW01 | Compare legacy E4M3 FP8 FP32 MMA with unity-scale MXFP8 block-scale MMA (kind::mxf8f6f4.block_scale.scale_vec::1X, scale 0x7F7F). Identical input bytes, same FP32 accumulator and tile, no requantization. Compare cuBLASLt, BF16 and NVFP4 separately. Inspect SASS and throughput. | [728](https://github.com/sokrypton/colabfold-cuda/pull/728): 491 vs 972 TF/s on 5090, 496/496 mixed-K cases exact |
| BW02 | Build sm_120 and sm_120a variants; guard architecture-specific code with __CUDA_ARCH_FEAT_SM120_ALL / SM121_ALL; test portable fallback and TU-local launch-bounds probe via cudaFuncGetAttributes, not hardware CC alone. | [693](https://github.com/sokrypton/colabfold-cuda/pull/693), [749](https://github.com/sokrypton/colabfold-cuda/pull/749) |
| BW03 | Attention tile sweep BQ=64/128, BK=32/48/64, 128/256 threads; target two resident CTAs without spills. Reference BQ128 BK48, 256 threads, 119–128 registers, 49152 B dynamic shared memory. Query actual device limits and occupancy. | [692](https://github.com/sokrypton/colabfold-cuda/pull/692): 3.46% whole-job reduction on 5090; [70-SM check](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8124221567): 1.6–4.2% on PRO 4000 |
| BW04 | Fuse AdaLN -> MXFP8 activation packing, compare against FP16 intermediate + quantization. Also test RMSNorm -> MXFP8 for LLM and NVFP4 variants as new hypotheses. Preserve scale semantics and rounding. | [745](https://github.com/sokrypton/colabfold-cuda/pull/745): 1.6–3.1% reduction on PRO 6000 |
| BW05 | Fuse producer/packing into one zero-scratch pass; reproduce C=256 triIn pattern only where equivalent; measure bytes and launches saved. | [730](https://github.com/sokrypton/colabfold-cuda/pull/730): 1.9–2.1% trunk reduction on PRO 6000 |
| BW06 | Native multi-CTA TMA FP16->FP32 GEMM versus cuBLASLt; sweep M and tile size. Do not assume large-GPU win: upstream explicitly gates at >=150 SM; 70-SM target unvalidated. | [749](https://github.com/sokrypton/colabfold-cuda/pull/749): 4–13% reduction on large cards; small-row mixed path can regress |
| BW07 | Wave-aware tile selection: use actual SM count, CTA count, residency and tail utilization; compare 64x128,128x128 and other legal tiles around wave boundaries. | [selector](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8122999135) |

## P1 — correctness and runtime prerequisites

- BW08: CUDA Graph capture: preinitialize persistent scratch and carveouts outside capture; test cold/warm capture, replay, shape changes and concurrent streams. [745](https://github.com/sokrypton/colabfold-cuda/pull/745), [749](https://github.com/sokrypton/colabfold-cuda/pull/749).
- BW09: cached MXFP8 nonfinite values: preserve E4M3 NaN and UE8M0 invalid scale instead of silently saturating; test cache hit after reset, NaN/Inf, invalidation and fallback. [730](https://github.com/sokrypton/colabfold-cuda/pull/730).
- BW10: bitwise FP16 nonfinite detection before fmaxf under fast math; test both halves, +/-Inf, NaN, subnormals. [745](https://github.com/sokrypton/colabfold-cuda/pull/745).
- BW11: FP16 PV overflow detection and FP32 retry, query isolation, masked keys and extreme scores. Evidence is Ampere, not SM120. [check](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8123769923).
- BW12: fast-math FP32->FP64 subnormal loss; compare explicit cvt.f64.f32 with compiler cast, inspect SASS. Relevant only for exact reference reductions. [709](https://github.com/sokrypton/colabfold-cuda/pull/709).
- BW13: fail closed when a producer omitted fallback storage; reject job rather than reading uninitialized data or killing persistent service. [745](https://github.com/sokrypton/colabfold-cuda/pull/745).
- BW14: resolve optional driver/TMA entry points dynamically; upstream Linux libcuda.so linkage issue is not directly a Windows issue. Test missing entry point and compatible driver. [728](https://github.com/sokrypton/colabfold-cuda/pull/728).
- BW15: CUDA 12.8 local using aliases in global kernel template launch can break generated stubs; test supported toolkit builds. [fix](https://github.com/sokrypton/colabfold-cuda/commit/5f9fe523a82134a3891ce1aa3c7ed4bbbc4416b4).

## P2 — cross-architecture hypotheses, not demonstrated on RTX 5070 Ti

- BW16: softmax exp2 overlap: compare scalar MUFU against mixed polynomial FFMA and MUFU schedules (0/8,1/8,2/8,4/8); measure approximation error and SASS. B200 source reports 4.34/4.97/5.40 Tval/s for 0/8,1/8,2/8; packed FP16 exp2 lowered to two scalar instructions and regressed. [B200 sweep](https://github.com/sokrypton/colabfold-agents/issues/8#issuecomment-8138224129).
- BW17: hybrid attention Q/K BF16, V low-bit, versus fully low-bit; preserve softmax stability. Ampere evidence [381](https://github.com/sokrypton/colabfold-cuda/pull/381), [FASTER](https://github.com/sokrypton/colabfold-cuda/blob/e6fc146c/FASTER.md#L520).
- BW18: register-fused INT8 boundaries versus standalone quantization; fewer barriers and chunk launches; test register pressure and spills. Ampere/Ada [599](https://github.com/sokrypton/colabfold-cuda/pull/599), [705](https://github.com/sokrypton/colabfold-cuda/pull/705).
- BW19: L2-aware chunking and cache residency; query actual L2 rather than copying other GPU constants. Sweep working sets below/around/above L2; cold and warm cache.
- BW20: early noisy diffusion token merging and low-bit attention bias, separate approximate experiments for H3; source lead [agent discussion](https://github.com/sokrypton/colabfold-agents/issues/1), specific implementation not verified in this pass. Keep exact baseline and evaluate temporal artifacts.
- BW21: overlap softmax and MMA via unrolling and scheduling, early vs late programmatic dependent launch where supported. Hopper evidence is not directly portable (WGMMA differs from SM120 MMA). [683](https://github.com/sokrypton/colabfold-cuda/pull/683), [652](https://github.com/sokrypton/colabfold-cuda/pull/652).

## Reproducible benchmark contract

1. Record repository SHA, kernel SHA, GPU name/SM count/L2/shared-memory limits, driver/toolkit, clocks, power, compiler flags, SASS, registers and spills. Build native sm_120a and portable fallback.
2. GEMM: M=1,8,32,64,128,256,512,1024,2048,4096; N/K=1024,4096,5120,8192 where memory permits; include actual model shapes. Attention: head dimensions 64/128/256, heads 8/16/32/56, lengths 2K/8K/32K/128K/256K where feasible; causal and noncausal, prefill and decode separately. Record skipped OOM cases, do not silently shrink workloads.
3. Use fixed seeded inputs, same layouts, CUDA events, 20 warmups and >=100 measured iterations (or >=10 for long workloads), interleaved A/B runs, median/p95, repeated processes. Measure cold and warm separately; report kernel-only and end-to-end including packing, transfer and launch overhead. Profile occupancy, tensor pipe, DRAM/L2 bytes, achieved bandwidth, stalls and power.
4. Correctness: compare FP32 reference and existing production baseline; exact-path claims require bitwise equality to equivalent arithmetic baseline, report ULP and max/RMS error otherwise. Test tails, strides, masks, nonfinite, overflow, cache reuse and graph replay. Never compare different precision/algorithm as exact equivalent.
5. Application validation: Bonsai tokens/s, TTFT, logits and fixed-seed generation; HTRC exact attention reference and long-context tests; H3 fixed seeds and scheduler, 5/10s 320p/480p clips, latent error and temporal/visual quality. Approximate paths default off until quality accepted.
6. Suggested promotion gate: no correctness regression for exact path, >=3% reproducible end-to-end improvement on relevant workload or material VRAM savings; approximate quality thresholds must be agreed before promotion. Negative results retained.
7. Result schema: experiment_id, status, source_ref, baseline_sha, candidate_sha, gpu, toolkit, shape, dtype, mode, seed, median_ms, p95_ms, peak_vram_bytes, max_error, rms_error, exact_match, notes. Status initially NOT_RUN for all 21.

Execution order: BW02/08/09/10 safety prerequisites; BW01 microbench first performance test; BW03/07 attention; BW04/05 fusion; BW06 TMA; then P2. No production integration or GPU execution in this publication.
