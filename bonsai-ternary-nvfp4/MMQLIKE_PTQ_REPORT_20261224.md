# MMQ-like packed PTQ1_0 → FP4 residual experiment (2026-12-24)
**Decision: not a production candidate.** Actual RTX 5070 Ti SM120a, CUDA 13.2.86. No model or production modifications. Baseline actual `D:\Runtime\internal\llama\ggml-cuda.dll` SHA256 `2ee656d7c5099dd2409a32d736ef7f6dfbbacd985417e463c8a86c472ee0d377`, GGML_CUDA_PTQ1_NVFP4=0. Executable SHA256 `d20116dbf0069c2e4cbe346628efce487cb9ac50bea6e99e609cef2e896daf20`. Base `612dda33216b11b74736f2c1fd49e3a5a21bdedc`.

## Algorithm
The preceding dispatch report established that production uses PTQ1_0×Q8_1 MMQ with 128 output rows, K256, eight warps, shared SWAR unpack, A fragment reuse, and balanced stream-K. The new independent FP4 architecture adopts I128,K256,J8/32/64, 256 threads, branch-free four-byte base-3 SWAR directly into bank-swizzled packed FP4 shared words. Activation FP4 words/scales are shared; each warp reuses its loaded A registers across J/8 N subtiles and both residual slices. No global expanded W. Original FP16 W scale multiplies FP32 block accumulator, not approximated by UE4M3, and accumulation remains FP32. An opt-in fixed balanced split-K=2 gives 80 CTAs for a 40-CTA matrix tile grid; two bounded partial FP32 buffers and explicit reduction are timed. This is fixed split-K, not the full production stream-K scheduler. No production files changed.

## Correctness
CPU test passed 81 digit patterns, 160000 SWAR fragments, swizzle banks, odd/even split coverage. Actual nvcc/ptxas SM120a compiled six variants plus explicit reduction, 40–96 registers, 23.7–38.9 KB static shared, zero spills in the new variants. Tail gate M129,N9,K384: both GPU packed slices/scales exactly equal independent CPU; split1 output bitwise equal previous direct/reference kernels; full independent CPU NRMSE residual 1.56e-8 (split1), 2.62e-8 (split2), single exact; split2 expected FP32 summation order differs. All five large shapes passed, including non-power-of-two FP16 weight scales; split1 bitwise identical to old FP4; split2 residual error vs prior FP4 ≤1.01e-7 NRMSE.
Synthetic matrix-output NRMSE vs original BF16 ~9.60–9.63% single FP4, 0.908–0.915% residual, 0.560–0.566% actual production PTQ1_0×Q8_1. These are synthetic matrix errors, NOT model accuracy. Input slices synthetic activation NRMSE ~9.60% single/~0.875% residual. Original ternary W is exact; no claim of lossless FP4 activation.

## Measured full wall time (microseconds, packed weights resident, activation packing + compute + split reduction included)
M=K=5120; same executable, same synthetic activation/weights per run, prior direct/coop and actual ggml graph. Non-split1/split2 shown explicitly; N128/N512 use fixed J64 and split1 only. GPU-only timings/quantization/transfer included in raw logs; timings are wall mean of timed launch loops (not full model or PCIe weight transfer).

|N|prod PTQ|prior coop single|prior coop residual|MMQ single split1|MMQ single split2|MMQ residual split1|MMQ residual split2|
|--:|--:|--:|--:|--:|--:|--:|--:|
|8|23.21|56.71|67.54|62.97|49.32|72.83|55.18|
|32|28.29|63.04|73.34|90.75|66.00|120.31|83.21|
|64|36.98|94.78|147.82|128.77|89.22|201.70|131.61|
|128|55.60|136.83|202.65|162.36|—|240.81|—|
|512|183.57|457.08|679.11|459.64|—|630.98|—|

Best new residual vs prior coop is 1.22x (N8), 0.88x (N32), 1.12x (N64), 0.84x (N128), 1.08x (N512). It is still 2.38–4.33x slower than production and lower numerical quality. No high-N crossover. Fixed split2 allocates 2*M*N*4 B (1.31 MB N32), reduction timing included. At N32 residual quant-only 6.385us GPU; the new split1 kernel-only 113.072us, split2 kernel+fixup 76.516us. At N512 residual quant 39.374us vs new complete wall 630.98us: packing is not the dominant gap.

## Matched Nsight Compute N32 residual main
One new split1 capture, grid40, block256, uncontrolled caches/clocks same as prior comparison; not an end-to-end timer. Raw log included.
|Path|main GPU us|dynamic instructions|L2 traffic MB|active warps %|
|--|--:|--:|--:|--:|
|old cooperative residual|65.760|26.246 M|32.486|38.11|
|new MMQ residual split1|111.968|13.852 M|18.135|16.66|
|actual prod MMQ main|19.296|6.575 M|15.478|16.65|

Instruction work and L2 traffic fell by ~47% and ~44% respectively vs cooperative, but latency rose because large M tiles produce only 40 CTAs across 70 SM and reuse trades parallelism for work reduction. Split2 partly corrects underfill (80 CTAs), but adds partial-write/read/fixup overhead. Even comparing residual single main vs production main, new performs 2.11x dynamic instructions, 1.17x L2 bytes, 5.8x elapsed; equal measured active-warps percentage isn't evidence of equal latency hiding. DRAM counters n/a. Residual requires twice FP4 MMA and separately loaded B scale/fragment; plus FP16 W postscaling per block. More significantly, production already does native INT8 MMA with low unpack instruction count, effective scheduling and better activation quality. The observed N32 raw counters do not identify exact cycle-by-cycle cause; no counter data should be invented. The data reject the current MMQ-like residual design, despite improving decode traffic and dynamic instruction count. Full model tests not justified. Next research only if a new representation or genuinely fused exact arithmetic reduces the measured cost while meeting Q8_1 error; no more minor retuning.

## Reproduction
Run `python test_mmqlike_layout.py`, `build_mmqlike_bench.cmd`, then `ptq_mmqlike_bench.exe 129 9 384` and `ptq_mmqlike_bench.exe 5120 N 5120 <actual DLL directory>`. See source for fixed splits and GPU gate. All raw outputs in `mmqlike-logs-20261224/`. GPU after completion: 13616, 4 (MiB free, utilization %). 
