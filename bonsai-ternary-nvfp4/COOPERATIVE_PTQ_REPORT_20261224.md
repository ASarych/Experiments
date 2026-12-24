# Cooperative PTQ shared-tile decode and fused FP4 MMA — 2026-12-24

**Decision:** the cooperative architecture materially accelerates the old
experimental kernels by 5.6–9.8x without changing their arithmetic.
It is a genuine improvement, but remains 2.2–4.0x slower than the existing
Bonsai PTQ1_0/Q8_1 backend on these shapes. Keep opt-in research only.

## Architecture and scope

Base: `07dc30ba302967b9f3e21221b4978553e3a65ad9`.
The previous [two-slice experiment](RESIDUAL_FP4_REPORT_20261224.md)
unpacked the same original ternary weight fragment once for the two
activation slices, but still duplicated decode in each independent
one-warp N tile.

The new `ptq_cooperative_sm120.cu` changes the CTA topology:
- 2, 4 or 8 warps compute a shared 16-row weight tile and respectively
  16, 32 or 64 token columns. The 28-byte PTQ blocks remain compressed
  in global memory. No pre-expanded global W or extra lossy weights.
- Each CTA uses two compressed K128 shared buffers. The next compressed
  tile is staged with 4-byte `cp.async.ca.shared.global` while the
  current tile is decoded/calculated. Input pointer alignment is checked.
- Each encoded base-3 byte is unpacked once per CTA, producing a
  temporary shared packed-digit representation. A second cooperative
  step constructs a lane-major shared A-register tile. All token warps
  reuse it, and the two-slice path reuses it for both MMAs.
- Original FP16 weight block multiplier applied per K128 as before;
  FP32 fragment accumulation and final scale unchanged.
- 3,648 bytes shared per CTA, 55–56 registers/thread, zero stack or
  spills across all six compiled 2/4/8-warp × single/residual variants.
  Earlier direct/residual: 79/72 registers and 32-byte stack.
- Explicit CTA barriers separate decode, fragment packing, consumption
  and buffer reuse. The asynchronous load is overlapped; the current
  shared decode and MMA phases are not fully warp-specialized.

No production integration. The launcher is separate and opt-in.
Benchmarks use explicit warp widths, not the convenience default selector.
The best measured widths were NW4 for N8/N32 and NW8 for N64; other widths
outside these tested shapes are not established.

## Gates and hardware evidence

CPU test passed all 256 byte values, 16,000 independent fragment
checks, three work-distribution widths and exact coverage of all
2,048 elements in the 16x128 W tile.

All six kernels compiled with CUDA 13.2.86/MSVC 18.10.0, sm_120a.
Real SASS from the cooperative kernel confirms async global-to-shared
loads, dependency barriers, and FP4 tensor-core instructions:
```
LDGSTS.E
LDGDEPBAR
DEPBAR.LE SB0, 0x0
BAR.SYNC.DEFER_BLOCKING
OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X
```
Executable SHA256 `3553b48f591ac4cc9c70b2eec5e8e4b4a1867c64f55c35995573168741b3e2e0`.
Actual production ggml-cuda DLL SHA256
`2ee656d7c5099dd2409a32d736ef7f6dfbbacd985417e463c8a86c472ee0d377` (same verified installed backend).
RTX 5070 Ti, CC12.0. Before first run 13,596 MiB free/0%;
after completed tests 13,770 MiB free/4% (desktop usage).
No model loaded, no modification to production DLL or model files.

Hardware gate M17,N9,K384 includes row/column tails and three compressed
K-blocks. All 2/4/8-warp, single/residual outputs were bit-exact against
their earlier hardware paths. Full 153-output independent CPU oracle:
single exact, residual normalized RMSE (1.7473e-8), max absolute
difference (3.8147e-6), consistent with FP32 accumulation ordering.

Three large shapes M=K=5120, N=8/32/64 use the same arbitrary FP16
scales and deterministic activations as the residual report. Both
packed activation slices and scales match the CPU reference byte-for-byte.
Each cooperative width produced bit-exact outputs versus its matching
single/residual hardware path across 532,480 outputs per variant
(sum of M*N across shapes). Therefore the new scheduling/decoding does
not change measured quality. Residual matrix-output NRMSE remains
0.908–0.915% vs BF16, production 0.560–0.564%; these are matrix
metrics, not model-task accuracy.

## Timing

Units: microseconds, warm resident weights. All combined measurements
include the corresponding activation preparation. The production column
is actual ggml graph wall, including its own activation preparation,
with GGML_CUDA_PTQ1_NVFP4=0; no model load.

| N | Original single wall | Original residual wall | Production PTQ wall | Coop single NW2/NW4/NW8 | Coop residual NW2/NW4/NW8 |
|---:|---:|---:|---:|---:|---:|
| 8 | 338.62 | 384.71 | 20.53 | 66.64 / 56.68 / 71.80 | 80.11 / 68.33 / 100.70 |
| 32 | 504.50 | 496.74 | 28.36 | 92.74 / 62.69 / 80.94 | 101.43 / 73.41 / 110.29 |
| 64 | 931.32 | 958.22 | 37.08 | 169.49 / 113.36 / 95.12 | 192.44 / 179.66 / 148.30 |


Best measured width yields the following CUDA-event breakdown (the
separate quant and MMA numbers can vary due timing/clock noise; use
the combined measurement for the decision).

| N | Best NW | Single MMA GPU | Single prep GPU | Single combined GPU | Residual MMA GPU | Residual prep GPU | Residual combined GPU |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 | 4 | 51.75 | 3.73 | 54.54 | 61.28 | 5.76 | 66.22 |
| 32 | 4 | 56.21 | 6.51 | 60.76 | 66.50 | 5.95 | 71.31 |
| 64 | 8 | 88.08 | 5.78 | 93.02 | 136.69 | 10.18 | 146.36 |


| N | Best single speedup vs old | Best residual speedup vs old | Single still slower than prod | Residual still slower than prod |
|---:|---:|---:|---:|---:|
| 8 | 5.97x | 5.63x | 2.76x | 3.33x |
| 32 | 8.05x | 6.77x | 2.21x | 2.59x |
| 64 | 9.79x | 6.46x | 2.57x | 4.00x |

The performance improvement grows with tile reuse, confirming the
importance of eliminating repeated decode/packing and reducing
register pressure. The larger two-slice path does not achieve the
same absolute single-slice speedup at N64 (second MMA costs remain).
No comparison claims a production crossover. N128 was not tested:
the N64 residual gap worsened, and no full-model integration is justified.

## Remaining bottlenecks and quantified target

Prior memory roofline remains: 5120x5120 PTQ weights are 5,734,400 bytes;
cold one-pass ideal at 896 GB/s is 6.4 us, versus measured production
20.5/28.4/37.1 us across these N. The cooperative single kernel alone
takes 51.7/56.2/88.1 us, and residual 61.3/66.5/136.7 us. These are
not measured DRAM traffic or actual occupancy: warm cache and CUDA
issue efficiency matter.

There are 40 K128 iterations for K5120, with three CTA barriers
per iteration (~120 CTA barriers) plus asynchronous transfer
dependency waits. Current input staging asynchronously fetches
next compressed W, but decoding and packing still serialize before
MMA; both shared representation stages use memory and instructions.
Logical compressed row-block loads are strided by K across rows, and
the 28-byte format forces 4-byte copy granularity. Physical cache
reuse/coalescing and exact barrier cost were not profiled.

At N32 the residual activation prep takes about 5.95 us GPU.
Beating the 28.36 us production graph would leave an optimistic
~22.4 us for the rest of the operation, versus current 66.50 us
MMA kernel: roughly another 3x kernel improvement required
before considering wall overhead. At N64, ~26.9 us is left after
residual prep vs actual 136.7 us, about 5.1x. At N8 it is ~14.8
vs 61.3 us, ~4.1x. The quality gap also remains.

If continuing research, prioritize only designs removing these
remaining costs, not another cosmetic tuning pass:
1. Reorder compressed W *without* changing its 28-byte block payload
   to a tile-major layout (M tile, K block, row, packed word) for
   coalesced asynchronous loads and better multi-row coverage. This
   requires separate loader/format verification, not global expansion.
2. Fuse the two shared representation steps or double-buffer the
   *decoded A fragments* as well, with dedicated producer warps
   decoding the next K tile while consumer warps do current MMA.
   Use supported synchronization and maintain exact block-scale
   arithmetic; profile actual issue/DRAM/L2/barrier counters first.
   A higher-precision activation path would also be needed to close
   the production quality gap.

Neither is promised to beat production. The correct conclusion is:
the architectural hypothesis significantly improved this prototype,
but the installed backend is still preferable. No full-model run
or default enablement follows from these measurements.

## Reproduction

Use `build_cooperative_bench.cmd` with the same CUDA_HOME,
VSROOT and optional GGML_INCLUDE setup as the other stands.
```bat
python test_cooperative_layout.py
build_cooperative_bench.cmd
ptq_cooperative_bench.exe 17 9 384
set GGML_CUDA_PTQ1_NVFP4=0
ptq_cooperative_bench.exe 5120 32 5120 "D:\Runtime\internal\llama"
```
Raw logs and SASS snippet: [cooperative-logs-20261224/](cooperative-logs-20261224/).
