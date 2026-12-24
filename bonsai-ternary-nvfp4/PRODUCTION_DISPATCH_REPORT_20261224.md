# Why installed Bonsai PTQ1_0 is still faster: actual dispatch + matched profiling

2026-12-24, RTX 5070 Ti. Base experimental commit
`722687b6543509bdaf46615e1262849ac5705196`. This extends the
[cooperative hardware report](COOPERATIVE_PTQ_REPORT_20261224.md), not
a production change.

**Result:** the working backend already implements the high-precision
integer tensor-core, cooperative decode and Stream-K architecture
that makes sense for Bonsai. The new cooperative FP4 code removed a
large amount of duplicated work, but its remaining decode/packing
and tile scheduling are still substantially less efficient than the
installed backend, while its activation approximation is less accurate.

## Evidence and provenance

- Exact actually loaded `ggml-cuda.dll` SHA256:
  `2ee656d7c5099dd2409a32d736ef7f6dfbbacd985417e463c8a86c472ee0d377`.
  This is the unchanged installed runtime binary, SM120a cubins.
- CUPTI dispatch probe executable SHA256:
  `b63f1d462725d00a47a3088aac5d28c509fcae276277c7703d4a91d04f247b69`. It uses the actual public ggml
  CUDA backend API and the synthetic PTQ1_0/F32 input fixture of
  the cooperative experiment, with `GGML_CUDA_PTQ1_NVFP4=0`.
  No checkpoint/model load or production writes.
- This report also examines local corresponding looped-Bonsai source
  family HEAD `c45a9a0f7743702db24878a7c9d226852bc3a1ea`.
  The named MMQ files had no local git status changes at inspection,
  but the installed DLL can include later differing compilation
  inputs; this is source-level explanation, **not** a claim that
  source HEAD and binary are byte-identical. Actual dispatch is
  independently established by CUPTI and exact DLL SASS below.
- Source SHA256 attribution:
  - mmq.cuh `75a0225e92e9e71fb87ce3b8ebc1cb3db5123f8fdaf2c656f687ae535942e8bc`
  - mmq-load-tiles.cuh `d46278d65a4d40ab37b7f4f4576562e7f65429c55d97fdf27bdc3ff3320edd63`
  - mmq-vec-dot.cuh `d18115da6b7a79d6d1e3630f0a3df32dd623db81b5c9833c80a7d499018dde4c`
  - mmq-config.cuh `a6c52447d7ef2849f03ba629ace5c460631f2533cba75b67b56130096012cc3c`
  - mmq.cu `e305dd4ebfe528e4ba4989cd445b23918b5dadd41ad99d1d52633895df452a0a`
- GPU free after all tracing: 13,647 MiB, 0% utilization. No foreign
  process stopped. NCU `--kill 1` applied only to each profiler's own
  isolated harness process after the selected launch was captured.

## Actual dispatch: not MMVQ/DP4A for these widths

A CUPTI concurrent-kernel activity trace was recorded after four
warm-up operations. Five warmed graph operations were captured for
each width with M=K=5120. Exactly 15 kernel records per shape,
zero dropped; three kernels per graph:

| N | Actual activation quant | Actual PTQ MMQ main | Actual Stream-K fixup | Sum device kernels |
|---:|---:|---:|---:|---:|
| 8 | 0.896 us | 12.685 us | 1.702 us | 15.282 us |
| 32 | 1.139 us | 18.477 us | 2.778 us | 22.394 us |
| 64 | 1.325 us | 26.253 us | 4.070 us | 31.648 us |

Actual names:
- `quantize_mmq_q8_1<float, layout0, ...>`
- `mul_mat_q<ggml_type143, J, ggml_prec30, ...>`
- `mul_mat_q_stream_k_fixup<ggml_type143, J, ggml_prec30, ...>`

J=8, 32, 64 respectively. Type 143 is PTQ1_0; corresponding source
dispatches using GGML_PREC_Q8 and the D4 Q8_1 activation layout.
The trace measures the graph's component GPU kernel times, not wall
or full-model tokens/s. Same-operation prior warm graph wall timings
were 20.533 / 28.360 / 37.083 us, measured in a separate benchmark.

| N | Main grid | Block | Registers/thread | Dynamic shared |
|---:|---|---|---:|---:|
| 8 | 70x1x1 | 32x8x1 | 154 | 40,992 B |
| 32 | 70x1x1 | 32x8x1 | 217 | 44,160 B |
| 64 | 70x1x1 | 32x8x1 | 252 | 48,384 B |

The 70 blocks correspond to the 70 SMs. Fixup grid is 70x4x1,
block 32x4x1, matching the source formula I/warp_size with I=128
rows. This is actual Stream-K MMQ, not the separate MMVQ planar
matvec path discussed in the initial source review.

Targeted `cuobjdump --gpu-architecture sm_120a --dump-sass --function`
against each exact mangled name from CUPTI confirms:

```
IMMA.16832.S8.S8
LDSM.16.M88.4
PRMT
LOP3.LUT
BAR.SYNC.DEFER_BLOCKING
```

The main actually uses signed **INT8 tensor cores**, not scalar DP4A
as its principal multiply. Static instruction-site counts:
N8/32/64 respectively have 16/64/128 IMMA sites; PRMT sites remain
144 across widths; LOP3 sites 385/385/389. These counts describe
the compiled function, not dynamic execution counts.

## Matched N32 hardware counters

One Nsight Compute 2026.1.1 profile result for each exact kernel
on the same shape M=K=5120,N=32. Profiling kept cache and clocks
uncontrolled (`--cache-control none --clock-control none`);
these are single captures, not statistically independent benchmark
means. DRAM read/write metrics returned n/a on this configuration.
The available L2 transaction-byte metric is not DRAM bandwidth.

| Kernel (M=K=5120,N32) | Device duration | Executed instructions | L2 transaction bytes | Active warps (% peak) |
|---|---:|---:|---:|---:|
| Original one-warp FP4 single | 448.960 us | 225,935,360 | 86,018,592 | 35.02% |
| Multi-warp coop FP4 single NW4 | 55.840 us | 23,994,880 | 20,005,504 | 36.25% |
| Multi-warp coop FP4 residual NW4 | 65.760 us | 26,246,400 | 32,485,504 | 38.11% |
| Production MMQ main (without Q8 prep/fixup) | 19.296 us | 6,575,040 | 15,477,984 | 16.65% |

Metric names: `gpu__time_duration.sum`,
`smsp__inst_executed.sum`, `lts__t_bytes.sum`,
`sm__warps_active.avg.pct_of_peak_sustained_active`.
All are the profiler-reported metrics rather than estimates.
The independent CUPTI N32 production-main duration was 18.477 us.

### Why the new cooperative kernel is faster than the old FP4

Measured N32 single-slice device time improves 8.04x, with 9.42x
fewer executed instructions and 4.30x fewer L2 transaction bytes.
Active-warps metric changes only 35.02→36.25%, so increased
occupancy alone is not the explanation. Old kernel grid 320x4
one-warp blocks; cooperative NW4 grid 320x1 four-warp blocks.
Each compressed weight tile is decoded once per shared CTA,
not once for each of the four eight-column tiles. The per-byte
decode is also done once and then reused rather than recomputing
the base-3 digit sequence per trit. Actual ptxas showed register
count 79→55 and elimination of the 32-byte stack frame; the new
SASS shows real async compressed load + shared fragment reuse.

These are jointly consistent with the much lower dynamic
instruction count, lower L2 traffic, and measured 5.97/8.05/9.79x
end-to-end single-path speedup at N8/32/64. For two-slice residual
the same structure applies, preserving FP32 accumulation and
retaining the original half W scale. One slice vs two cooperative
slices makes L2 demand rise from 20.01MB to 32.49MB at N32, with
instructions 23.99M→26.25M and kernel time 55.84→65.76us.

### Why working production is still faster than cooperative FP4

1. **Already uses efficient compressed ternary decode, with one
   direct store to final smem layout.** The corresponding source
   `mmq-load-tiles.cuh:413` decodes four original packed bytes in
   parallel via two 16-bit lanes of SWAR, multiply by 3, byte
   permutation and packed subtract of 1. It writes signed INT8
   words straight into the final padded matrix shared tile.
   Cooperative FP4 has an additional intermediate shared packed-
   digit grid and a separate gather-and-pack stage, with barriers.
   The actual production SASS includes PRMT/LOP3 and LDSM plus
   IMMA; source details agree with the executed binary's instruction
   family, without establishing bit-identical source provenance.
2. **A much larger weight tile and more useful scheduling.** The
   source `mmq-config-ampere.cuh:70-85` PTQ config has I=128,
   J=8/32/64, 256 threads and K iteration 256
   (`mmq-config.cuh:10`). The actual grid/fixup matches I=128 and
   Stream-K. The main divides work over all 70 SMs rather than
   leaving a small number of full-K row tiles underutilized.
   For M=5120, N32, our cooperative 16x32 output tile has 320
   blocks with 40 K128 iterations; production logically covers
   40 128x32 tiles with 20 K256 chunks, divided among 70 persistent
   Stream-K blocks, plus the measured fixup. At the logical
   tiling level that is 12,800 vs 800 CTA K-tile tasks (16x
   larger W tile per production task; actual dynamic barrier
   counts not inferred from this alone).
3. **Better intra-warp register reuse.** Source
   `mmq-vec-dot.cuh:ggml_cuda_mmq_vec_dot_ptq1_0_q8_1_mma`
   first loads A mini-tiles from shared via ldmatrix and holds
   them across the J loop; B fragments carry the Q8_1 scales.
   Integer MMA accumulates quantized integer products, and the
   original FP16 weight multiplier with input per-segment
   scales converts the sums into floating-point results.
   Production stores many useful accumulators/register fragments
   per warp and uses larger shared tiles. That is why a lower
   active-warps measurement (16.65%) is not inherently a loss:
   it does more work per warp and executes fewer instructions.
4. **Do not mistake FP4 for guaranteed speed.** At N32 production
   executes 6.575M instructions vs cooperative single 23.995M
   (3.65x fewer), with 15.48MB vs 20.01MB L2 (1.29x fewer).
   Against cooperative residual the gaps are 3.99x instructions
   and 2.10x L2. Production quantizing Q8_1 costs only 1.14 us;
   the cooperative single/residual FP4 prep was about 6.51/5.95
   us in the warm benchmark, with small-kernel timing noise.
   Production keeps Q8_1 (better synthetic output precision);
   two FP4 slices require the same logical activation storage
   as Q8_1, 9 bits per activation including group scales, and
   two MMA calls.

Remaining unknown: actual DRAM bytes, L2 hit/miss rate per access,
scheduler stall reasons, pipeline/issue utilization and dynamic
barrier attribution. The matched counters establish the overall
work/traffic differences, not every bottleneck percentage.
DRAM read/write specifically returned n/a and are not estimated
from L2 transaction bytes.

## What should be borrowed?

The useful direction is to borrow the installed backend's *large
128-row tile, direct SWAR store to final shared format, register
reuse and Stream-K split*. But the existing Q8_1/INT8 path already
does this efficiently and wins in accuracy too. Do not duplicate it
under another kernel name or assume dropping to FP4 helps.

If researching FP4 further, only a new 128-row/256-K Stream-K CTA
with direct vectorized packing into the final nibble layout and
multiple-N reuse could address the measured instruction gap.
Benchmark it first at N32 against production's ~19 us main
kernel and ~28 us complete graph; for residual mode this would
also need to close its measured extra error (existing roughly
0.91% vs production 0.56% normalized matrix-output RMSE). A
claim of improvement requires matched evidence; current branch
has not demonstrated that crossover.

## Reproduce / raw evidence

From the stand directory use `build_dispatch_probe.cmd` with
CUDA_HOME, VSROOT and GGML_INCLUDE; add CUDA Toolkit CUPTI lib64
to PATH and run `ptq_dispatch_probe.exe <production-DLL-directory>`.
The probe records five warmed operations per N=8/32/64.
No model or runtime build necessary.

Matched NCU runs used one profiled launch per exact mangled-name
filter, launch-skip 1, cache/clock controls none, and metrics
listed above. [Raw traces, NCU CSV logs, static SASS summary](dispatch-logs-20261224/).
