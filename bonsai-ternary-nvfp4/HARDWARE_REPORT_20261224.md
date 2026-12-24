# RTX 5070 Ti hardware gate and benchmark — 2026-12-24

**Decision: keep production PTQ1_0; do not integrate or enable any of these new kernels.**
The CUDA kernels are arithmetically correct on the tested inputs. None
outperforms the actual installed Bonsai CUDA backend, and converting
activations to NVFP4 adds substantial numerical error. The experiment can
be retained as reference code, not a faster runtime.

## Provenance

- Fixed kernel base: `d6bcc665d8f39967e0ff8344dc8c51531a9bbdc9`.
- Stand introduced at `986051d8e95a5de7710e45d774fa00e69129ec74`.
  The only subsequent source change to the stand is renaming the Windows
  RPC-macro-conflicting test function `small` to `run_small`.
- Windows 11, RTX 5070 Ti (CC 12.0), CUDA toolkit 13.2.86, MSVC
  Visual Studio BuildTools 18.10.0; `compute_120a,sm_120a`.
- Actual benchmark executable SHA-256: `bda3609dd92676d65baa09481cb70e89710270f5b4c564b213405d776f8d6467`.
- Actual production `ggml-cuda.dll` SHA-256: `2ee656d7c5099dd2409a32d736ef7f6dfbbacd985417e463c8a86c472ee0d377`.
  This is the existing D:\Runtime\internal\llama binary (not a rebuild or
  substitute). The stand called the public ggml CUDA backend API with
  GGML_TYPE_PTQ1_0 (143), FP32 input, and `GGML_CUDA_PTQ1_NVFP4=0`
  set in the child process. No model was loaded.
- Before hardware correctness: 13,202 MiB free, utilization 0%. Benchmark
  cases were sequential with an idle/free-VRAM check before each.
  After all tests: 13,424 MiB free, utilization 0%. No changes to
  production runtime or model files.

## Compilation and hardware execution

All six CUDA translation units were compiled and linked by NVCC/PTXAS
for SM120a. One harmless unused-variable warning appears in the scalar
template. PTXAS reports no register spills. Direct: 79 registers,
32-byte stack frame; pipeline: 128 registers, 112-byte stack frame;
native packed baseline: 38 registers, no stack frame. High register/local
storage and repeated scalar decode are plausible contributors to the
poor fused performance, not a measured profiler attribution.

`cuobjdump --list-elf` showed SM120a cubins. `cuobjdump --dump-sass`
showed actual tensor-core instructions, not an emulated path:
```
OMMA.SF.16864.F32.E2M1.E2M1.UE4M3.4X
```

## Correctness

Six physical GPU shapes (M,N,K): (1,1,128), (7,3,256), (9,7,128),
(16,8,384), (17,9,256), (33,17,128). **927 outputs per method**.
All three scalar/LUT/mask variants, SWAR, raw FP4, scaled direct,
pipeline, and native packed MMA were bit-exact against independent CPU
oracles. GPU activation packed bytes and E4M3 scale bytes matched the
CPU reference. LUT was exercised without calling its legacy init API.
Zero/negative weights, varied scales and partial M/N tiles were included.
Invalid global values (zero, negative, +/-Inf, NaN), bad dimensions,
invalid mode and malformed activation NaN/Inf marker passed.

Eleven large shapes below also passed byte-exact activation quantization
and bit-exact direct, pipeline and native GPU results against a matching
cuBLAS BF16 reference on quantized activations: **2,575,360 outputs per
MMA method**. Weight scales in these fixtures are zero or powers of two
that are exactly representable in FP16 and E4M3. The native expanded
baseline is therefore optimistic: arbitrary original FP16 weight scales
may not be representable by its per-16 E4M3 scales. The fused PTQ variants
retain the original half scale separately from E2M1 trits.

## Speed

Units: **microseconds per operation**. All measurements use resident
weights, a warm-up, repeated same-shape launches, and a synchronization
at the measurement boundary. CUDA-event timings are reported separately
from wall. Production values are actual ggml graph wall times, including
its activation preparation and dispatch; no GPU-only time is claimed
for that graph. The new combined paths include their own activation
quantization and host launch/device checks. Mask is shown for N<=8 only.

### Wall (comparable end-to-end operation scope)

| M | N | K | Production PTQ wall | cuBLAS BF16 | SWAR | Mask | Quant only | Direct + quant | Pipeline + quant | Native + quant |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5120 | 1 | 5120 | 12.13 | 70.30 | 140.20 | 90.63 | 5.69 | 333.11 | 225.54 | 37.94 |
| 5120 | 8 | 5120 | 22.71 | 50.08 | 1043.94 | 598.69 | 5.52 | 338.09 | 227.80 | 44.32 |
| 5120 | 32 | 5120 | 28.45 | 55.67 | 4152.95 | — | 7.50 | 457.14 | 483.53 | 146.25 |
| 5120 | 64 | 5120 | 37.08 | 59.22 | 8294.60 | — | 7.70 | 875.90 | 751.64 | 290.73 |
| 17408 | 1 | 5120 | 28.21 | 477.20 | 458.88 | 330.84 | 5.78 | 433.73 | 277.60 | 108.67 |
| 17408 | 8 | 5120 | 47.08 | 446.27 | 3536.56 | 1984.36 | 5.48 | 415.09 | 281.55 | 136.72 |
| 17408 | 32 | 5120 | 77.00 | 229.60 | 14087.70 | — | 7.77 | 1354.59 | 1364.98 | 520.79 |
| 17408 | 64 | 5120 | 91.05 | 239.01 | 31557.70 | — | 8.35 | 2810.09 | 2327.62 | 1000.19 |
| 5120 | 1 | 17408 | 22.36 | 429.29 | 459.66 | 257.68 | 5.48 | 1122.10 | 790.90 | 145.02 |
| 5120 | 8 | 17408 | 47.18 | 433.16 | 3528.08 | 1885.32 | 7.53 | 1150.77 | 758.60 | 191.50 |
| 5120 | 32 | 17408 | 67.47 | 231.11 | 15002.20 | — | 13.67 | 1575.27 | 1645.43 | 507.46 |

### CUDA events (kernel/device stream only)

| M | N | K | BF16 | SWAR | Quant | Direct | Pipeline | Native | Direct + quant | Pipeline + quant | Native + quant |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 5120 | 1 | 5120 | 66.04 | 137.13 | 3.79 | 328.44 | 220.85 | 33.57 | 331.05 | 223.62 | 36.05 |
| 5120 | 8 | 5120 | 46.31 | 1040.76 | 3.65 | 333.44 | 222.83 | 39.56 | 336.13 | 225.71 | 42.25 |
| 5120 | 32 | 5120 | 50.81 | 4136.73 | 5.65 | 450.83 | 476.34 | 139.26 | 455.15 | 480.92 | 143.37 |
| 5120 | 64 | 5120 | 54.27 | 8265.82 | 5.77 | 864.08 | 742.53 | 283.67 | 873.01 | 749.07 | 288.56 |
| 17408 | 1 | 5120 | 472.77 | 455.70 | 3.68 | 456.78 | 264.72 | 172.44 | 431.60 | 274.96 | 106.68 |
| 17408 | 8 | 5120 | 441.79 | 3516.62 | 3.63 | 409.37 | 275.24 | 130.35 | 413.20 | 279.43 | 134.82 |
| 17408 | 32 | 5120 | 225.67 | 14039.95 | 5.72 | 1337.24 | 1093.49 | 457.83 | 1349.56 | 1360.63 | 518.48 |
| 17408 | 64 | 5120 | 235.03 | 31518.66 | 6.37 | 2585.02 | 2162.33 | 1044.15 | 2799.09 | 2318.57 | 995.64 |
| 5120 | 1 | 17408 | 425.31 | 457.68 | 3.63 | 1115.42 | 739.72 | 174.18 | 1118.71 | 788.63 | 142.93 |
| 5120 | 8 | 17408 | 428.51 | 3517.09 | 5.68 | 1132.39 | 751.51 | 186.95 | 1147.43 | 756.12 | 189.59 |
| 5120 | 32 | 17408 | 226.01 | 14942.40 | 8.26 | 1693.71 | 1783.73 | 472.48 | 1568.33 | 1639.71 | 505.40 |

The new direct+quant path is **8.82–50.19x slower** than production; the
software pipeline+quant is **5.98–35.38x slower**; the native expanded
FP4+quant baseline is **1.95–10.98x slower**. SWAR is 11.56–346.59x slower.
The native representation also requires 72 bytes per 128 weights
(64 packed + 8 scale bytes), versus PTQ1_0's 28 bytes, **2.57x** the
weight storage before other overhead.

NVFP4 quantization alone takes roughly 3.6–8.3 us GPU time; it is not the
main cause of the measured slowdown. The direct/pipeline paths repeatedly
decode base-3 weights per warp tile and have very limited reuse.
Larger N does not save these implementations.

Separate transfer measurements appear in raw logs: packed PTQ+FP32 H2D
roughly 2.0 ms for 5120x5120, 4.0–4.7 ms for the larger MLP shapes;
the aggregate expanded FP4+BF16 preparation H2D is ~9.5–10.8 ms and
~31.8–36.1 ms respectively. Output readback ranges ~0.07–1.56 ms
with output size. Those transfers are not charged to resident-kernel
timings or treated as model-load benchmarks.

## Quality

The ternary-to-E2M1 mapping itself is exact. The extra activation
quantization, not MMA mapping, causes the measured quality error.

Versus the same-input BF16 reference on synthetic fixtures, original→NVFP4
activation quantization yields **9.47–9.76% normalized RMSE** (cosine
roughly 0.9953–0.9955). The installed production PTQ computation differs
from the original BF16 reference by **0.521–0.536% normalized RMSE**.
Because the original inputs are FP32 and the original reference is
BF16, these include reference quantization differences; the comparison
does not establish full-model perplexity or task quality.

The result rules out these implementations for the user's current Bonsai
setup. The tensor-core arithmetic works, but this particular packing,
kernel layout and activation format are an unfavorable trade-off against
the existing runtime. A future kernel may improve reuse or use different
activation precision; that would be a separate experiment, not a claim
about this branch.

## Design-level explanation

### The compression is useful; the selected computational format is not

PTQ1_0 stores 26 base-3 bytes plus a 2-byte FP16 multiplier for 128
weights: 1.75 bit/weight including metadata. Converting each trit to E2M1
internally is exact (0, +1, -1 are all representable), but does **not**
automatically make the overall multiply exact. Input activations require
their own E2M1 quantization (seven positive nonzero magnitudes
plus sign, per-16 UE4M3 scale and global multiplier), and this
is where the measured additional ~9.6% NRMSE arises. Keeping the original
half weight multiplier after each 128-term sum avoids weight-scale
rounding in direct/pipeline. The pre-expanded native format has 4 bits
per value plus 0.5 bit of scale metadata per value and may round an
arbitrary original FP16 weight multiplier too. Thus it is not a
lossless 1.75-bit runtime representation.

For a 27-billion-parameter model, blindly expanding all ternary
payloads from 1.75 to 4.5 bpw would increase the idealized parameter
footprint from about 5.9 to 15.2 GB (decimal), before other tensor
types, KV state, activations, CUDA workspace and application graphics.
These are format arithmetic estimates, not actual model file sizes.
On a 16 GB target the expanded-all-weights strategy conflicts with the
large-context goal.

### The matrix tile and register problem

The three MMA implementations use one 32-thread CTA per 16-output-row
by 8-output-column tile. One 128-element weight block is consumed via
two 64-wide MMA instructions, then the original half scale is applied.
The column utilization is:

| Verification/token columns N | N-tile count | Useful column fraction | Weight decode per row block |
|---:|---:|---:|---:|
| 1 | 1 | 12.5% | 1 |
| 8 | 1 | 100% | 1 |
| 32 | 4 | 100% | 4 |
| 64 | 8 | 100% | 8 |

For N=1, seven of eight MMA result columns are discarded. At N=8 the
tile is filled, which is why direct/pipeline N=1 versus N=8 have very
similar elapsed times instead of an 8x change. At N=32/64, each N tile
independently decodes the same row's PTQ data, so arithmetic packing
work grows roughly with ceil(N/8). The instructions perform 8192
MACs per m16n8k64 operation, but only a fraction is useful in a
partially occupied tile. A native prepacked multiplication removes the
ternary decode but still uses this one-warp layout and reloads A over
N tiles and B over M tiles. Caches may reuse those loads, but there is
no cooperative shared-memory staging or reuse between warp tiles.

Direct uses `pack_w` to call `trit` per weight, repeatedly performing
the modulo-256 base-3 multiplication chain. The same packed qs byte
contains five trits; accessing each trit independently repeats the
digit-walk work rather than unpacking once and sharing the result.
There is no CTA collective to decode a tile once and reuse it across
several N=8 warps. The native comparison avoids this exact bottleneck,
but is still not a production-class GEMM: no multi-warp tile, no
cooperative/shared-memory input staging, no persistent scheduling,
and no optimized epilogue beyond its simple store. This is why native
hardware support alone is not sufficient.

Software pipelining keeps the current and following fragments/blocks
live around the two MMA operations. PTXAS reports 128 registers and
112-byte stack for pipeline versus 79 registers and 32-byte stack
for direct. Both have zero spills, but stack usage indicates local
storage and may lead to traffic; this is not measured by Nsight.
For CC 12.0, NVIDIA documents 64 Ki 32-bit registers, 48 resident
warps and up to 32 resident blocks per SM
([Blackwell tuning guide](https://docs.nvidia.com/cuda/archive/13.0.3/blackwell-tuning-guide/index.html)).
Ignoring allocation granularity, the register budget caps direct
at floor(65536/(79*32)) = 25 warps (~52% of 48), pipeline at 16
(~33%), while the one-warp CTA count caps native at 32 (~67%).
These are **upper bounds**, not measured occupancy. The combination
of register pressure, CTA shape and serial K-loop can reduce latency
hiding even though ptxas reports no spills.

The scalar/mask/SWAR kernels are valuable as correctness oracles, but
they assign four independent row-warps to each CTA for each activation
column separately. There is no cross-N decode reuse; for 5120x5120
the SWAR time rises from 0.137 ms at N=1 to 8.266 ms at N=64.
Skipping zero trits via signed masks improves its own scalar time
(0.089 ms vs 0.137 ms at N=1), but still loses badly to production.

### Memory roofline and batching crossover

NVIDIA specifies 896 GB/s peak GDDR7 bandwidth for the RTX 5070 Ti
([hardware specifications](https://www.nvidia.com/en-us/geforce/news/rtx-50-series-graphics-cards-gpu-laptop-announcements/)).
For a cold, purely bandwidth-limited single pass over weights, this
gives the following optimistic transfer-time estimates (decimal bytes;
actual cache and DRAM traffic not measured):

| M x K | PTQ bytes | Native FP4+scales bytes | Ideal PTQ DRAM time | Ideal native DRAM time |
|---|---:|---:|---:|---:|
| 5120 x 5120 | 5,734,400 | 14,745,600 | 6.40 us | 16.46 us |
| 17408 x 5120 / 5120 x 17408 | 19,496,960 | 50,135,040 | 21.76 us | 55.95 us |

At N=1 production measures 12.13 us, 28.21 us, and 22.36 us wall on
these three shapes. The simple normalized ratios of compressed weight
bytes per elapsed time are 473, 691, and 872 GB/s. These are **not**
measured memory bandwidth, because warm cache can contribute and
the actual backend may issue different transactions. But they indicate
how little headroom remains in a one-token cold-weight bandwidth
model. The new direct path's 333–1122 us wall is far beyond this
bandwidth estimate even though its logical representation remains
compressed. This points toward unpack/issue/tiling/latency-hiding
overhead or inefficient accesses, rather than an inherent need for
more DRAM; a profiler would be needed to attribute the exact shares.

Native uses 2.57x the weight storage before activations and has a
higher cold-streaming bandwidth floor. At N=32 or 64 raw tensor-core
throughput might be attractive if packing is reused, but this prototype
does not do that. E.g. 5120x5120 native+quant grows from 37.94 us at
N=1 to 290.73 us at N=64, while production grows from 12.13 to 37.08 us.
No batching crossover occurred in N=1,8,32,64. In fact, for
17408x5120 the direct/pipeline/native slowdowns generally worsen
at N=32/64 because cross-column reuse is poor. These are measured
end-to-end operations, not an estimate from advertised peak TOPS.
An absolute compute-roofline is not reported because dense FP4 peak,
measured SM clocks, active warps and DRAM/L2 counters were not collected;
marketing sparse AI TOPS would be an invalid substitute.

### What the actual baseline already does

The installed production DLL was tested directly, so its advantage
is not a comparison to a deliberately weak scalar baseline. Its
available source family (`ggml-cuda/mmvq-ptq1_0.cuh` in the looped
Bonsai runtime) documents dedicated planar-transposed Q8_1 activation
layout (eight 16-byte value planes plus one scale plane per PTQ block),
vectorized aligned loads, and a shared ternary digit walk across
several activation columns per CTA. This preserves compressed weights
and uses packed integer dot products rather than FP4 activation MMA.
The file defines a 128-thread block and up to eight columns in the
dedicated matvec path. The actual DLL is a local build; an exact
mapping of all late patches or the MMVQ/MMQ dispatch for N>8 was not
verified by profiler, so only measured graph capability is claimed.
The production graph's roughly 0.0053 NRMSE against BF16 compared with
the added ~0.096 from NVFP4 supports retaining Q8_1 precision.

### Only worthwhile directions, if revisited

1. **Prioritize compressed PTQ + Q8_1 reuse at verification widths**
   rather than a new global weight format. Profile the actual installed
   graph at N=1,8,32,64 and identify dispatch and memory traffic.
   If independent sub-tiles still repeatedly decode the same block,
   extend the existing planar/DP4A multi-column arrangement or tile
   scheduling to reuse compressed fetch/decode and scales over more
   verify columns, without lowering activation precision. It already
   has considerable reuse; do not rebuild an inferior duplicate.
   N=1 is close to the optimistic bandwidth model, so any claim of
   substantial decode gain requires measured evidence. A candidate
   must improve actual production operation wall time (e.g. >10%)
   at representative widths and not worsen the baseline quality.
2. **Only as a separate wide-N research experiment:** cooperative
   multi-warp tiles that fetch each compressed K-block once, decode
   once into registers/shared memory, share across several N tiles,
   and use INT8 MMA/DP4A with original ternary integers and Q8
   activation scales. Integer products with trits -1/0/+1 are exact;
   a correctly scaled segment accumulation can preserve Q8_1
   precision while exploiting matrix engines. This is a different
   layout/compute design, not a tuning claim for the present code.
   Implement only if counters or a minimal tile test show enough
   headroom at N>=32; compare against actual production and account
   for shared-memory staging, synchronization, register pressure,
   packing/epilogue overhead and activation preparation. No
   full-weight expansion or model reload should be needed.

Do **not** pursue the current FP4 activation variant, the one-warp
native baseline, or additional variants of these scalar loops for
this GPU/runtime. Fixing occupancy alone does not repair their
measured activation error or guarantee a crossover. The only reason
to retain them is a reproducible correctness reference.

## Boundaries and reproduction

These are warm resident synthetic operations, not cold-cache/full-model
tokens/s. The production backend may use CUDA graph optimizations;
that is its installed end-to-end behavior. The stand does not establish
performance on arbitrary scale distributions, memory-mapped model loading,
long-context decode or task-quality benchmarks. No integration is proposed.

From the directory on Windows, set CUDA_HOME, VSROOT, optionally
GGML_INCLUDE to matching ggml headers, then run:
```bat
build_hw_bench.cmd
ptq_hw_bench.exe small
set GGML_CUDA_PTQ1_NVFP4=0
ptq_hw_bench.exe bench 17408 8 5120 "D:\Runtime\internal\llama"
```
Omit the optional DLL-directory argument for comparisons without the
production backend. All raw successful logs are preserved under
[`hardware-logs-20261224/`](hardware-logs-20261224/).
