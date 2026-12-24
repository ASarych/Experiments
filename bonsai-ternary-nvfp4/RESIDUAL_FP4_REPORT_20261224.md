# Two-slice residual NVFP4 activation experiment (RTX 5070 Ti, 2026-12-24)

**Decision:** the representation hypothesis works; it reduces matrix-output
error by about 10.5x with only modest additional cost over the prior single
FP4 prototype. It does not beat the installed PTQ1_0/Q8_1 runtime in either
speed or this synthetic accuracy metric, so do not integrate it.

## Method

Let W be the original ternary {-1,0,+1} PTQ1_0 weights, each block retaining its
original FP16 multiplier. Approximate an input x by x0=Q4(x), followed by
x1=Q4(x-x0), using independent per-16 UE4M3 scales. Then W(x0+x1) is computed
by two real block-scaled E2M1 Tensor Core operations per K64 fragment.

This differs from the earlier two-BF16-operand residual experiment in
[ComfyNodes](https://github.com/ASarych/ComfyNodes/blob/bb303a6e581703f044c86a28fef641df5fcf8e71/research/exact_bilinear_2026_10_10/thin_vmo_gpu/nvfp4_residual_bench.cu):
only activation x is approximated here; the converted ternary trits are
exact and no extra weight quantization or global pre-expanded weight array
is used.

The new `ptq_residual_sm120.cu` prepares the packed W fragment once, then
uses that same register fragment for x0 and x1 MMA. A common global
multiplier (1.0 in this experiment) and independent group scales let both
operations accumulate in the same FP32 fragment, then apply the original
PTQ FP16 weight multiplier once per K128. The new
`nvfp4_residual_quant.cu` builds both slices in one launch: reconstruct x0
in registers, subtract it, and quantize the residual. There is no
materialized FP32 residual buffer, second independent weight-decode
kernel, or additional FP32 output-add kernel.

## Hardware and verification scope

Base commit: `82d0ec18d27be5798acfba7faa6f6ea86ff2401c`.
Built with NVIDIA CUDA 13.2.86 and MSVC 18.10.0 for real `sm_120a`.
The fused residual kernel uses 72 registers, 32-byte stack, zero spills;
the fused quantizer uses 25 registers, zero stack/spills. The existing
direct kernel uses 79 registers and same 32-byte stack. All compiled
and executed on the physical RTX 5070 Ti, CC 12.0.

- Executable SHA256: `49c36407b3280ad24db31a6f3681a0dcedcb5ea0e9b30b73d42cb7807a2d03be`.
- Actual production ggml-cuda DLL SHA256:
  `2ee656d7c5099dd2409a32d736ef7f6dfbbacd985417e463c8a86c472ee0d377`; loaded via existing stand's
  ggml CUDA graph API with `GGML_CUDA_PTQ1_NVFP4=0`.
- Fixed M=K=5120, N=1/8/32/64, same deterministic synthetic
  activation seed as previous stand. Weight-block scales changed
  to arbitrary non-power-of-two half values (plus zero) with an
  independent reference that reads the original half multiplier.
- All four shapes passed GPU packed-byte and scale-byte parity against
  an independent CPU encoder for **both** slices (537,600 activations).
- Independent double-accumulation CPU oracle on 50 unique sampled
  outputs across the four shapes: residual hardware NRMSE vs the
  approximated activation reference (6.45e-8–8.85e-8), maximum
  absolute sampled error (2.29e-5). This proves numerical consistency,
  not bit-exact accumulation (float order differs).
- No model launched, no production file modified. GPU free before
  benchmark 13,355 MiB, after tests 13,588 MiB/1%.

## Quality

Normalized RMSE percentages, smaller is better. Activation error compares
to original FP32 activation; matrix output compares to the baseline
cuBLAS BF16 weights and BF16 activation result. The BF16 reference itself
rounds arbitrary FP16 scales and FP32 activations; these are synthetic
matrix-output metrics, not model task accuracy or perplexity.

| N | Activation single % | Activation residual % | Output single % | Output residual % | Production output % |
|---:|---:|---:|---:|---:|---:|
| 1 | 9.601 | 0.869 | 9.539 | 0.898 | 0.569 |
| 8 | 9.601 | 0.873 | 9.605 | 0.908 | 0.560 |
| 32 | 9.595 | 0.876 | 9.619 | 0.915 | 0.564 |
| 64 | 9.588 | 0.877 | 9.596 | 0.911 | 0.564 |

The two-slice method reduces activation error by approximately 11x and
matrix-output error by approximately 10.5x, consistent with a residual
approximation. Residual output remains about 1.58–1.62x the NRMSE
of actual production PTQ on this fixture. The fused arithmetic error
is negligible relative to quantization error.

## Speed

All values in microseconds per operation (warm resident weights, same
timing method as the hardware report). CUDA-event times isolate stream
work; wall measurements include dispatch, and the production graph wall
includes its own activation preparation.

| N | Single prep GPU | Residual prep GPU | Single MMA GPU | Fused residual MMA GPU | Single total GPU | Residual total GPU | Single total wall | Residual total wall | Production wall |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 3.57 | 5.63 | 328.63 | 369.93 | 332.01 | 374.56 | 333.93 | 376.66 | 12.12 |
| 8 | 3.64 | 6.86 | 333.56 | 391.46 | 336.46 | 401.26 | 338.65 | 403.47 | 20.26 |
| 32 | 6.18 | 5.65 | 450.35 | 486.51 | 455.96 | 495.12 | 458.10 | 497.30 | 28.48 |
| 64 | 6.49 | 10.65 | 865.10 | 941.46 | 872.30 | 952.49 | 876.67 | 957.46 | 36.89 |

The fused residual path increases total wall time by 8.6–19.1%
versus single FP4, not 2x, because the expensive PTQ decode is shared.
It is nevertheless 17.5–31.1x slower than the actual installed PTQ runtime.
Minor quant-only differences at a few microseconds should not be interpreted
as a speedup; the complete operation is the decision metric.

## Implication

Two FP4 slices each require 4 bits per activation plus one 8-bit scale
per 16 values. Together they require 9 bits per activation (1.125 bytes),
the same logical bytes per activation as Q8_1's 36-byte/32-value blocks.
Weights remain compressed PTQ1_0 (28 bytes/128). Thus residual splitting
recovers a substantial amount of activation quality, but sacrifices
FP4's activation-storage advantage and doubles MMA count. In this
implementation the scalar ternary digit-walk, one-warp tile shape, and
poor cross-N reuse remain the limiting factors identified in the
[hardware report](HARDWARE_REPORT_20261224.md).

This is useful as an independently reproducible numerical technique, not
a productive replacement for the existing Bonsai backend. Do not pursue
more residual slices or load the full model unless a different compute /
memory layout first beats the existing production baseline.

## Reproduce

Build from this directory with the same setup as `build_hw_bench.cmd`,
using `build_residual_bench.cmd`. Optional GGML_INCLUDE selects the actual
production baseline. Run e.g.:

```bat
set GGML_CUDA_PTQ1_NVFP4=0
ptq_residual_bench.exe 5120 8 5120 "D:\Runtime\internal\llama"
```

Raw successful compilation and all four hardware logs:
[`residual-logs-20261224/`](residual-logs-20261224/).
