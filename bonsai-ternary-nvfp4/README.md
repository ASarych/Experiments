# Experimental Bonsai PTQ1_0 / NVFP4 CUDA kernels

This directory contains independent experimental kernels, not a llama.cpp
runtime integration. The ternary weights remain in original 28-byte PTQ1_0
blocks (128 elements); only the activation preparation quantizes FP32 to
E2M1/UE4M3. No dense weight buffer is introduced.

## CPU checks

From this directory, with Python 3 and a C++17 compiler:

```sh
python3 test_decode.py
c++ -std=c++17 -fsyntax-only test_contracts.cpp
python3 test_target_guard.py
```

The second command checks the actual CUDA LUT initializer, shape/scale
contracts and 64-bit index arithmetic at compile time. The third verifies
the preprocessor gate with simulated nvcc architecture macros only; it is
not a substitute for compiling PTX.

## Real CUDA compilation (no GPU use)

CUDA 13.x with nvcc and host compiler; explicit architecture-specific
gencode is required, not generic compute_120. Compile from this directory:

```sh
mkdir -p build-sm120a
for f in *.cu; do
    nvcc -std=c++17 -gencode arch=compute_120a,code=sm_120a -c "$f" -o "build-sm120a/${f%.cu}.o" || exit 1
done
```

On Windows use the same nvcc flags in a CUDA-enabled developer shell, compile
each .cu to its own .obj. A toolkit supporting compute_120f can alternatively
build explicitly for sm_120f; compute_121a/f targets are accepted by the guard
but need their own compiler/device verification. Do not mix generic device
passes or launch on unsupported hardware. Kernel wrappers reject non-12.0/12.1
devices; CUDA may still report no compatible kernel image if the artifact
does not match the actual GPU.

## Launch contract

Raw pointers must refer to correctly allocated non-overlapping CUDA buffers
in the current device/context, with declared row-major packed storage:
weights M*(K/128)*28 bytes (PTQ), or M*K/2 bytes (native FP4);
packed activations N*K/2 bytes; each packed scale buffer has one byte per
16 elements; output N*M float values. The FP32 PTQ comparison kernels accept
N*K float activations. K is divisible by 128 for PTQ, 64 for native MMA and
16 for activation preparation. The kernels accept partial M/N tiles; grid.y
limits are checked. Global scale must be finite and strictly positive.

The LUT is initialized in immutable-use CUDA constant storage at module
load in every context; the former ptq_init_lut entry point remains an ABI
compatible no-op. The quantizer marks a 16-element group containing a
nonfinite normalized activation with zero payload and a UE4M3 NaN scale
byte (0x7f), which callers can detect. For ordinary finite activations the
previous quantization arithmetic is unchanged. The wrappers return
asynchronous launch status; they cannot infer buffer capacities, validate
prepacked device data, or report a per-element quantization failure without
a separate caller check. The caller is responsible for synchronization and
checking asynchronous errors.

## Verification status

The RTX 5070 Ti hardware gate and eleven comparative benchmarks were
completed on 2026-12-24. See [HARDWARE_REPORT_20261224.md](HARDWARE_REPORT_20261224.md).
**Do not enable these experimental kernels in production**; the installed
PTQ1_0 backend was both faster and more accurate on the tested fixtures.

CPU tests do not exercise Tensor Cores. Hardware numerical parity, malformed activation markers, disassembly and timing are documented in the report. Broader full-model validation and device memory analysis are not established. Timing should use the same input/shape and separately report
activation quantization, kernel-only CUDA-event timing after warm-up, host
launch/guard overhead, and full end-to-end time. No speedup is claimed here.

Further two-slice activation approximation was implemented and hardware-tested in
[RESIDUAL_FP4_REPORT_20261224.md](RESIDUAL_FP4_REPORT_20261224.md): much lower
numerical error than single FP4, but still slower and less accurate than the
installed PTQ runtime; retain as reference only.

The [cooperative shared-tile experiment](COOPERATIVE_PTQ_REPORT_20261224.md)
reduced the old FP4 kernel latency by 5.6–9.8x, but remains 2.2–4.0x
slower than the installed PTQ backend. It is opt-in research only.

Actual installed runtime launch names, matched CUPTI/NCU counters and
architectural causality are recorded in [PRODUCTION_DISPATCH_REPORT_20261224.md](PRODUCTION_DISPATCH_REPORT_20261224.md).


### MMQ-like FP4 residual follow-up
See [MMQLIKE_PTQ_REPORT_20261224.md](MMQLIKE_PTQ_REPORT_20261224.md). Real SM120a I128/K256/J8,32,64 SWAR/shared experiment, fixed split-K, full correctness and N8–512 timing. Negative adoption decision: still slower than actual production PTQ1_0 and higher synthetic matrix-output error. Experimental only.


### Transient RAM2 MMA-native ternary layout
[RAM2_MMA_REPORT_20261224.md](RAM2_MMA_REPORT_20261224.md): exact 2-bit+FP16 repack in host RAM only, lane-native coalesced compact GPU layout, no global expanded W. Actual GPU parity and 1.15–1.57x residual latency improvement over prior MMQ-like FP4, but still slower and less precise vs production. No GGUF changes.


### Shared D4 Q8_1 + grouped row projections
[GROUPED_Q8_REPORT_20261224.md](GROUPED_Q8_REPORT_20261224.md): actual production DLL, signed FWHT/LoRA graph. Prefill already shares Q8; N8 misses producer because FWHT chooses 512 threads. Existing diagnostic 256 override removes redundant preparation and a joined projection prototype removes one more MMQ launch, 5.74% pair-graph wall reduction together. CUDA Graph replay and output parity verified at N8. Narrow candidate patch default off; no production edits or full-model claim.
