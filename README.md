# Experiments

Empirical LLM inference, quantization, weight-delta transfer, and architectural routing experiments on consumer GPUs.

## Index

| Experiment | Summary | Hardware | Status |
| --- | --- | --- | --- |
| [DPulse v4 on Ternary-Bonsai-2.5-27B (`PTQ1_0`)](dpulse-bonsai25-probe/README.md) | Ported `kinoyu-ai/DPulse` with `prism.hadamard`, diagnosed & fixed a `h_dev=device` corruption bug under `ggml_backend_sched`, and ran a `220K`-token `LIFT + QAD/QAT + NorMuon-Hybrid` probe (`2.17 GiB` VRAM). Live `llama-server` jumped `38.7 → 63.0 → 73.4 t/s` (`86.9 t/s` on `seq 410`, zero `Q4_0` drop); documents why sequential `K=4` still trails parallel `DFlash2-b16` (`127.6 t/s`). No adapter weights included. | RTX 5070 Ti 16 GiB (SM120) | Complete (report + scripts, no weights) |
| [Adapted Training Methods (`LIFT` + `QAD` + `QAT` + `NorMuon-Hybrid`)](training-methods/README.md) | Reusable, model-agnostic PyTorch module (`normuon_qad_qat.py`) for fine-tuning adapters on frozen quantized targets in `~2.2 GiB` VRAM (`Q4_0` block-32 STE, `NorMuon-Hybrid`, top-K teacher KL + CE, cosine warmup) plus validated hyperparameters and DPulse probe scripts. | RTX 5070 Ti 16 GiB (SM120) / CPU | Reusable module |
| [Looped Ternary-Bonsai-2.5 (`v3.1`) + `DFlash2-b16` + `HTRC v5`](looped-bonsai-dflash2-htrc/README.md) | Zero-shot `240 MB` recurrent-depth adapter (`T=2 + LoopCD`, 80 layers) on `Ternary-Bonsai-2.5-27B` accelerated with `DFlash2-b16` + multi-query `HTRC v5` (`max_q=16`). Solves **5/5** Sabi-only `Quality16` tasks + `order8` (`29K` tok) at `71–129 tok/s` (`2.5×–5.5×` faster than `Sabi + LoopRes`). | RTX 5070 Ti 16 GiB (SM120) | Complete & deployed |
| [Recurrent Depth Adapter (Retrospective)](recurrent-depth-adapter/README.md) | Archived Oct–Nov 2026 effort to train a compact recurrent-depth adapter on frozen quantized GGUF models (`+44.53 pp` on closed `Qwen3.5-2B Q4_K` transition-table test). Discontinued due to single-GPU training limits; hypothesis independently validated by `Inkling-2-Mini`, `Sabi + LoopRes`, and `Looped-Qwen3.8-27B`. | RTX 5070 Ti 16 GiB (SM120) | Archived (validated externally) |
| [Sabi-Noema-1.5 → Ternary-Bonsai-2.5-27B](sabi-to-bonsai-delta/README.md) | Transferring a fine-tune weight delta (`INT3` CUDA kernel) and `LoopRes` routing onto a ternary `PTQ1_0` 27B model — what failed, what worked, and why the 16 GiB vs 24+ GiB conclusion flips. | RTX 5070 Ti 16 GiB (SM120) | Complete (16 GiB); 24+ GiB open |

## Headline Result 1: Looped Bonsai 2.5 (`v3.1`) + `DFlash2-b16` + `HTRC v5`

On the 7 `Quality16` tasks failed by stock `Bonsai 2.5` (`0/5` Sabi-only + `order8`, `digits7`), running **`Looped Bonsai v3.1 (T=2 + LoopCD) + DFlash2-b16 + HTRC v5`** uncapped (`32K` ctx, `temp=0`, `seed=42`) on an RTX 5070 Ti 16 GiB:

- **5 / 5 Sabi-only tasks solved** (`interval` `33.5 s`, `sessions` `48.6 s`, `assignment` `24.6 s`, `ledger` `145.9 s`, `debug` `75.1 s @ 128.8 tok/s` — **2.5×–5.5× faster** than `Sabi + LoopRes`).
- **Plus `order8` (`386`) solved** (`29,041` tokens at `70.8 tok/s` under `HTRC v5`, `410.5 s`) — a task that even `Sabi + LoopRes` failed under the 8,192-token cap.
- **`~15 / 16` equivalent** in **`6.48 GB`** model weights (`~13.8 GiB` peak VRAM with `32K` ctx). Full breakdown: [`looped-bonsai-dflash2-htrc/README.md`](looped-bonsai-dflash2-htrc/README.md).

## Headline Result 2: Sabi-Noema-1.5 → Ternary-Bonsai-2.5-27B

16-task thinking suite (`temp=0`, `seed=42`, 16K context, up to 8,192 tokens/response, single run per task) on an RTX 5070 Ti 16 GiB:

| Model / Mode | Solved | Py / SQL / Logic | Total (Thinking) Tokens | Limit Hits (8,192) | Decode | Total Time | Median | Peak VRAM |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Sabi + LoopRes** (`Q3/Q4`, no MTP) | **14 / 16** | `3/3 · 3/3 · 8/10` | 46,657 (45,500) | 2 | 24.70 tok/s | 1,894.81 s | 115.02 s | 15.64 GiB |
| **Sabi** (`Q3/Q4`, no MTP) | **12 / 16** | `3/3 · 2/3 · 7/10` | 48,627 (47,346) | 2 | 40.08 tok/s | **1,215.16 s** | **66.70 s** | 15.38 GiB |
| **Bonsai + INT3** (284/400 GPU matrices, MTP 2–3) | **12 / 16** | `3/3 · 2/3 · 7/10` | 75,216 (74,207) | 4 | 50.24 tok/s | 1,518.39 s | 101.13 s | 15.62 GiB |
| **Bonsai** (`PTQ1_0`, MTP 2–3) | **9 / 16** | `2/3 · 0/3 · 7/10` | 72,739 (72,314) | 6 | **85.38 tok/s** | **857.30 s** | **43.04 s** | **9.14 GiB** |

### Key Takeaways by VRAM Class

- **On 16 GiB GPUs (e.g., RTX 5070 Ti):** Running the truncated 284-matrix `INT3` delta on top of ternary `Bonsai 2.5` **works** (`9/16 → 12/16`, `12/12` completed tasks correct), **but is not practical for daily use.** It hits the same `15.6 GiB` VRAM ceiling as `Sabi-RAM` (`Q3/Q4`), forces a `16K` context / `-ub 64` / MTP depth `2–3`, and takes **25% longer wall-clock time** than `Sabi` (`1,518 s` vs `1,215 s`) because it remains verbose (`74.2K` vs `47.3K` thinking tokens). Splitting roles is better: plain `Bonsai 2.5` for speed and long context, `Sabi` (`Q3_K`/`IQ3_S` or `Sabi-RAM`) for deep reasoning.
- **On 24+ GiB GPUs (e.g., RTX 3090 / 4090 24 GiB, RTX 5090 32 GiB):** The trade-off **changes substantially.** The full 400-matrix `INT3` delta (`9.20 GiB`) — or all 400 matrices in `INT2` compact (`6.37 GiB`, ~89% energy) — fits completely in VRAM alongside `Bonsai` (`~5.8 GiB`) with zero PCIe offload (`~12.2–15.0 GiB` total weights), leaving **`~8–11 GiB` free on 24 GiB** (`~16–19 GiB` on 32 GiB). That eliminates the 116-matrix truncation hole, restores full Adaptive MTP (`n-max=8`), `-ub 512`, and long context (`64K–256K` with HTRC v5 + Elastic KV), and lets `Bonsai + INT3/INT2` compete directly against `Sabi Q4_K_M` (no MTP) on both speed and context headroom.

See the full write-up, failed branches, SVD/quantization audits, and 3-way GGUF `F32` diff analysis in [`sabi-to-bonsai-delta/README.md`](sabi-to-bonsai-delta/README.md).

## License

Original content in this repository is licensed under the **MIT + NO CLAUDE License (MITNC-1.0)** (`SPDX-License-Identifier: LicenseRef-MITNC-1.0`). See [`LICENSE`](LICENSE) for the full text.

Third-party and derivative runtime files (such as patches against `llama.cpp` / `prismml-looped-llama.cpp` and `Bonsai-Handover.py` adapted from `Tudor-projs/bonsai-2.5-speed`) **retain their original upstream MIT licenses** and are not relicensed under MITNC-1.0. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for the complete file-to-license map and upstream license texts.
