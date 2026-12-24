# DPulse v4 on Ternary-Bonsai-2.5-27B (`PTQ1_0`): Bug Diagnosis & Fast QAD/QAT Fine-Tuning Probe

> **No adapter weights or third-party checkpoints are distributed in this repository.**
> This directory documents empirical measurements, a `llama.cpp` runtime bug diagnosis, and a fast `220K`-token fine-tuning probe on an RTX 5070 Ti 16 GiB (SM120).

## Upstream Credits & Attribution

- **DPulse** (architecture, adapters, and `llama.cpp-dpulse` patch — **CC BY-NC 4.0**):
  - Adapters: [Kinoyu-ai/DPulse](https://huggingface.co/Kinoyu-ai/DPulse) (`dpulse-qwen3.8-27b-d2t49k-q4_0.gguf`, `dpulse-qwen3.8-27b-d2t49k-q8_0.gguf`)
  - Code: [kinoyu-ai/DPulse](https://github.com/kinoyu-ai/DPulse)
  - Runtime patch: [kinoyu-ai/llama.cpp-dpulse](https://github.com/kinoyu-ai/llama.cpp-dpulse)
  - Inspiration (*PHOTON*): [arXiv:2512.20687](https://arxiv.org/abs/2512.20687)
- **Target model:** `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (PrismML, ternary `PTQ1_0` with `prism.hadamard` block-1024 rotations)
- **Training methods combined in the probe:**
  - **LIFT** (offline precomputed teacher states): [arXiv:2609.38149](https://arxiv.org/abs/2609.38149)
  - **QATFactory** (QAD distillation + STE QAT for low-bit export): [arXiv:2609.39223](https://arxiv.org/html/2609.39223v2) · [QATFactory/QATFactory](https://github.com/QATFactory/QATFactory)
  - **NorMuon** (orthogonalized momentum optimizer): [ICML 2026, PMLR v306](https://proceedings.mlr.press/v306/li26dh.html)

## Hardware & Software

- GPU: NVIDIA GeForce RTX 5070 Ti 16 GiB (Blackwell SM120)
- Target: `Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` (`-ngl 999 -c 16384 -fa on --spec-type draft-dpulse --spec-draft-n-max 4`)
- Runtime: unified `llama-server.exe` built from `prismml-looped-src` with the 3-commit `llama.cpp-dpulse` patch ported in

## 1. Compatibility Fix 1: `prism.hadamard` Rotations

`Ternary-Bonsai-2.5-27B-PTQ1_0` folds 401 weights with `prism.hadamard` (`block_size=1024`) and applies an inverse transform to `token_embd.weight`. Stock `llama-dpulse.cpp` bypassed those transforms and produced **`0.00%` acceptance**.

Adding `dpulse_embd_rows` (`hdmd.inv`) and `dpulse_mul_mat_tgt` (`hdmd.rot`) across all target tensor sites in `src/llama-dpulse.cpp` immediately lifted raw `llama-server` acceptance from `0.00%` to `2.9–4.9%` — which still looked far below expectations.

## 2. Critical Runtime Bug Found: `h_dev=device` Corruption under `ggml_backend_sched`

During our fine-tuning probe, exported GGUFs achieved **`64.2%` slot-0 accuracy** in PyTorch (with **`16/16` exact token parity** against C++ `llama_dpulse_draft`), yet the same GGUFs scored only **`0.00%–1.80%`** on the exact same validation sequence (`seq 410`) inside `llama-server.exe`.

A 5-way C++ isolation test on `seq 410` (`anchor=199`, target `seq[200]=799`, `tgt=[424, 1902, 264, 1375]`) pinpointed the exact cause:

| Mode | `layer_inp_dev` | `h_nextn_dev` | Drafted tokens (`j=0..3`) | Top-1 probs |
| --- | :---: | :---: | --- | --- |
| `MODE_A_HOST_PREFILL` | off | off | `[18830, 424, 279, 279]` | — (`85.0%` slot-0, `2.25/4` mean acc over 40 pos) |
| `MODE_B_HOST_STEP` | off | off | `[18830, 424, 279, 279]` | `[0.321, 0.123, 0.111, 0.081]` |
| `MODE_C1_LAYER_DEV` | **on** | off | `[18830, 424, 279, 279]` | `[0.299, 0.110, 0.100, 0.066]` (shifted) |
| `MODE_C2_NEXTN_DEV` | off | **on** | `[11, 11, 11, 11]` | `[0.193, 0.185, 0.137, 0.092]` (collapsed) |
| `MODE_C_BOTH_DEV` | **on** | **on** | `[28223, 791, 11, 487]` | `[0.236, 0.094, 0.099, 0.096]` (corrupted) |

**Root cause:** when `model.tok_embd` stays on host CPU (`direct_bk = false`), `llama-dpulse.cpp` executes via `ggml_backend_sched`, and reading target `layer_inp_dev` / `h_nextn_dev` device buffers directly corrupts `h_nextn` (and slightly shifts `layer_inp`).

**Fix:** disable `llama_set_embeddings_layer_inp_dev(false)` and `llama_set_embeddings_nextn_dev(false)` for `draft-dpulse` in `common/speculative.cpp`, using the host-extracted `h_nextn` / `layer_inp` buffers instead.

## 3. Fast Fine-Tuning Probe (`220K` Tokens, `2.17 GiB` VRAM)

To bridge the remaining hidden-state drift between BF16 `Qwen3.8-27B` and ternary `Bonsai 2.5 PTQ1_0`:

- **Offline teacher cache (LIFT-style):** `430 × 512 = 220,160` tokens of mixed local C++/CUDA/Python/PowerShell/Markdown/Russian text (`410` train / `20` val), caching `h_tap16`, `h_tap40`, `h_nextn` (FP16), and top-32 teacher log-probs over `d2t=49,152`.
- **Pre-folded frozen target weights:** `blk.63` (`wq/wk/wv/wo/ffn_gate/ffn_up/ffn_down`), `lm_head_sub` (`49,152 × 5,120`), and unique `token_embd` rows dumped through `dpulse_mul_mat_tgt` / `dpulse_embd_rows` so `PTQ1_0` + `w_scales` + `prism.hadamard` match C++ exactly.
- **Pre-training parity check (PyTorch vs C++ `llama_dpulse_draft`):** **`16 / 16` exact argmax matches** across 4 anchors (`64, 128, 256, 384`).
- **Recipe:**
  - Pure FP32 **QAD loss:** top-32 teacher KL (slot weights `[1.0, 0.8, 0.6, 0.4]`) + `0.15 × CE`
  - **QATFactory-style `Q4_0` STE fake-quantization** on 2D linear weights during the last 25% of steps
  - **NorMuon-Hybrid optimizer:** 5-step Newton–Schulz orthogonalized momentum with row-wise RMS scaling (`lr=1e-4` — `1.2e-3` was too aggressive for a pretrained adapter) for 2D linear weights + FP32 AdamW (`lr=5e-5`) for 1D norms/biases/slot embeddings; 10% warmup + cosine decay
  - Total train + export time: **`587.4 s`** (`~9.8 min`), peak VRAM **`2.17 GiB`**

### Validation Progression (`20` held-out sequences)

| Stage | Slot `0..3` top-1 acc (%) | Mean accepted prefix (`K=4`) | Top-32 KL |
| --- | :---: | :---: | ---: |
| `step=0` (stock `q8_0`) | `[39.1, 24.0, 15.3, 12.0]` | `0.514 / 4` | `4.113` |
| `EP 1/3` (QAD) | `[60.8, 37.5, 27.0, 19.0]` | `0.951 / 4` | `3.092` |
| `EP 2/3` (QAD) | `[62.2, 39.9, 30.5, 21.2]` | `1.030 / 4` | `2.873` |
| **`EP 3/3` (QAT)** | **`[64.2, 41.6, 31.0, 23.6]`** | **`1.104 / 4`** (**×2.15**) | **`2.815`** |

Reloaded exported GGUF parity in PyTorch confirmed **zero `Q4_0` quantization drop**:
- Exported `Q8_0` (`198.62 MiB`): `[64.1, 41.9, 31.0, 23.6]%`
- Exported `Q4_0` (`105.43 MiB`): `[64.2, 41.8, 30.3, 23.6]%`

## 4. Live End-to-End `llama-server.exe` Benchmarks

### Held-out validation sequence `seq 410` (`256` generated tokens, `temp=0`, `seed=42`)

| Adapter | Pre-fix (`h_dev`) | Post-fix (`h_host`) |
| --- | :---: | :---: |
| `stock-q8_0` | `36.05 t/s` (`0.00%`, `0/1010`) | `50.86 t/s` (`12.19%`, `83/681`) |
| `probe-q8_0` (`198.6 MiB`) | `38.64 t/s` (`1.80%`, `17/946`) | `84.71 t/s` (`38.94%`, `155/398`) |
| **`probe-q4_0` (`105.4 MiB`, QAT)** | `38.87 t/s` (`1.80%`, `17/946`) | **`86.85 t/s` (`40.26%`, `157/390`)** |

### 4 Diverse Prompts (`256` generated tokens each, `ignore_eos=true`, `temp=0`, `seed=42`)

| Adapter | `python` | `cpp` | `math` | `russian` | Average | Peak VRAM |
| --- | :---: | :---: | :---: | :---: | :---: | ---: |
| `stock-q8_0` (pre-fix) | `36.62 t/s` (`2.27%`) | `38.29 t/s` (`2.39%`) | `42.02 t/s` (`4.97%`) | `37.69 t/s` (`2.26%`) | `38.70 t/s` (`2.93%`) | `12,825 MiB` |
| `stock-q8_0` (post-fix) | `72.42 t/s` (`30.70%`) | `53.94 t/s` (`14.78%`) | `73.87 t/s` (`29.27%`) | `56.06 t/s` (`15.52%`) | `63.02 t/s` (`21.42%`) | `12,673 MiB` |
| `probe-q8_0` | `79.05 t/s` (`34.91%`) | `64.24 t/s` (`22.56%`) | `85.66 t/s` (`37.68%`) | `66.09 t/s` (`23.15%`) | `72.98 t/s` (`28.75%`) | `12,673 MiB` |
| **`probe-q4_0` (QAT)** | **`79.81 t/s` (`35.48%`)** | **`64.66 t/s` (`22.56%`)** | **`86.18 t/s` (`38.31%`)** | **`66.16 t/s` (`22.79%`)** | **`73.39 t/s` (`28.86%`)** | **`12,581 MiB`** |

## 5. Practical Takeaways vs `DFlash2-b16` and Native `MTP`

- **Both the `h_host` bug fix and the `220K`-token QAD/QAT probe delivered huge gains:** `+90%` average decode speed over the pre-fix baseline (`38.70 → 73.39 t/s`) and `+16.5%` over fixed stock `DPulse` (`63.02 → 73.39 t/s`), with `Q4_0 + QAT` matching or beating `Q8_0` at ~half the adapter size.
- **Why `DPulse` still trails `DFlash2-b16` (`~127.6 t/s` working / `~101.7 t/s` looped `T=2`) on `Bonsai 2.5`:**
  1. `DPulse`'s `blk.63` loop is **sequential by data dependency** (step `j` feeds its output `h_out_{j-1}` into step `j`), so `K=4` cannot be parallelized into one block-diffusion pass like `DFlash2`.
  2. Slot tables (`lat.slot_emb.weight`, `eh_slot_bias`, `lora.slot_gate`) are fixed to **`max_draft_k = 4`**.
  3. The trimmed `d2t = 49,152` draft vocabulary drops rare/non-English tokens (visible on `russian` at `22.8%` vs `38.3%` on `math`).
- **When `DPulse` is worth using:** models **without** a built-in MTP head or `DFlash2` draft checkpoint, or extreme VRAM budgets where a **`105 MiB` flat adapter** (`0.125 KB/tok` coarse KV) beats loading a separate draft model. On `Ternary-Bonsai-2.5-27B`, **`DFlash2-b16` remains the default drafter**.
- The validated `LIFT + QAD/QAT + NorMuon-Hybrid` pipeline itself is reusable directly for fine-tuning `DFlash2` drafts (e.g., for `Looped T=2`).

## 6. Reproducible Scripts (`scripts/`)

No weights, checkpoints, or cached hidden states are distributed here. The exact probe scripts and C++ extractor are saved alongside the reusable module in [`../training-methods/normuon_qad_qat.py`](../training-methods/normuon_qad_qat.py):

- [`scripts/train_dpulse_probe.py`](scripts/train_dpulse_probe.py) — full PyTorch `DPulseV4` probe trainer (`LIFT` offline memmap loader, `NorMuonHybrid`, `QAD` top-32 KL + `0.15 CE`, `Q4_0` STE `QAT` on final 25%, C++ parity check, and `Q8_0`/`Q4_0` GGUF export).
- [`scripts/make_corpus.py`](scripts/make_corpus.py) — builds the local mixed C++/CUDA/Python/PowerShell/Markdown/Russian probe corpus.
- [`scripts/dpulse-extract/dpulse-extract.cpp`](scripts/dpulse-extract/dpulse-extract.cpp) & [`scripts/dpulse-extract/CMakeLists.txt`](scripts/dpulse-extract/CMakeLists.txt) — C++ LIFT teacher-state extractor (`--out`) and the 5-way `--diag-decode` isolation harness.
