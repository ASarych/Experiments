# Transferring Sabi-Noema-1.5 onto Ternary-Bonsai-2.5-27B via Weight Delta & LoopRes

An empirical study of whether a fine-tune weight delta ($\Delta = W_{\text{Sabi}} - W_{\text{Qwen3.8}}$) and an external recurrent-depth router (`LoopRes`) can transfer reasoning improvements from `Sabi-Noema-1.5` onto the fast ternary `Ternary-Bonsai-2.5-27B (PTQ1_0)` model without retraining or merging.

All measurements were run on a single **GeForce RTX 5070 Ti (16 GiB, SM120)**.

## 1. Models & Setup

- **Target base model:** `Ternary-Bonsai-2.5-27B` (`PTQ1_0` ternary weights with Hadamard rotation and Adaptive MTP).
- **Fine-tune source:** [`sabicap/sabi-noema-1.5`](https://huggingface.co/sabicap/sabi-noema-1.5) (revision `5124b31c9d04218c82623a0bd963a4db5e16ef99`), fine-tuned from [`Qwen/Qwen3.8-27B`](https://huggingface.co/Qwen/Qwen3.8-27B) (revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`).
- **Local `Sabi-RAM` baseline:** Official `sabi-noema-1.5-Q4_K_M.gguf` repacked in RAM at load time so outer blocks (`0–15`, `48–63`, 248 matrices) become `Q3_K` while central blocks (`16–47`), `output.weight`, norms, and router stay intact (no MTP in the official Sabi checkpoint).
- **Main quality benchmark:** 16 deterministic thinking tasks — 3 Python functions (200 unit tests each), 3 SQLite queries (50 databases each), and 10 reasoning/debugging problems (exact match). Settings: `16,384` context, `temp=0`, `seed=42`, up to `8,192` tokens per response (no separate thinking cap), single run per task. Scoring is all-or-nothing per task.

## 2. What Failed (and Why)

### 2.1 Direct merge into `PTQ1_0` ternary weights

Attempting to compute $B + D$ (ternary Bonsai weights plus the `Sabi − Qwen3.8` delta in Bonsai's Hadamard basis) and re-quantize back into `PTQ1_0` (1 FP16 scale per 128 ternary weights) failed completely across 400 matrices (measured on full `L31 K/V` + 398 sampled matrices, 273,808 blocks / 35,047,424 weights):

| Target Set | Standard `PTQ1_0` | Optimal Codes & Scale | Scale-Only Optimization |
| --- | ---: | ---: | ---: |
| Layer 31 `K` (full) | −417.28% | +0.738% | +0.738% |
| Layer 31 `V` (full) | −416.63% | +0.734% | +0.734% |
| Layer 31 `K + V` (full) | −416.96% | +0.736% | +0.736% |
| Remaining 398 matrices (sampled) | −415.60% | +0.756% | +0.756% |
| **Size-weighted 400-matrix estimate** | **−415.59%** | **+0.766%** | **+0.766%** |

- Metric is squared-error reduction: $100 \times (1 - \|R - B - D\|^2 / \|D\|^2)$, where `0%` = unmodified Bonsai and `100%` = exact delta transfer.
- Standard `PTQ1_0` requantization shifts block scales toward the largest magnitude, inflating squared error **5.17×** (`cosine = 0.0056`).
- Even mathematically optimal per-block code+scale search flipped **0 out of 35,047,424** ternary codes and only captured **0.766%** of delta energy (projection along the existing code vector).

### 2.2 Low-rank / SVD compression

Spectrum analysis on full `L31 K` and `L31 V` BF16 tensors shows the Sabi fine-tune delta is **small and full-rank**:

| Matrix | $\|W_{\text{Qwen}}\|_F$ | $\|\Delta\|_F$ | $\|\Delta\| / \|W_{\text{Qwen}}\|$ | Weights Changed | Stable Rank | Rank for 50% / 75% / 90% / 95% / 99% Energy (of 1,024) |
| --- | ---: | ---: | ---: | ---: | ---: | :---: |
| `L31 K` | 35.73 | 0.2583 | 0.723% | 79.74% | 52.1 | `149 / 376 / 640 / 783 / 954` |
| `L31 V` | 40.44 | 0.2537 | 0.627% | 76.87% | 36.7 | `106 / 319 / 600 / 758 / 951` |

At matched byte budgets, direct low-bit quantization heavily beats SVD/LoRA:

| Pair Budget | Direct Quantization (Energy Kept) | `SVD-BF16` (Energy Kept) | SVD Ranks (`K / V`) |
| ---: | --- | ---: | :---: |
| 2.3125 MiB | Ternary: **83.82%** | 44.57% | `101 / 96` |
| 2.8125 MiB | `INT2`: **89.51%** | 48.79% | `126 / 114` |
| 4.0625 MiB | `INT3`: **97.99%** | 57.23% | `189 / 157` |
| 5.3125 MiB | `INT4`: **99.54%** | 63.89% | `251 / 202` |

### 2.3 Transferring the external `LoopRes` router without Sabi weights

Repeating layers `16–47` via the external Sabi `LoopRes` router **only helped on Sabi's own fine-tuned weights**:

- **`Qwen3.8-27B UD-IQ3_S` + LoopRes** (12 tasks, 640-tok thinking cap, MTP depth 2): `9/12 → 9/12` (no gain), decode `73.32 → 45.65 tok/s`, total wall-clock `114.30 → 187.92 s` (**+64.42%**), recurrent buffer `448.88 → 673.31 MiB` (**1.50×**), virtual KV `416 → 624 MiB` (**1.50×**).
- **`Bonsai 2.5` + LoopRes** (12 tasks, 640-tok thinking cap, Adaptive MTP): `10/12 → 7/12` (regression), decode `90.03 → 51.13 tok/s`, total time `97.55 → 176.31 s`.
- **`Sabi-RAM` + LoopRes** (16 tasks, 8,192-tok cap, no MTP): **`12/16 → 14/16`** (`14/14` completed tasks correct), decode `40.08 → 24.70 tok/s`, total time `1,215.16 → 1,894.81 s`.

### 2.4 CPU / PCIe offload of the full 400-matrix `INT3` delta

- Full 400-matrix `INT3` delta file = `9,882,828,800` bytes (`9,425 MiB` ≈ `9.20 GiB`).
- Expanding `INT3` to `Q4_0` on CPU ran at **`1.24 tok/s`** (unfinished first request).
- Native CUDA kernel keeping `6,849.38 MiB` on GPU and reading `2,575.62 MiB` over PCIe ran at **`8.27 tok/s`** (`5.38 tok/s` with `LoopRes`).

### 2.5 Looking for a compact 2–3 GiB "core" subset

Delta energy is spread almost uniformly by tensor size and layer region (survey of all 848 in-block tensor pairs):

| Family | Tensors | Share of Delta Energy | `INT3` Size |
| --- | ---: | ---: | ---: |
| `MLP` (`gate` / `up` / `down`) | 192 | 69.76% | 6,630.0 MiB (70.27%) |
| `DeltaNet` | 432 | 23.34% | 2,154.9 MiB |
| `Attention` | 96 | 6.89% | 650.0 MiB |
| Block norms | 128 | 0.0019% | 0.25 MiB |

By layer region: layers `0–15` hold `25.13%`, `16–47` hold `50.57%`, and `48–63` hold `24.30%`. There is no dense 2–3 GiB core holding most of the signal. Taking all `Attention + DeltaNet` without `MLP` is `~2.7 GiB` in `INT3` (`~1.9 GiB` in `INT2`) for only `~30%` energy. A `1 GB` (`163`-tensor, `10.84%` energy after `INT3`) pilot yielded no reliable gain (`9/24 → 9/24` with thinking disabled; `10/12 → 10/12` under the 640-tok thinking cap).

*(For reference, full-400 `Q2_K` retains `90.90%` of delta energy vs `98.26%` for `Q3_K`.)*

## 3. What Worked: Native CUDA `INT3` Delta Kernel (GPU-Only Subset)

A fused CUDA kernel computes `delta_INT3 @ x_pre_fwht + bonsai_out` in registers, reading activations *before* Bonsai's Hadamard transform and permuting GDN channels at load time (no `Q4_0` expansion).

### 3.1 Short-burst speed benchmark (RTX 5070 Ti, 128-tok cap, 2 tasks)

All runs use `HTRC v5`, `Elastic KV`, context `16,384`, micro-batch `64`, Adaptive MTP depths `2` and `3`:

| Mode | LoopRes | Matrices (`INT3 / INT2`) | Delta GPU / RAM (MiB) | Avg Decode | NVML Peak (MiB) | Process RAM (MiB) |
| --- | :---: | :---: | ---: | ---: | ---: | ---: |
| `Bonsai` | no | — | — | **95.25 tok/s** | 8,825 | 6,904 |
| `Bonsai` | yes | — | — | **32.56 tok/s** | 9,298 | 7,260 |
| Exact `INT3` (PCIe) | no | `400 / 0` | `6,849.38 / 2,575.62` | **8.27 tok/s** | 15,668 | 9,475 |
| Exact `INT3` (PCIe) | yes | `400 / 0` | `6,548.75 / 2,876.25` | **5.38 tok/s** | 15,840 | 10,148 |
| Subset `6650` | no | `284 / 0` | `6,648.28 / 0.00` | **60.41 tok/s** | 15,318 | 6,900 |
| Subset `6650` | yes | `284 / 0` | `6,648.28 / 0.00` | **31.90 tok/s** | 15,865 | 7,270 |
| Subset `7000` | no | `300 / 0` | `6,999.69 / 0.00` | **62.94 tok/s** | 15,767 | 6,907 |

- `Subset 6650` keeps **284 of 400** matrices across 62 layers (`72.16%` of total `INT3` L2 energy).
- `Subset 7000` keeps **300 of 400** matrices across 63 layers (`75.84%` of total `INT3` L2 energy).

### 3.2 16-task thinking quality & wall-clock comparison

| Metric | Sabi + LoopRes | Sabi (`Q3/Q4`) | Bonsai (`PTQ1_0`) | Bonsai + INT3 (284 GPU) |
| --- | ---: | ---: | ---: | ---: |
| Solved (of 16) | **14** | **12** | 9 | **12** |
| Python (of 3) | 3 | 3 | 2 | 3 |
| SQLite (of 3) | 3 | 2 | 0 | 2 |
| Reasoning & debug (of 10) | 8 | 7 | 7 | 7 |
| Completed / Correct | `14 / 14` | `14 / 12` | `10 / 9` | **`12 / 12`** |
| Hit 8,192-tok limit | 2 | 2 | 6 | 4 |
| Total generated tokens | 46,657 | 48,627 | 72,739 | **75,216** |
| Thinking tokens | 45,500 | 47,346 | 72,314 | **74,207** |
| Decode speed | 24.70 tok/s | 40.08 tok/s | **85.38 tok/s** | **50.24 tok/s** |
| Total wall-clock time | 1,894.81 s | **1,215.16 s** | **857.30 s** | 1,518.39 s |
| Median latency | 115.02 s | **66.70 s** | **43.04 s** | 101.13 s |
| Peak GPU VRAM (whole card) | 15.64 GiB | 15.38 GiB | **9.14 GiB** | 15.62 GiB |

`Bonsai + INT3 (284)` genuinely matched `Sabi` on accuracy (`12/16`, `12/12` completed correct) and beat `Sabi` in raw decode throughput (`50.24` vs `40.08 tok/s`), rescuing `interval`, `streak`, and `ledger` where plain `Bonsai` looped to `8,192`.

## 4. Root-Cause Audit: Why `Bonsai + INT3 (284)` Remained Verbose

Although `Bonsai + INT3` decoded 25% faster than `Sabi`, it finished **25% slower in total wall-clock time** (`1,518.39 s` vs `1,215.16 s`; median `101.13 s` vs `66.70 s`) because it generated **57% more thinking tokens** (`74,207` vs `47,346`).

### 4.1 Per-task thinking token counts

On every task where plain `Bonsai` already solved the problem without hitting the `8,192` cap, the truncated 284-matrix delta actually **expanded** thinking by **1.16×–2.33×**:

| Task | Sabi | Plain Bonsai | Bonsai + INT3 (284) | Ratio vs Plain Bonsai |
| --- | ---: | ---: | ---: | ---: |
| `schedule` | 4,195 | 2,917 | **6,785** | **2.33×** |
| `binary` | 996 | 756 | **1,383** | **1.83×** |
| `mod` | 924 | 589 | **1,063** | **1.80×** |
| `route` | 2,835 | 3,276 | **5,726** | **1.75×** |
| `urn` | 595 | 466 | **743** | **1.59×** |
| `prefix` | 4,423 | 6,312 | **7,345** | **1.16×** |
| `debug` | 4,776 (✗) | 4,706 (✗) | **8,192 (limit)** | hit cap |
| `interval` | 2,283 (✓) | 8,192 (limit) | **2,949 (✓)** | rescued loop |
| `streak` | 709 (✗) | 8,192 (limit) | **6,887 (✓)** | rescued loop |
| `ledger` | 3,830 (✓) | 8,192 (limit) | **4,346 (✓)** | rescued loop |
| `sessions` | 1,195 (✓) | 8,192 (limit) | **8,192 (limit)** | still capped |

### 4.2 Direct 3-way GGUF quantization & `F32` tensor audit

To test whether missing small tensors (`RMSNorm`, `ssm_conv1d`, `ssm_a`, `dt_bias`, `lm_head`, `token_embd`) caused the overthinking, we inspected the actual GGUF headers and compared unquantized `F32` tensors across all three checkpoints:

| Tensor | Bonsai 2.5 | Sabi 1.5 (`Q4_K_M`) | Qwen 3.8 (`UD-IQ3_S`) |
| --- | --- | --- | --- |
| `token_embd.weight` | **`PTQ1_0`** (ternary!) | `Q4_K` | `Q3_K` |
| `output.weight` (`lm_head`) | **`PTQ1_0`** (ternary!) | `Q6_K` | `Q5_K` |
| `ssm_alpha` / `ssm_beta` (`in_proj_a/b`) | **`F32`** | `Q4_K` | `Q8_0` |
| Norms, `ssm_conv1d`, `ssm_a`, `ssm_dt.bias` | **`F32`** | **`F32`** | **`F32`** |

Relative L2 difference (`||A − B|| / ||Qwen3.8||`) for unquantized `F32` tensors:

| Tensor (`F32`) | Sabi − Qwen3.8 | Bonsai − Qwen3.8 |
| --- | ---: | ---: |
| `output_norm.weight` | **0.000%** | 0.499% |
| `blk.0.attn_norm.weight` | **0.012%** | 0.910% |
| `blk.31.attn_norm.weight` | **0.009%** | 0.890% |
| `blk.63.post_attention_norm.weight` | **0.001%** | 1.229% |
| `blk.0.ssm_a` | **0.007%** | 0.691% |
| `blk.30.ssm_a` | **0.013%** | 0.006% |
| `blk.0.ssm_conv1d.weight` | **0.324%** | **11.602%** |
| `blk.30.ssm_conv1d.weight` | **0.261%** | **5.558%** |
| `blk.3.attn_q_norm.weight` | **0.003%** | 0.661% |
| `blk.0.ssm_dt.bias` | **0.000%** | 0.007% |

**Interpretation:**
1. **Small `F32` norms, `ssm_a`, `dt_bias`, and `conv1d` are NOT the missing lever.** Sabi barely modified them (`0.000%–0.324%`), while Bonsai's ternary QAT shifted them by **20×–35× more** (up to `11.6%` on `conv1d`). Adding or overwriting them from Sabi would be pointless or harmful.
2. Only `in_proj_a` and `in_proj_b` (`ssm_alpha`/`ssm_beta`) moved meaningfully in Sabi (`0.671%` and `0.843%` relative delta norm; `4.57 MiB` each in `INT3`), and since they are `F32` in Bonsai they can be folded in at load time for zero extra VRAM.
3. The verbosity is therefore driven by **(a)** the **116 dropped matrices** (`27.84%` missing delta energy) causing cross-layer miscalibration, **(b)** Bonsai's ternary `output.weight` (`lm_head`) and `token_embd.weight` (neither patched in the adapter), and **(c)** the large underlying `W_Bonsai − W_Qwen` ternary QAT offset dominating Sabi's `~0.6–0.9%` fine-tune delta.

## 5. Conclusions: 16 GiB vs 24+ GiB VRAM

### On 16 GiB GPUs (e.g., RTX 5070 Ti) — Not worth it for daily use
- The 284-matrix `INT3` adapter eats `+6.5 GiB` VRAM (`15.62 GiB` peak), hitting the same ceiling as `Sabi-RAM` (`15.38–15.64 GiB`).
- It constrains the runtime to `16K` context, `-ub 64`, and MTP depth `2–3`, while losing on real wall-clock latency (`1,518 s` vs `1,215 s`).
- **Practical split on 16 GiB:** Use plain `Bonsai 2.5` (`9.14 GiB`, `85+ tok/s`, long context) for speed and long-context workflows, and quantize `Sabi` slightly further (`Q3_K` / `IQ3_S` or `Sabi-RAM`) when you want Sabi's `12/16` (or `14/16` with `LoopRes`) reasoning quality and compact thinking length.

### On 24+ GiB GPUs (e.g., RTX 3090 / 4090 24 GiB, RTX 5090 32 GiB) — This can make sense
The physics change once you no longer have to truncate the adapter to fit 16 GiB:
- **Zero truncation, zero PCIe offload:** All **400/400 `INT3` matrices (`9.20 GiB`)** — or all 400 in **`INT2` compact (`6.37 GiB`, ~89% energy)** — fit entirely in VRAM alongside `Bonsai` (`~5.8 GiB`), totaling `~15.0 GiB` (full `INT3`) or `~12.2 GiB` (`INT2`) of weights.
- **Real headroom restored:** That leaves **`~8–11 GiB` free on 24 GiB** (`~16–19 GiB` on 32 GiB), bringing back full **Adaptive MTP (`n-max=8`)**, normal micro-batches (`-ub 512`), and long context (`64K–256K` with `HTRC v5` + `Elastic KV`).
- **Structural edge over `Sabi Q4_K_M`:** Official `Sabi Q4_K_M` (`~15.5 GiB` weights) has **no MTP** and lacks ternary base compression. `Bonsai + full 400 INT3/INT2` uses comparable or fewer weight bytes while still drafting multiple tokens per step via Adaptive MTP — and leaves enough VRAM to properly test `Bonsai + full 400 INT3 + LoopRes` without starving KV cache.
- **Open hypothesis for 24+ GiB:** Whether restoring all 400 matrices (plus folding `in_proj_a/b` into Bonsai's `F32` weights, and testing an `lm_head` delta) eliminates the `1.16×–2.33×` overthinking penalty despite the underlying `W_Bonsai − W_Qwen` ternary offset.

## 6. Limitations

- Small evaluation set (`16` tasks, single deterministic run at `temp=0`, `8,192`-tok cap).
- The `INT2` compact mixed-precision mode (keeping all 400 matrices in VRAM) and full 400-matrix `INT3` on 24+ GiB hardware were **not** benchmarked on the 16-task suite.
- `output.weight` (`lm_head`) and `token_embd.weight` delta norms between `Sabi-Noema-1.5` and `Qwen3.8-27B` BF16 were not measured directly.
- Background GPU contention was audited after noticing a `KadrX` CUDA process dropping Bonsai OFF speed from `73–79 tok/s` to `32 tok/s` in an earlier pilot; all reported `Quality16-CUDA284` and `Bonsai-CUDA-INT3` numbers were collected without that contention.
