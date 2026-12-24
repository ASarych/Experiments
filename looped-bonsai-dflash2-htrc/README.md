# Looped Ternary-Bonsai-2.5-27B (`v3.1`) + `DFlash2-b16` + `HTRC v5` on 16 GiB RTX 5070 Ti

Empirical evaluation and CUDA runtime integration of **`sliderforthewin/Looped-Qwen3.8-27B` (`v3.1/ckpt_200`, `240 MB` recurrent-depth adapter)** attached zero-shot onto **`Ternary-Bonsai-2.5-27B-PTQ1_0` (`5.94 GB`)**, accelerated with **`Bonsai25-DFlash2-b16` (`Q4_K_M`, `1.09 GB`)** and multi-query **`HTRC v5` (`max_q=16`)** sparse attention on a single **NVIDIA GeForce RTX 5070 Ti (16 GiB, SM120)**.

> **Headline:** At `T=2 + LoopCD-Hidden` (80 effective layers, `6.48 GB` merged GGUF), **`Looped Bonsai + DFlash2-b16 + HTRC v5`** solved **all `5 / 5`** `Quality16` tasks that stock `Bonsai 2.5` failed (`0/5`) and previously only `Sabi-Noema-1.5 + LoopRes` could solve — **2.5×–5.5× faster** (`79.8–128.8 tok/s` vs `24.7 tok/s`) — **plus `order8` (`386`, `29,041` tokens at `70.8 tok/s` under `HTRC v5`)**, which even `Sabi + LoopRes` failed under the 8,192-token cap.

---

## 1. Stack & Engineering Fixes

Starting from [`bhodgens/prismml-looped-llama.cpp`](https://github.com/bhodgens/prismml-looped-llama.cpp) (branch `looped-qwen35`, commit `c45a9a0`), building on Windows MSVC 19.51 + CUDA 13.2 (`sm_120a`) and unifying with `DFlash2-b16` + `HTRC v5` required five surgical fixes:

1. **CUDA / MSVC build fixes:**
   - `mmvq-ptq1_0.cuh:420`: `ptq1_0_pt_hoist_enabled()` (`__host__`) was called inside `__global__ mul_mat_vec_ptq1_0_pt`; passed `const bool hoist_on` from the host launcher.
   - `src/llama-kvq-store.h`: added `#ifdef _MSC_VER` wrappers around `__popcnt64` / `_BitScanForward64` for GCC `__builtin_popcountll` / `__builtin_ctzll`.
2. **Clean 64-block GGUF merge (`Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf` base):**
   - The stock `-mtp.gguf` carries `block_count=65` (64 trunk + old `blk.64` MTP head). Stripped `blk.64.*`, set `qwen35_looped.block_count=64`, and placed the calibrated `Q4_0` MTP head at `blk.112.*` (`64 + 48 = 112` trunk slots + 1 MTP slot = `113` total; merged size `6,478,667,808 B`).
   - Always launch with **`-ngl 999`** (never `-ngl 99`, which leaves 14 expanded loop slots on CPU).
3. **`DFlash2-b16` support on `qwen35_looped`:**
   - Restored the 8 missing lines in `src/models/dflash.cpp` (`load_tensors_layers_base`) that load the 20 DFlash2 dynamic-conv tensors (`blk.{0..4}.{attn,ffn}_conv_{base,proj}`) when `variant == VARIANT_DFLASH2`.
   - Set `LLAMA_DFLASH_DEV=0` so `dflash.cpp` consumes `qwen35_looped`'s `res->t_h_capture` via host embedding rows instead of asserting on an unwired device buffer.
4. **Multi-query `HTRC v5 (max_q=16)` port:**
   - Ported `fattn-htrc.cuh` (extended to handle `Q->ne[1] = 1..16` for speculative verification blocks) + hooks in `fattn.cu`, `fattn.cuh`, and `ggml-cuda.cu` (`properties_changed || ggml_cuda_htrc_consume_dirty()`).
   - Configured with `LLAMA_HTRC=1`, `page=64`, `sink=128`, `mid=8192`, `recent=1024` (exact FlashAttention below `9,344` tokens; automatic sparse HTRC above `9,344` tokens).
5. **1-head MTP M-RoPE rollback fix + cross-request slot hygiene:**
   - Added `llama_memory_seq_rm(mem_dft, seq_id, trim_pos, -1)` in `common/speculative.cpp` (`draft_impl`) when `!chain_heads`, eliminating `for M-RoPE, it is required: X < Y` errors (`mrope_err=0`). Even after fixing rollback, 1-head MTP acceptance on `T=2` remained `~2%` (`27.6 tok/s`), whereas **`Bonsai25-DFlash2-b16` achieved `33–60%` acceptance (`mean len = 3.5–4.5`)** and became the default drafter.
   - Passed `--slot-prompt-similarity 1.0` to avoid partial LCP sequence-trim asserts on `qwen35_looped` GDN state.

---

## 2. Depth Scaling & Drafter Comparison (RTX 5070 Ti, SM120)

- **FlashAttention (`-fa on`) on SM120:** unlike V100 (`docs/looped-deployment.md`), **SM120 (RTX 5070 Ti) showed zero repetition walls** with `-fa on` across `T=2` and `T=3`.
- **Base speed vs depth (no drafter, `q8_0/q4_0` KV, 3 thinking prompts):**

| Config | Score | Total Tokens (Δ vs `T=1`) | Avg Decode | Peak VRAM | Rep. Wall |
| --- | :---: | ---: | ---: | ---: | :---: |
| `T=1` Stock (no drafter) | `3/3` | `8,158` | `95.04 tok/s` | `9,841 MiB` | No |
| `T=2 + LoopCD` (no drafter) | `3/3` | `6,766` (**−17.1%**) | `62.01 tok/s` | `9,603 MiB` | No |
| `T=3 + LoopCD` (no drafter) | `3/3` | `8,052` (−1.3%) | `47.88 tok/s` | `9,677 MiB` | No |

- **Adding `DFlash2-b16` + `HTRC v5 (max_q=16)` at `T=2 + LoopCD` (2 reasoning prompts + 11K needle):**

| Config (`T=2 + LoopCD + HTRC v5`) | Avg Decode | 11K Needle (`10,746` tok) | `HTRC v5` | Peak VRAM |
| --- | ---: | --- | :---: | ---: |
| `T=2` + MTP (fixed rollback) | `27.64 tok/s` (`acc 1.7–2.0%`) | `VERIFY-CODE=91357`, `pp=1238`, `tg=16.2` | **Active** | `11,222 MiB` |
| **`T=2` + `DFlash2-b16` (`n=7, beam=2, lookup=1`)** | **`103.58 tok/s` (`acc 47.3–47.7%`, `len 4.3`)** | **`VERIFY-CODE=91357`, `pp=1111`, `tg=48.0`, `acc 50.0%`** | **Active (`max_q=16`)** | **`13,834 MiB`** |

---

## 3. `Quality16` Sabi-Only Showdown (Uncapped `32K` Context)

In [`../sabi-to-bonsai-delta/README.md`](../sabi-to-bonsai-delta/README.md), stock `Bonsai 2.5` solved `9 / 16` tasks and failed `7`: five tasks solved by `Sabi + LoopRes` (`interval`, `sessions`, `assignment`, `ledger`, `debug`) plus two tasks (`order8`, `digits7`) where even `Sabi + LoopRes` hit the `8,192`-token cap.

We tested **`Looped Bonsai v3.1 (T=2 + LoopCD) + DFlash2-b16 + HTRC v5`** (`temp=0`, `seed=42`, thinking ON, `-c 32768`, **no artificial `max_tokens` cap**) on all 7 failed tasks:

| Task | Ref | Stock Bonsai (`T=1`) | Sabi (`Q4/Q3`) | Sabi + LoopRes | **`Looped Bonsai T=2 + DFlash2 + HTRC v5`** |
| --- | :---: | :---: | :---: | :---: | --- |
| **`interval`** (Python, 200 tests) | `200/200` | ✗ Cap (`102.8 s`) | ✓ (`61.4 s`) | ✓ (`106.9 s`) | **✓ `200/200` — `33.5 s`** (`2,844 tok`, `87.3 tok/s`) |
| **`sessions`** (SQLite, 50 tests) | `50/50` | ✗ Cut (`106.4 s`) | ✓ (`36.3 s`) | ✓ (`177.2 s`) | **✓ `50/50` — `48.6 s`** (`3,850 tok`, `79.8 tok/s`) |
| **`assignment`** (Combinatorics) | `76` | ✗ Cap (`100.2 s`) | ✓ (`82.1 s`) | ✓ (`136.0 s`) | **✓ `76` — `24.6 s`** (`2,138 tok`, `88.0 tok/s`) |
| **`ledger`** (SQLite, 50 tests) | `50/50` | ✗ Cap (`100.5 s`) | ✓ (`101.9 s`) | ✓ (`130.4 s`) | **✓ `50/50` — `145.9 s`** (`11,466 tok`, `79.0 tok/s`, **`HTRC v5`**) |
| **`debug`** (`lower_bound`) | `16` | ✗ `20` (`49.9 s`) | ✗ `26` (`119.0 s`) | ✓ `16` (`185.9 s`) | **✓ `16` — `75.1 s`** (`9,621 tok`, **`128.8 tok/s`**, `acc 59.7%`, **`HTRC v5`**) |
| **`order8`** *(unsolved by Sabi)* | `386` | ✗ Cap (`103.3 s`) | ✗ Cap (`205.0 s`) | ✗ Cap (`332.7 s`) | **✓ `386` — `410.5 s`** (`29,041 tok`, **`70.8 tok/s`**, **`HTRC v5`**) |
| **`digits7`** | `687` | ✗ Cap (`106.4 s`) | ✗ Cap (`204.1 s`) | ✗ Cap (`332.3 s`) | ✗ Hit `32K` ctx (`32,665 tok`, `83.0 tok/s`, `394.0 s`) |
| **Score on 5 Sabi-only tasks** | **5** | **0 / 5** | **4 / 5** | **5 / 5** | **5 / 5 (+ `order8` = `6 / 7`!)** |

### Why Raw `tok/s` Is Lower Than `T=1 + DFlash2` (`80–129` vs `~171 tok/s`)

1. **80 effective layers instead of 64:** looping layers `24–39` twice plus `WorkspaceEntry`, `CrossPassMixer`, and core/coda LoRAs makes each target step ~**1.53×** heavier (`95.0 → 62.0 tok/s` without drafter).
2. **`T=1`-trained drafter:** `Bonsai25-DFlash2-b16` was trained on `T=1` hidden states (`52–77%` accept), so on `T=2 + LoopCD` acceptance is slightly lower (`33–60%`), plus ~`3–5%` overhead from `LLAMA_DFLASH_DEV=0` host copies.
3. **Long-context attention at `11K–29K`:** even with `HTRC v5` capping attention at `<= 9,344` tokens, long-trace decode settles around `70–83 tok/s`.

### Practical Takeaway

- For **16 GiB consumer GPUs**, `Ternary-Bonsai-2.5-27B` + `Looped-Qwen3.8-27B v3.1` + `DFlash2-b16` + `HTRC v5` completely supersedes the `15.6 GiB` `Sabi` / `INT3-delta` compromises: **`6.48 GB` model weights, `~13.8 GiB` peak VRAM with `32K` context, `5/5` on all Sabi-only tasks + `order8` (`~15/16` equivalent), and 2.5×–5.5× faster wall-clock time-to-answer.**
- Keep two modes side-by-side:
  - **Fast mode (`T=1 + DFlash2-b16 + HTRC v5`, `~171 tok/s`):** everyday coding and chat.
  - **Looped mode (`T=2 + LoopCD + DFlash2-b16 + HTRC v5`, `~80–129 tok/s`):** hard reasoning, debugging, SQL/algorithms, and long thinking traces.

---

## 4. Runtime Files & Licensing (`runtime/`)

Source patches, CUDA kernel, and runtime proxies are included in [`runtime/`](runtime/) (no binaries or `.gguf` weights):

| File | Purpose | License |
| --- | --- | --- |
| [`runtime/prismml-looped-c45a9a0-cuda-dflash2-htrc.patch`](runtime/prismml-looped-c45a9a0-cuda-dflash2-htrc.patch) | 7-file unified patch against `bhodgens/prismml-looped-llama.cpp@c45a9a0` (CUDA/MSVC fixes, DFlash2 conv tensors, MTP M-RoPE rollback, HTRC v5 hooks) | **MIT** *(upstream preserved)* |
| [`runtime/Bonsai-Handover.py`](runtime/Bonsai-Handover.py) | Hardware-agnostic OpenAI compaction & thinking-handover proxy (adapted from `Tudor-projs/bonsai-2.5-speed/launch/bonsai.py`) | **MIT** *(upstream preserved)* |
| [`runtime/fattn-htrc.cuh`](runtime/fattn-htrc.cuh) | Multi-query `HTRC v5 (max_q=16)` CUDA sparse-attention kernel | **MITNC-1.0** |
| [`runtime/Bonsai-DeepThink-Handover.py`](runtime/Bonsai-DeepThink-Handover.py) | 4-branch parallel DeepThink + Handover + two-stage early-stop orchestrator | **MITNC-1.0** |
| [`runtime/reexport_clean_looped_bonsai.py`](runtime/reexport_clean_looped_bonsai.py) | Clean 64-block + `blk.112` MTP GGUF merge wrapper | **MITNC-1.0** |
| [`runtime/Llama-Fast.ps1`](runtime/Llama-Fast.ps1) | Unified launcher (`working`, `deepthink`, `looped`, etc.) | **MITNC-1.0** |

See [`../THIRD_PARTY_LICENSES.md`](../THIRD_PARTY_LICENSES.md) for full upstream license texts.

---

## 5. Prompt-Prefix Caching (`ws40`)

The opt-in checkpoint fix completed the shared-prefix regression test on Looped Bonsai + DFlash2-b16 + HTRC v5 on RTX 5070 Ti. The two repeat requests reused more than 10K tokens each and produced the same eight greedy tokens as their cache-disabled controls. See [the patches, activation options, and GPU results](TASKS.md).
