# Recurrent Depth Adapter (Archived — Hypothesis Independently Validated)

> **Status:** Discontinued as a standalone training project (Oct–Nov 2026). The core architectural hypothesis was **independently validated and shipped** by the open-source ecosystem via native recurrent-depth models (`Inkling-2-Mini`), loop-capable checkpoints (`Sabi-Noema-1.5` + `LoopRes`), and drop-in recurrent adapters (`sliderforthewin/Looped-Qwen3.8-27B` `v3.1`), which we subsequently benchmarked on `Ternary-Bonsai-2.5-27B` in [`../looped-bonsai-dflash2-htrc/`](../looped-bonsai-dflash2-htrc/README.md).

## Original Hypothesis

Instead of spending thousands of verbose Chain-of-Thought (`<think>`) tokens on a frozen, aggressively quantized 27B model (such as `Qwen3.5/3.8` or 1.76-bit `Ternary-Bonsai-2.5`) on a single **16 GiB consumer GPU**, attach a **compact recurrent-depth adapter** around middle transformer blocks:

- **Frozen quantized backbone:** zero base-weight duplication; base model stays packed in low-bit GGUF.
- **Exact `T=1` identity baseline:** at one pass, behavior matches the stock model bit-for-bit; extra depth (`T=2, 3, ...`) is toggled at runtime.
- **Cache-safe per-pass state isolation:** distinguish native KV/GDN token history from per-pass recurrent slots so repeated layer visits do not corrupt recurrent state.
- **Resource-constrained adapter training:** compute input gradients (`dX`, no `dW`) through frozen packed GGUF weights and train only the compact adapter parameters.

## Verified Local Milestones (Oct–Nov 2026)

All experiments were conducted locally under single-GPU (16 GiB RTX 5070 Ti) constraints, preserving both positive and negative outcomes:

1. **Frozen GGUF `dX` Backward & Adapter-Only Training Path (2026-10-13):**
   - Implemented row-tiled CPU VJP (`dX`, no `dW`) through frozen packed `Q4_0` weights plus adapter-only coordinate-gradient updates (`8/8` local tests PASS).
   - On a synthetic teacher-imitation task, a two-loop recurrent adapter trained through frozen packed `Q4_0` weights reduced held-out MSE from `0.00752` to `0.00023` (mechanics proof only, not full LLM training).
2. **Closed Held-Out Hidden-Recurrence Test on Frozen Packed `Qwen3.5-2B Q4_K` (2026-10-25 — Strongest Local Positive Result):**
   - Evaluated on `256` held-out synthetic transition-table cases (`32` unseen transition tables × `8` states) requiring simultaneous `T / T² / T³` state prediction:
     - Trained recurrent **`R994`**: **`133 / 256` (`51.95%`)** solved all three targets.
     - Trained non-recurrent **`S994`**: **`19 / 256` (`7.42%`)**.
     - Paired gain: **`+44.53 pp`** (table-bootstrap 95% CI: **`[+36.72, +52.73] pp`**; frozen neutral control `R_CP0`: `0 / 256`; saved-only machine audit: **PASS**).
   - Scope note: proved genuine latent-recurrence leverage through a frozen quantized `Qwen3.5-2B` backbone on multi-step synthetic state transitions, not general benchmark superiority.
3. **Preserved Negative & Unfinished Results (2026-10-15 – 2026-11-14):**
   - *Blender BridgeV2 pilot (2026-10-15):* non-recurrent `S` outperformed early `R2` (`49/96` vs `45/96` at 64 updates; `17/24` vs `13/24` on dev at 256 updates).
   - *Equal controller-call budget (2026-10-13):* synthetic functional-compensation tests showed no depth advantage when controller calls were matched.
   - *Training-free Hadamard prototype (2026-10-30) & cache-state contract (2026-11-14):* designed per-loop KV/GDN vs last-loop KV contracts, left unrun at 27B scale.

## Why Development Stopped

1. **Compute bottleneck:** Scaling from synthetic `2B` probes to a general-purpose `27B` reasoning adapter (requiring multi-stage SFT + GSPO/RLVR over long reasoning traces) is impractical on a single 16 GiB consumer GPU.
2. **Independent validation by the ecosystem:** While our local training effort was resource-blocked, the exact architectural direction materialized in production-quality releases:
   - Native recurrent-depth architectures (e.g., `Inkling-2-Mini`),
   - Loop-capable 27B fine-tuned checkpoints (`Sabi-Noema-1.5` + `LoopRes`),
   - And **`sliderforthewin/Looped-Qwen3.8-27B` (`v3.1`)** — a `240 MB` (`62.8M`-parameter, `0.23%`) `gated_workspace` recurrent-depth adapter with `T=1` identity, per-pass KV/GDN slots, and `LoopCD-Hidden` that attaches **zero-shot** to frozen `Ternary-Bonsai-2.5-27B`.

Rather than duplicating expensive RLVR training on 16 GiB hardware, we shifted focus to **runtime integration and acceleration** — combining `Looped-Qwen3.8-27B v3.1` on `Ternary-Bonsai-2.5-27B` with `Bonsai25-DFlash2-b16` and `HTRC v5` sparse attention on CUDA. See [`../looped-bonsai-dflash2-htrc/README.md`](../looped-bonsai-dflash2-htrc/README.md) for the live results (`5/5` on all Sabi-only `Quality16` tasks + `order8` solved at `71–129 tok/s` in `6.5 GB` model weights).
