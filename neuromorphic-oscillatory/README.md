# Neuromorphic & Oscillatory Adapters — Two-Tier Hypothesis Pre-Registration

> **Status: Open Hypothesis / Pre-Registration.**
> No GPU runs, training, or empirical claims have been made yet. Kept on a dedicated branch separate from completed empirical reports on `main`.

## Core Idea

Instead of trying to rebuild an entire spiking LLM from scratch, split biologically inspired dynamics into **two sharply separated experimental tiers** — starting with the cheap, physics-structured hypothesis that can be falsified in hours on an RTX 5070 Ti 16 GiB (SM120), and gating the riskier event-driven/equilibrium ideas behind strict math & GPU-sparsity checks.

---

## Track A — High-Signal, Fast Falsification: Oscillatory Residual Adapters

Add a lightweight **second-order damped/coupled oscillator state** `(u, v)` to a frozen backbone (displacement `u`, velocity `v`):

```text
v += dt * (alpha * (drive + coupling) - g(u, v))
u += dt * v
```

In ML terms, this is a **compact second-order state-space / momentum residual** that carries phase and velocity across sequential steps — much richer than a memoryless residual adapter at the same parameter budget.

### Sub-hypothesis A1: `MiniMax H3 → KVAE 3.0` Temporal Coherence (Fastest Test)
- **Setup:** Existing 30-clip × 21-frame KVAE adapter testbed (`~750K` trainable parameters, frozen decoder).
- **Controls:**
  1. No-adapter baseline
  2. Matched-parameter standard residual / LoRA adapter
  3. Oscillatory adapter with **dynamics disabled** (`dt = 0` / persistent state reset per frame)
  4. Persistent oscillatory adapter across latent frames
- **Metrics:** PSNR on held-out movie clips & H3 generations, **inter-frame temporal flicker / error**, motion vs. static clips, VRAM, and wall-clock step time.
- **Kill-gate:** Drop if inter-frame temporal error and PSNR do not beat matched-parameter static adapter + reset-state control outside run-to-run noise.

### Sub-hypothesis A2: Oscillatory State Across Recurrent Depth Passes (`T = 2..N`)
- **Setup:** Attach zero-initialized oscillatory residual (`u = 0, v = 0`) between recurrent depth passes (e.g., `Looped` / `Inkling 2 Mini`) — preserving exact pretrained behavior at initialization.
- **Controls:** Same parameter budget plain residual/gate, reset vs. persistent state, coupling/damping/frequency-band ablation.
- **Kill-gate:** Drop if KL/perplexity/reasoning accuracy does not beat a matched-parameter first-order residual at equal pass budget `T`.

### Sub-hypothesis A3: Few-Step Video DiT (`MiniMax H3`, 4/8 Steps)
- **Only after A1 shows standalone signal.** Reproduce published oscillator principle (`TBC`) via distillation on a frozen backbone vs. matched-parameter LoRA before combining with `HTRC` (factorial ablation). Note: 16 GiB VRAM is tight for DiT distillation; no public TBC adapter code/weights were found.

---

## Track B — High-Bar Exploratory Gates: Event-Driven, Sigma-Delta & Equilibrium Dynamics

These ideas are mathematically clean, **but risk failing on real dense Tensor Core GPUs** without retraining. Each is gated strictly before any CUDA kernel investment:

| Sub-hypothesis | Mechanism | Required Pre-CUDA Gate | Kill-Gate (Stop if…) |
| --- | --- | --- | --- |
| **B1. Exact Sigma-Delta** | `y_new = y_old + W * (x_new - x_old)` with accumulated preactivations. | Measure real activation delta sparsity on frozen recurrent/MoE traces (exact arithmetic equivalence ≠ sparse deltas!). | Real channel delta sparsity `< 80–90%` (dense SM120 Tensor Core GEMM wins over sparse gather/scatter). |
| **B2. Event-Driven Dependency Graph** | Versioned partial updates across MoE/attention blocks. | Correctness vs. exact baseline (MoE routing + KV/conv cache commits intact); avoid per-event PCIe round trips. | Routing flips or cache skew breaks output parity, or launch overhead wipes out compute savings. |
| **B3. Predictive Coding / Equilibrium Solvers** | Local residual `e_i = x_i - F_{i-1}(x_{i-1})` or Picard / Anderson / Broyden fixed-point solvers on recurrent blocks. | CPU math reference first, then logits/KL/perplexity vs. trained finite-depth output `T=2/3`. | Fixed point diverges from finite-depth trained distribution, or requires more total FLOPs than `T=2/3`. |
| **B4. DMD / Koopman / Jacobian Analysis** | Identify slow/stable modes of hidden-state trajectories across tokens/passes. | Diagnostic only — analytic regression is calibration, not proof of training-free conversion. | Spectrum shows no dominant low-rank slow subspace usable for cross-token transfer. |

## Upstream References

- **TBC** (biological oscillatory dynamics for few-step video generation): https://www.tbc.co/post/biological-oscillatory-dynamics-maintain-quality-in-few-step-video-generation
- **coRNN**: [arXiv:2010.00951](https://arxiv.org/abs/2010.00951) · **BioOSS**: [arXiv:2510.10790](https://arxiv.org/abs/2510.10790)
- **Oscillatory neurons**: [arXiv:2410.13821](https://arxiv.org/abs/2410.13821) · **Traveling waves**: [arXiv:2309.08045](https://arxiv.org/abs/2309.08045)
- **Deep Equilibrium Models**: [arXiv:1909.01377](https://arxiv.org/abs/1909.01377) · **SDLLM**: [arXiv:2604.16475](https://arxiv.org/abs/2604.16475)
- **SpikeZIP-TF**: https://github.com/Intelligent-Computing-Research-Group/SpikeZIP_transformer
- **SpikedAttention**: https://github.com/sangwoohwang/SpikedAttention
- **SpikeLLM**: https://github.com/Xingrun-Xing2/SpikeLLM
- Source research note: `ASarych/recurrent-depth-adapter` commit `6b77f21` (`docs/research/neuromorphic-oscillatory-adapters.md`)

## Experimental Discipline

1. CPU mathematical reference first.
2. Real activation traces, delta sparsity, routing overlap, stability, and state memory.
3. CUDA performance only after clearing Track A/B gates — measured at matched compute and quality on RTX 5070 Ti 16 GiB (SM120) / Ryzen 7 2700.
