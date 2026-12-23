# GLM-5.4-inspired Looped Bonsai experiments

Status: PROPOSED / NOT IMPLEMENTED / NOT BENCHMARKED (2026-12-23).
Base: 6a4cf5873703c0a784e8333c2142a0dde9d77142.
Sources: https://huggingface.co/zai-org/GLM-5.4 ; ../looped-bonsai-dflash2-htrc/README.md ; ../looped-bonsai-dflash2-htrc/runtime/fattn-htrc.cuh.
GLM mechanisms are hypotheses from the architectural discussion, not a verified source-code port. Before implementation pin upstream GLM and Looped llama.cpp revisions and inspect exact forward/cache semantics.

## Baseline
RTX 5070 Ti 16 GiB, Ternary-Bonsai-2.5-27B PTQ1_0, Looped-Qwen3.8 v3.1 ckpt_200, layers 24–39 repeated, T=2, 80 effective layers, WorkspaceEntry/CrossPassMixer/LoopCD, DFlash2-b16, HTRC v5 max_q=16. Preserve original weights and semantics in control. Reported 62.01 tok/s without drafter, 103.58 tok/s with DFlash2 in separate tests. Do not treat these as matched baselines.

## P0 — Cross-pass HTRC index reuse (no training)
Inspect whether HTRC page selection is independently performed for each repeated attention layer and query. Cache selected page IDs (not K/V or attention output) from pass 1; use pass-2 Q and its own K/V to recompute attention. Compare independent selection, unconditional reuse, and adaptive reuse (query drift or score margin; account for guard cost). Preserve sink/recent/exact regions and causal masks. Key by sequence, physical layer, token position, query/head mapping and cache generation; invalidate on rollback, eviction, slot reuse, or changed page mapping. Handle speculative verification Q=1..16 independently. Never share GDN state by implication. Measure selection time, attention time, overlap/recall against independent pass 2, logits divergence and end-to-end speed. Reject if quality regresses or net speed gain disappears.

## P1 — Hybrid KV cache
Audit actual per-pass KV allocation and GDN state first. Test pass-1 global KV plus pass-2 local window (128/256/512/1024), against independent full pass caches. Define non-overlapping local/global positions or explicitly document duplicate-position semantics; preserve RoPE, causal masks and rollback. Separate experiments for KV storage sharing versus changed attention semantics. No assumption of equivalence; adaptation may be necessary. Measure bytes by layer and pass, peak VRAM, long-context retrieval and throughput. Do not conflate theoretical ~50% savings for two equal full loop KV caches with whole-model VRAM or GDN memory.

## P2 — Gated progressive updates
Inspect actual CrossPassMixer and LoopCD equations and GLM gate placement. Preserve baseline mixer and contrastive update. Test identity-equivalent gate control first, then fixed scalar, token-wise learned gate, optionally channel-wise gate. Freeze base weights; train only added parameters if needed, with held-out validation. Separate gate-only and gate+LoopCD ablations. Record hidden-state norms, divergence, repetition, task accuracy and training cost. Do not claim GLM-equivalent implementation without source verification.

## P3 — Fused loop operations
Profile WorkspaceEntry, CrossPassMixer, LoopCD and LoRA overhead; fuse only compatible operations after profiling. Compare identical arithmetic and precision against unfused reference, including speculative batches and T=1/2/3. Measure launches, memory traffic, GPU time, logits and output agreement. This is a local engineering opportunity, not a verified GLM kernel transfer.

## Evaluation protocol
- Pin commits, model hashes, launch flags, seeds, context, KV types, GPU clocks and software versions. Reproduce baseline first.
- Test T=1/2/3, drafter off/on, Q=1/4/8/16, 8K/16K/32K/128K/256K where memory permits. HTRC activates above 9344 tokens in reported configuration.
- Same prompts and token budgets for every comparison; full Quality16 rerun (not inferred 15/16), needle retrieval at multiple positions, coding/SQL, long reasoning, repetition, multi-request and rollback checks. Report capped/uncapped separately.
- Report prefill, decode, TTFT, wall time, acceptance, peak VRAM, per-kernel timings and correctness. Repeat performance runs >=3; report median and range.
- Proposed P0 screening gate: >=5% end-to-end decode gain on long contexts with no task-score loss and no cache/rollback failures; inspect logits and retrieval even if score unchanged. P1: meaningful measured memory reduction without task/retrieval regression. P2: held-out quality improvement at matched budget. P3: numerical parity within declared tolerance and positive net gain.
- Keep each change independently switchable, default off. Combine only after independent ablations pass. No GPU runs or production changes authorized by this research note.
