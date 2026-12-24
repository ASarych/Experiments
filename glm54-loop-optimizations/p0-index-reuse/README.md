# P0: cross-pass HTRC page-index reuse (experimental)

**Status: implemented in a diagnostic overlay; not accepted for production.** The default mode is unchanged independent HTRC. This work modifies only the six manifest-listed files of the installed Looped runtime, not model weights, recurring memory or production launchers.

## Provenance / build

- Experiments branch base: `c5bcc16265dac473f9419b56f87c1a98211454c9`.
- Installed Looped source HEAD: `c45a9a0f7743702db24878a7c9d226852bc3a1ea`, with the December 22/23 local elastic, DFlash2/DPulse, HTRC delta. The exact six input file SHA-256 values are in `source-hashes.json`; the patch applies against that source state, not blindly against upstream HEAD.
- Compile only `fattn.cu`, `ggml-cuda.cu`, `llama-graph.cpp` and `llama-context.cpp` with the existing ws40 build compile commands; link those replacements with unchanged original objects into isolated ggml-cuda/llama DLLs. Tested MSVC 19.51.36257, CUDA sm_120a. No full rebuild or production change.
- Mapped producer and consumer at physical slots 27,31,35,39 (core 24–39, T=2); actual D=256, GQA=6, 4 KV heads. Only IDs/counts are carried. Pass 2 uses its own Q/K/V, attention output and recurrent state. The selector writes producer IDs directly into per-physical-layer, per-query, per-KV-head storage, not a second copy.

## Modes and fail-closed contracts

Set `LLAMA_HTRC_LOOP_MODE` to `baseline` (default), `baseline-eager`, `reuse`, `recall`, or `adaptive`. Optional `LLAMA_HTRC_LOOP_MODE_FILE` polls a plain ASCII mode string at logical target graph boundaries, allowing mode switches without loading weights again. `LLAMA_HTRC_LOOP_TRACE=1` enables diagnostic receipts and synchronous recall tracing; recall/adaptive timing therefore includes diagnostic tracing overhead.

- `baseline`: unchanged CUDA graph execution and independent selection.
- `baseline-eager`: independent selection without CUDA graph capture/replay, to isolate the cost of the P0 diagnostic.
- `reuse`: first-pass list reused at second pass, skipping independent second-pass scoring and selection, while recalculating attention using pass-2 Q/K/V and the original mask.
- `recall`: independently select in pass 2 and report intersection, without changing attention.
- `adaptive`: independently select and allow reuse only when every page of a head matches exactly and list counts match. This intentionally conservative full-reference guard is not a speed optimization yet.
- Role is explicitly tagged by Looped graph physical/virtual slot mapping, only single sequence, dense causal mask, Q=1..16. Same logical evaluation, shared mask tensor/address, dimensions/head layout, cache buffer, independent K address, K/V types and strides, CUDA stream and exact selection shape must match. Missing or incompatible pairs fall back to independent selection. A pair is consumed once; each new logical graph invalidates prior lists. Any KV buffer release invalidates the logical epoch. DFlash rollback therefore cannot reuse a previous graph list. The original per-query causal mask is still applied during second attention. Position-mask/indirection/indexed-bias nodes are excluded.
- **CUDA graph capture not yet supported for cross-split reuse.** Backend execution splits one logical model graph into numerous CUDA subgraphs. A first per-backend-graph implementation was correctly fail-closed but produced no hits across these splits. The diagnostic scope now begins at the llama logical evaluation. To prevent separately captured consumers from reusing a stale list, all experimental eager modes disable CUDA graphs; ordinary baseline retains native graph execution. Capture-safe implementation would need device generation stamps and device-conditional fallback kernels. Do not compare eager reuse as if it were native capture production.
- Installed HTRC header's elastic journal helper is a stub (the original runtime behavior); no additional cross-graph journal reuse is introduced. Safety here depends on fresh logical graph scope, actual same mask/cache buffer and unchanged row mapping within a logical graph, with invalidation on buffer release. This is not a claim of cache-generation correctness across requests or multi-sequence execution.

## Verification

- `extract-contract-test.py <patched-source> <generated-test.cpp>` extracts the literal role and pair condition from the actual C++ source, not a rewritten model. Compile generated test with assertions enabled: 464 CPU checks passed (Q=1..16, role mapping, invalidation/layout/type/stride/stream/cache/identity).
- `benchmark-16k.py` and `benchmark-128k.py` use a synthetic ledger, rendered chat template, greedy sampling and no prompt cache. Native engine bypasses Handover compaction deliberately for actual long context. The proxy was started separately with the original harness, not modified. `launch-args.json` and `launch-env.json` preserve actual settings. **Startup DFlash cap=15, beam=2 in this run; request-level speculative.n_max is disabled in the exact server schema (`#if 0`), so labels 7/0 in the first driver do not change the real configuration.** All measured arms use same actual drafter/LoRA/Loop/HTRC/elastic settings. The production cap7 was not separately measured.
- Actual HTRC v5 active q8_0 / q4_0 page64, sink128, budget8192, recent1024, attends at most 9344 tokens. 131072 context, elastic device 1536MiB / host6144MiB. OpenCode looped LoRA scale 1.
- 16,638 tokens: matched 64-output native/eager/reuse decode 83.835 / 76.480 / 78.533 t/s (reuse +2.68% vs eager, −6.32% vs native). All output token SHA-256 identical, needle correct, DFlash 56/93 accepted. 32-output eager/reuse 54.626 / 50.615 t/s (−7.34%); 48-output 65.922 / 64.092 t/s (−2.78%). Real page overlap on 512 query rows, 2048 head rows: weighted 90.865%, range 84.25–96.06% per query row; exact guard accepted 0 head rows. Q=4,12,16 traced. No requirement to pretend that request-level cap changes were honored.
- 128K run in progress at time of this note; final results to be appended separately.
- One retrieval fixture is not a general quality suite. Any positive speed requires matching native CUDA capture and independent reasoning/long-context quality tests before acceptance.

## Other optimization directions (audit, not implementation)

P1: 4 duplicated attention slots × 4 KV heads × (272 B K/q8_0 + 144 B V/q4_0 per head) × 131072 positions = 832 MiB logical virtual-pass KV for this shape. Local 1024 window would remove most of that storage if semantics survive, but not 832 MiB guaranteed VRAM. GDN remains separate. Shared global KV row mapping means a real compact per-slot ring needs correct position/generation/mask/write-index handling; test local-only semantics first without falsely claiming memory savings. Position-based masking must not enter the dense-mask HTRC kernel without explicit compatibility.

P3: `m_prev` does not change inside all 16 core mixers of an extra pass, so its raw RMS normalization at epsilon 1e-5 is an exact common-subexpression candidate; per-layer learned norm weights remain distinct. Existing CUDA RMS_NORM+MUL fusion must be accounted for before claiming speed. Gates depend on pass/rem indices and fixed weights; residual arithmetic is `x + x*dk + delta*g`, not `x*dk`. Do not change rounding/LoRA semantics. No training, P2 untouched.

