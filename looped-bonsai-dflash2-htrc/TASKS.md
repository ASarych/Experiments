# Open Tasks

## 1. Fix `qwen35_looped` Context Checkpoints (`ws40`) to Restore Prompt-Prefix Caching (`seq_rm`)

- **Status:** Open
- **Priority:** High *(blocks fast multi-turn agentic UX such as OpenCode in `looped` mode)*
- **Component:** `prismml-looped-src` (`tools/server/server-context.cpp:1578-1598`, `llama-memory-hybrid` / `llama-memory-recurrent`)

### Root Cause & Context

- In `tools/server/server-context.cpp:1578-1598`, `params_base.n_ctx_checkpoints = 0` is hardcoded for `general.architecture == "qwen35_looped"` because upstream `ws40` found that `PARTIAL_ONLY` checkpoint blobs carried stale/NaN recurrent rollback planes across requests, re-seeding the next request's position-0 state and producing degenerate outputs.
- Without context checkpoints, the 48/64 recurrent `Gated DeltaNet` (GDN) layers cannot roll back on partial prefix matches: `llama_memory_seq_rm(0, p0, -1)` returns `false`, triggering `GGML_ABORT` at `common/common.cpp:1736`.
- **Current workaround:** `--no-cache-prompt` in `Bonsai-Handover.py` (auto-enabled for `looped` mode in `Llama-Fast.ps1`). This eliminates crashes, but forces a full re-prefill of OpenCode's `~11,858`-token system/tool prompt on every turn (`~13–15 s` TTFT at `~880 tok/s`, growing with conversation length).

### Investigation & Implementation Steps

1. Inspect checkpoint save/restore in `llama-memory-hybrid` / `llama-memory-recurrent` and `server-context.cpp` for `qwen35_looped` (`T=2` loop slots and `PARTIAL_ONLY` recurrent rollback planes).
2. Determine whether the state contamination originates specifically from `draft-mtp` rollback planes or also affects `DFlash2-b16`, and trace why position-0 state gets re-seeded on the next request.
3. Fix checkpoint serialization and isolation (e.g., isolate or clear transient rollback planes on checkpoint save/restore and slot reset) and re-enable `n_ctx_checkpoints > 0` for `qwen35_looped`.
4. Remove the forced `--no-cache-prompt` workaround for `looped` mode in `Llama-Fast.ps1`.

### Acceptance Criteria

- Zero cross-request state contamination on multi-turn and stress (`ws40`-style) sequences under `T=2 + LoopCD + DFlash2-b16`.
- Partial shared-prefix sequence (`turn1 → title → turn2`) with `cache_prompt: true` completes cleanly without `seq_rm` aborts.
- OpenCode multi-turn TTFT on the cached `~11.8K`-token system prompt drops from `~13–15 s` to delta-only prefill.
- `D:\Runtime\Check-Runtimes.ps1` passes 100%.
