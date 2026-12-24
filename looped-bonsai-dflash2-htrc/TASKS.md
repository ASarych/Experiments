# Open Tasks

## 1. Fix `qwen35_looped` Context Checkpoints (`ws40`) to Restore Prompt-Prefix Caching (`seq_rm`)

- **Status:** Opt-in fix validated on RTX 5070 Ti with Bonsai 2.5 27B Looped v3.1, `T=2 + LoopCD + DFlash2-b16 + HTRC v5`.
- **Priority:** High *(blocks fast multi-turn agentic UX such as OpenCode in `looped` mode)*
- **Component:** `prismml-looped-src` (`tools/server/server-context.cpp:1578-1598`, `llama-memory-hybrid` / `llama-memory-recurrent`)

### Root Cause & Context

- In `tools/server/server-context.cpp:1578-1598`, `params_base.n_ctx_checkpoints = 0` is hardcoded for `general.architecture == "qwen35_looped"` because upstream `ws40` found that `PARTIAL_ONLY` checkpoint blobs carried stale/NaN recurrent rollback planes across requests, re-seeding the next request's position-0 state and producing degenerate outputs.
- Without context checkpoints, the 48/64 recurrent `Gated DeltaNet` (GDN) layers cannot roll back on partial prefix matches: `llama_memory_seq_rm(0, p0, -1)` returns `false`, triggering `GGML_ABORT` at `common/common.cpp:1736`.
- **Current workaround:** `--no-cache-prompt` in `Bonsai-Handover.py` (auto-enabled for `looped` mode in `Llama-Fast.ps1`). This eliminates crashes, but forces a full re-prefill of OpenCode's `~11,858`-token system/tool prompt on every turn (`~13–15 s` TTFT at `~880 tok/s`, growing with conversation length).

### Implementation

- [Server patch](runtime/ws40-looped-prompt-cache.patch) for `prismml-looped-llama.cpp@c45a9a0` adds `--looped-prompt-cache` for a single slot with DFlash2, Flash Attention, and context shifting disabled. It captures the target recurrent state and the draft's sliding-window KV during prefill. Across requests it uses a checkpoint inside the common prefix or reprocesses the prompt from an empty slot.
- [Launcher patch](runtime/ws40-llama-fast.patch) applies to the installed `D:\Runtime\Llama-Fast.ps1` variant that contains `--no-cache-prompt`. With a patched server, `-Mode looped -LoopedPromptCache` enables the opt-in path. The server retains up to four checkpoints in RAM.
- Apply the server patch in the llama.cpp source tree. Use `git apply --check --ignore-space-change <patch>` to check compatibility with the checkout's line endings before applying it. The tested server options were `--looped-prompt-cache --ctx-checkpoints 4 --checkpoint-every-nt 512`, with `-np 1 -fa on --cache-ram 0 --no-context-shift`.

### GPU validation

The installed build aborted on `seq_rm` at token 11,250 during the second request. An isolated Windows CUDA build with the patch completed `turn1 → title → turn2` using the same long shared prefix. The server returned `ok` from `/health` after the test.

| Request | Cached tokens | Prefill with cache | Prefill without cache |
| --- | ---: | ---: | ---: |
| `title` | 10,752 | 1.02 s | 10.62 s |
| `turn2` | 10,997 | 1.53 s | 11.16 s |

Each request produced the same eight greedy tokens as its cache-disabled control. The test also included an unrelated request that reused zero tokens and matched its control. Four full checkpoints retained about 813 MiB in host RAM. `D:\Runtime\Check-Runtimes.ps1` passed against the installed runtime. OpenCode end-to-end TTFT and a broader WS40 stress run remain unmeasured.
