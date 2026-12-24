# Matched capture-safe P0 + validated tier: actual 128K n7 test

Combined source: `a1653511c2379ae4308cf94dbde104331f7bebb4`, baseline tier evidence `e363ce27bf312112401c6dc78f43408428f95a03`. Model/LoRA and n7/beam2/Loop2/HTRC/Elastic/Handover profile match that earlier pinned audit. Same combined DLLs and resident PID, one load, tier BOTH for both arms; P0 toggled baseline → reuse by file. No CUDA graph-disable flag. Trace OFF for 128K timing; optional trace-file state 0. No prompt cache reuse, actual 128,007 input and 96 output both. Direct engine endpoint to avoid Handover clip; identical Handover small smoke passed, not full OpenCode workflow. Actual server/common/exe hashes match pinned; modified core/CUDA use coherent ws40 objects rather than unavailable Dec22 build (28 nonidentical cubins in underlying provenance).

| 128K arm | Needles | PP seconds | PP t/s | Decode seconds | Decode t/s | Wall seconds | Draft accepted / proposed |
|---|---:|---:|---:|---:|---:|---:|---:|
| Tier BOTH + P0 OFF | 2/3 | 265.797 | 481.598 | 1.845 | 51.479 | 267.791 | 77/121 (63.64%) |
| Tier BOTH + P0 reuse | 2/3 | 274.035 | 467.120 | 1.806 | 52.600 | 275.998 | 77/121 (63.64%) |

P0 improved decode throughput **2.18%**, saving 0.039s of decode; end-to-end wall **increased 3.06%** (+8.207s). Prefill +8.238 s, whether caused by P0 epoch/dispatch overhead or run variance unmeasured. 96 output tokens exactly equal (`4ff07039fd5767dd7c76d29871db0b9ba161e281bf4339b4f760faf0e235c3ca`); both miss VELVET-7162 with VELVET-1936. Prior separate tier-only BOTH produced 3/3 at 42.955 t/s, 279.571s. The combined OFF result is not identical to that prior tier-only result (already observed baseline variation, unknown cause; a cutoff tie is only a hypothesis). P0 itself does not add a quality regression in this single matched pair; combined promotion is blocked by baseline quality discrepancy and lack of practical end-to-end benefit. Do not treat this as a general speed claim. Cumulative graph reuse counters 22→38; mode1 logged. Retained physical backing after first arm may affect prefill; no model reload. GPU samples (desktop included) peak14,884 MiB, min free1,114 MiB.

## Separate lightweight functional trace (not timing experiment)

After both 128K timing arms, toggled trace on without model reload and ran existing synthetic 16,638-token fixture /64 outputs; trace returned to 0 afterwards. Actual device guard sample at logical eval1121: **320 hits, 0 fallbacks** (sample not final total). Confirms active guard operation and graph replay counter advanced to46. It does not establish guard hit rate at 128K trace-OFF. Same n7/beam2/tier/P0 mode, short decode observed91.202 t/s, 53/66 accepted (80.30%), while 128K observed52.600 t/s and 63.64% acceptance. The short trace has synchronization overhead and is not a fair performance A/B; nevertheless demonstrates ~100t/s feasible on this hardware at smaller context.

## Remaining 128K performance gap

HTRC log states D=256, GQA6, Q8/Q4, page64, sink128, mid8192, recent1024 (selected attention cap9344 tokens), DFlash target features via host copies. At 128K, greater RAM-resident exact pages and lower DFlash acceptance can contribute; trace-OFF receipts do not isolate PCIe bytes/time, per-kernel occupancy or feature copies. Prior tier improvement 9.056→42.955 t/s occurred despite lower accepted ratio, so it is not explained by DFlash acceptance. At 128K, lower acceptance can reduce effective tokens per target iteration; hardware bottleneck attribution needs actual counters. Historical 16K/32K results with different n-max and builds cannot be directly compared. No further long-context test run.

Files: exact launch/env/binary hashes, output tokens and timings, short diagnostic receipts, GPU samples. Production unchanged, experimental P0 default remains OFF.
