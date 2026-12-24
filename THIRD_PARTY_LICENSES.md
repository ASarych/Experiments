# Third-Party Licenses & File-Level Licensing

Original files authored in this repository are licensed under **MIT + NO CLAUDE (MITNC-1.0)** — see [`LICENSE`](LICENSE).

**Third-party and derivative files retain their original upstream licenses and are NOT relicensed under MITNC-1.0.**

## File-to-License Map

| Path | License | Upstream / Provenance |
| --- | --- | --- |
| `looped-bonsai-dflash2-htrc/runtime/prismml-looped-c45a9a0-cuda-dflash2-htrc.patch` | **MIT** | Patch against [`bhodgens/prismml-looped-llama.cpp`](https://github.com/bhodgens/prismml-looped-llama.cpp) (`looped-qwen35`, commit `c45a9a0`), derived from [`ggml-org/llama.cpp`](https://github.com/ggml-org/llama.cpp) |
| `looped-bonsai-dflash2-htrc/runtime/Bonsai-Handover.py` | **MIT** | Adapted from [`Tudor-projs/bonsai-2.5-speed`](https://github.com/Tudor-projs/bonsai-2.5-speed) (`launch/bonsai.py`, AMD/ROCm launcher code removed) |
| `looped-bonsai-dflash2-htrc/runtime/fattn-htrc.cuh` | **MITNC-1.0** | Original multi-query HTRC v5 CUDA kernel (`ASarych`) |
| `looped-bonsai-dflash2-htrc/runtime/Bonsai-DeepThink-Handover.py` | **MITNC-1.0** | Original 4-branch DeepThink + Handover + early-stop orchestrator (`ASarych`) |
| `looped-bonsai-dflash2-htrc/runtime/Llama-Fast.ps1` | **MITNC-1.0** | Original Windows runtime launcher (`ASarych`) |
| `looped-bonsai-dflash2-htrc/runtime/reexport_clean_looped_bonsai.py` | **MITNC-1.0** | Original wrapper script (`ASarych`; invokes MIT-licensed `export_adapter_overlay.py` from `prismml-looped-llama.cpp`) |
| `training-methods/normuon_qad_qat.py` | **MITNC-1.0** | Original reusable PyTorch implementation (`ASarych`) of methods from LIFT, QATFactory, and NorMuon |
| `dpulse-bonsai25-probe/scripts/train_dpulse_probe.py` | **MITNC-1.0** | Original DPulse v4 fine-tuning probe & GGUF exporter script (`ASarych`; no weights redistributed) |
| `dpulse-bonsai25-probe/scripts/make_corpus.py` | **MITNC-1.0** | Original local probe corpus builder (`ASarych`) |
| `dpulse-bonsai25-probe/scripts/dpulse-extract/*` | **MITNC-1.0** | Original C++ LIFT extractor wrapper (`ASarych`; links against MIT `llama.cpp` and CC BY-NC 4.0 [`kinoyu-ai/llama.cpp-dpulse`](https://github.com/kinoyu-ai/llama.cpp-dpulse) APIs) |
| All other `README.md` reports & original analyses | **MITNC-1.0** | Original documentation (`ASarych`) |

---

## Upstream MIT License Texts

### 1. `ggml-org/llama.cpp` / `bhodgens/prismml-looped-llama.cpp`

```text
MIT License

Copyright (c) 2023-2026 The ggml authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 2. `Tudor-projs/bonsai-2.5-speed` (`launch/bonsai.py`)

```text
MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

### 3. External Weights / Adapters Referenced (Not Redistributed Here)

- `sliderforthewin/Looped-Qwen3.8-27B` (`v3.1/ckpt_200`, `model-mtp.safetensors`) — MIT License.
- [`Kinoyu-ai/DPulse`](https://huggingface.co/Kinoyu-ai/DPulse) / [`kinoyu-ai/llama.cpp-dpulse`](https://github.com/kinoyu-ai/llama.cpp-dpulse) — **CC BY-NC 4.0** (referenced only; no adapter weights or patches redistributed here).
- `Ternary-Bonsai-2.5-27B`, `Bonsai25-DFlash2-b16`, `Qwen3.8-27B`, `Sabi-Noema-1.5` — subject to their respective upstream Hugging Face model licenses.
