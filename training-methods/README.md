# Adapted Low-VRAM Training Methods (`LIFT` + `QAD` + `QAT` + `NorMuon-Hybrid`)

Reusable PyTorch building blocks extracted from our 16 GiB consumer-GPU adapter fine-tuning probe ([`../dpulse-bonsai25-probe/README.md`](../dpulse-bonsai25-probe/README.md)).

The recipe combines three recent techniques so small draft/recurrent adapters can be fine-tuned against frozen quantized GGUF targets (such as `Ternary-Bonsai-2.5-27B PTQ1_0` with `prism.hadamard` rotations) in **`~2.2 GiB` peak VRAM** without keeping the 27B teacher resident during training:

1. **LIFT** (offline precomputed teacher states): [arXiv:2609.38149](https://arxiv.org/abs/2609.38149)
   - Dump frozen pre-folded effective target weights + hidden-state taps + top-K teacher log-probs once in C++ (see [`../dpulse-bonsai25-probe/scripts/dpulse-extract/`](../dpulse-bonsai25-probe/scripts/dpulse-extract/)).
2. **QAD** (quantization-aware distillation): [arXiv:2609.39223](https://arxiv.org/html/2609.39223v2) · [QATFactory/QATFactory](https://github.com/QATFactory/QATFactory)
   - Pure FP32 top-K KL distillation over the teacher's probability slice + optional weighted hard cross-entropy (`ce_weight=0.15`).
3. **QATFactory-style `Q4_0` STE** (last 25% of training steps):
   - Block-32 symmetric fake quantization matching `ggml q4_0` (`scale = max_abs / 7.0`, rounded/clamped to `[-8, 7]`) with a straight-through estimator on 2D linear weights.
4. **NorMuon-Hybrid**: [ICML 2026, PMLR v306](https://proceedings.mlr.press/v306/li26dh.html)
   - Nesterov momentum + 5-step Newton–Schulz orthogonalization + row-wise RMS scaling (`0.2 * sqrt(max(m, n)) / sqrt(n)`) for 2D linear matrices, paired with FP32 AdamW for 1D norms/biases/embeddings.

## Key Empirical Findings (Bonsai 2.5 `PTQ1_0` Probe)

- **LR sensitivity on pretrained adapters:** `lr_muon=1.2e-3` degraded validation KL immediately in Epoch 1 (`4.113 → 5.300`). Lowering to **`lr_muon=1e-4`**, **`lr_adam=5e-5`**, **10% linear warmup + cosine decay to `0.05×`** converged cleanly (`KL 4.113 → 2.815`, `mean_acc_len 0.514 → 1.104/4`, `2.15×`).
- **Zero `Q4_0` export drop:** enabling `Q4_0` STE only for the **final 25%** of steps kept exported `Q4_0` (`105.4 MiB`, `[64.2, 41.8, 30.3, 23.6]%`) at parity with `Q8_0` (`198.6 MiB`, `[64.1, 41.9, 31.0, 23.6]%`).
- **Footprint:** `220,160` tokens × 3 epochs trained and exported in `587.4 s` (`~9.8 min`) at **`2.17 GiB` peak VRAM** on an RTX 5070 Ti 16 GiB.

## Files

| File | Description | License |
| --- | --- | --- |
| [`normuon_qad_qat.py`](normuon_qad_qat.py) | Standalone PyTorch module (`fake_quant_q4_0_ste`, `linear_qat`, `newton_schulz_5`, `split_2d_and_1d_params`, `NorMuonHybrid`, `cosine_lr_mult`, `qad_topk_kl_loss`) + CPU self-test | **MITNC-1.0** |
| [`../dpulse-bonsai25-probe/scripts/train_dpulse_probe.py`](../dpulse-bonsai25-probe/scripts/train_dpulse_probe.py) | Full DPulse v4 probe trainer + GGUF `Q8_0`/`Q4_0` exporter using this recipe | **MITNC-1.0** |
| [`../dpulse-bonsai25-probe/scripts/make_corpus.py`](../dpulse-bonsai25-probe/scripts/make_corpus.py) | Local mixed-domain corpus builder used for the `220K`-token probe | **MITNC-1.0** |
| [`../dpulse-bonsai25-probe/scripts/dpulse-extract/`](../dpulse-bonsai25-probe/scripts/dpulse-extract/) | C++ LIFT extractor (`dpulse-extract.cpp`, `CMakeLists.txt`) + `--diag-decode` isolation harness | **MITNC-1.0** *(links against MIT `llama.cpp` & CC BY-NC 4.0 `llama.cpp-dpulse` APIs)* |

## Minimal Usage

```python
from normuon_qad_qat import (
    NorMuonHybrid,
    cosine_lr_mult,
    linear_qat,
    qad_topk_kl_loss,
    split_2d_and_1d_params,
)

p2d, p1d = split_2d_and_1d_params(adapter)
opt = NorMuonHybrid(p2d, p1d, lr_muon=1e-4, lr_adam=5e-5, wd_muon=0.01)

qat_start = int(total_steps * 0.75)
for step in range(1, total_steps + 1):
    qat_on = step >= qat_start
    lr_mult = cosine_lr_mult(step, total_steps, warmup_frac=0.10, min_mult=0.05)

    opt.zero_grad()
    logits = adapter(inputs, qat_on=qat_on)  # uses linear_qat(..., qat_on=qat_on)
    loss, kl = qad_topk_kl_loss(
        logits,
        topk_indices,
        topk_logprobs,
        target_tokens=target_top1,
        slot_weights=[1.0, 0.8, 0.6, 0.4],
        ce_weight=0.15,
    )
    loss.backward()
    torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
    opt.step(lr_mult)
```

Run the built-in CPU smoke self-test:

```bash
python training-methods/normuon_qad_qat.py
```
