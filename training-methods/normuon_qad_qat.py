"""Reusable, model-agnostic building blocks for the 16 GiB consumer-GPU adapter recipe:

- QATFactory-style block-32 symmetric Q4_0 STE fake quantization (`fake_quant_q4_0_ste`, `linear_qat`)
- NorMuon-Hybrid optimizer: Nesterov + 5-step Newton-Schulz orthogonalization + row-wise RMS scaling
  for 2D linear weights paired with AdamW for 1D norms/biases/embeddings
- Pure FP32 QAD top-K teacher KL distillation loss + optional hard cross-entropy (`qad_topk_kl_loss`)
- Linear warmup + cosine LR decay multiplier (`cosine_lr_mult`)

Originally adapted and validated in `../dpulse-bonsai25-probe/scripts/train_dpulse_probe.py`
(220K-token probe, 2.17 GiB peak VRAM, 0.0% Q4_0 export drop).
License: MITNC-1.0 (see repository LICENSE).
"""

from __future__ import annotations

import math
from typing import Iterable, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


def fake_quant_q4_0_ste(w: torch.Tensor) -> torch.Tensor:
    """Block-32 symmetric Q4_0 fake quantization with straight-through estimator (matches ggml Q4_0)."""
    orig_shape = w.shape
    if w.numel() % 32 != 0:
        return w
    wf = w.float().view(-1, 32)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = torch.round((wf / scale).clamp(-8.0, 7.0)) * scale
    out = wf + (q - wf).detach()
    return out.view(orig_shape).to(w.dtype)


def linear_qat(
    x: torch.Tensor,
    w: torch.Tensor,
    qat_on: bool,
    compute_dtype: torch.dtype = torch.bfloat16,
) -> torch.Tensor:
    """Linear projection with optional Q4_0 STE fake quantization on weights."""
    wq = fake_quant_q4_0_ste(w) if qat_on else w
    return F.linear(x.to(compute_dtype), wq.to(compute_dtype))


def newton_schulz_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step Newton-Schulz matrix orthogonalization (NorMuon / Muon)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    compute_dtype = torch.bfloat16 if G.is_cuda or torch.cuda.is_available() else torch.float32
    X = G.to(compute_dtype)
    transposed = X.shape[0] > X.shape[1]
    if transposed:
        X = X.T
    X = X / (X.norm() + eps)
    for _ in range(5):
        A = X @ X.T
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.float()


def split_2d_and_1d_params(
    module: nn.Module,
    exclude_names: tuple[str, ...] = ("emb", "embed", "norm", "bias"),
) -> tuple[list[tuple[str, nn.Parameter]], list[tuple[str, nn.Parameter]]]:
    """Partition trainable parameters into (2D linear matrices for NorMuon, 1D/other for AdamW)."""
    p2d: list[tuple[str, nn.Parameter]] = []
    p1d: list[tuple[str, nn.Parameter]] = []
    lowered = tuple(s.lower() for s in exclude_names)
    for name, param in module.named_parameters():
        if not param.requires_grad:
            continue
        lname = name.lower()
        if param.ndim == 2 and not any(tok in lname for tok in lowered):
            p2d.append((name, param))
        else:
            p1d.append((name, param))
    return p2d, p1d


class NorMuonHybrid:
    """NorMuon (Nesterov + 5-step Newton-Schulz + row-wise RMS scaling) for 2D weights, AdamW for 1D.

    Validated defaults for fine-tuning a *pretrained* adapter on ternary/quantized targets:
      lr_muon=1e-4, lr_adam=5e-5, wd_muon=0.01, momentum=0.95
    (Higher lr_muon such as 1.2e-3 destabilized pretrained weights in Epoch 1.)
    """

    def __init__(
        self,
        p2d: Iterable[tuple[str, nn.Parameter]],
        p1d: Iterable[tuple[str, nn.Parameter]],
        lr_muon: float = 1e-4,
        lr_adam: float = 5e-5,
        wd_muon: float = 0.01,
        momentum: float = 0.95,
        adam_betas: tuple[float, float] = (0.9, 0.95),
    ) -> None:
        self.p2d = [p for _, p in p2d]
        self.p1d = [p for _, p in p1d]
        self.lr_muon = lr_muon
        self.lr_adam = lr_adam
        self.wd_muon = wd_muon
        self.momentum = momentum
        self.bufs = [torch.zeros_like(p, dtype=torch.float32) for p in self.p2d]
        self.adam = (
            torch.optim.AdamW(self.p1d, lr=lr_adam, betas=adam_betas, weight_decay=0.0)
            if self.p1d
            else None
        )

    def zero_grad(self) -> None:
        for p in self.p2d:
            p.grad = None
        if self.adam is not None:
            self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, lr_mult: float = 1.0) -> None:
        lr_m = self.lr_muon * lr_mult
        if self.adam is not None:
            for g in self.adam.param_groups:
                g["lr"] = self.lr_adam * lr_mult
        for p, buf in zip(self.p2d, self.bufs):
            if p.grad is None:
                continue
            grad = p.grad.float()
            if not torch.isfinite(grad).all():
                continue
            buf.mul_(self.momentum).add_(grad)
            u = grad.add(buf, alpha=self.momentum)
            orth = newton_schulz_5(u)
            row_rms = orth.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1])) / math.sqrt(p.shape[1])
            update = (orth / row_rms) * scale
            if self.wd_muon > 0.0:
                p.mul_(1.0 - lr_m * self.wd_muon)
            p.add_(update.to(p.dtype), alpha=-lr_m)
        if self.adam is not None:
            self.adam.step()


def cosine_lr_mult(
    step: int,
    total_steps: int,
    warmup_frac: float = 0.10,
    min_mult: float = 0.05,
) -> float:
    """1-indexed step LR multiplier with linear warmup followed by cosine decay to `min_mult`."""
    warmup = max(1, int(warmup_frac * total_steps))
    if step <= warmup:
        return step / warmup
    prog = min(1.0, (step - warmup) / max(1, total_steps - warmup))
    return min_mult + (1.0 - min_mult) * 0.5 * (1.0 + math.cos(math.pi * prog))


def qad_topk_kl_loss(
    student_logits: torch.Tensor,
    topk_indices: torch.Tensor,
    topk_logprobs: torch.Tensor,
    target_tokens: torch.Tensor | None = None,
    slot_weights: Sequence[float] | torch.Tensor | None = None,
    ce_weight: float = 0.15,
    ignore_index: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Pure FP32 QAD loss: top-K teacher KL distillation + optional weighted hard cross-entropy.

    Args:
        student_logits: `[..., V]` (e.g. `[M, n_slots, V]` for multi-slot speculative drafters).
        topk_indices: `[..., K_top]` int64 indices of teacher top-K tokens.
        topk_logprobs: `[..., K_top]` teacher log-probabilities (renormalized over the top-K slice).
        target_tokens: optional `[...]` int64 argmax/ground-truth tokens for CE (`ignore_index` skipped).
        slot_weights: optional length-`n_slots` weights applied across `dim=-2` when `student_logits.ndim == 3`.
        ce_weight: multiplier on hard CE loss when `target_tokens` is provided.

    Returns:
        `(total_loss, kl_loss)` as FP32 scalar tensors.
    """
    logits = student_logits.float()
    tgt_p = topk_logprobs.float().exp()
    tgt_p = tgt_p / tgt_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)

    lsm = F.log_softmax(logits, dim=-1)
    stud_lp = lsm.gather(-1, topk_indices.long())
    kl_elem = (tgt_p * (tgt_p.clamp(min=1e-12).log() - stud_lp)).sum(dim=-1)

    if slot_weights is not None:
        if kl_elem.ndim != 2:
            raise ValueError(f"slot_weights expects 3D student_logits [M, n_slots, V], got {tuple(student_logits.shape)}")
        sw = (
            slot_weights.to(device=kl_elem.device, dtype=torch.float32)
            if isinstance(slot_weights, torch.Tensor)
            else torch.tensor(list(slot_weights), device=kl_elem.device, dtype=torch.float32)
        )
        kl_per_slot = kl_elem.mean(dim=0)
        loss_kl = (kl_per_slot * sw).sum() / sw.sum().clamp(min=1e-8)
    else:
        loss_kl = kl_elem.mean()

    if target_tokens is not None and ce_weight > 0.0:
        loss_ce = F.cross_entropy(
            logits.reshape(-1, logits.shape[-1]),
            target_tokens.long().reshape(-1),
            ignore_index=ignore_index,
        )
        total = loss_kl + ce_weight * loss_ce
    else:
        total = loss_kl
    return total, loss_kl


def _self_test() -> None:
    torch.manual_seed(0)

    # 1. Block-32 Q4_0 STE shape, values, and gradient flow
    w = nn.Parameter(torch.randn(64, 64))
    wq = fake_quant_q4_0_ste(w)
    assert wq.shape == w.shape and torch.isfinite(wq).all()
    assert not torch.equal(wq, w), "Expected Q4_0 quantization to alter continuous weights"
    wq.sum().backward()
    assert w.grad is not None and torch.allclose(w.grad, torch.ones_like(w)), "STE grad must be identity"

    # 2. linear_qat with QAT on/off
    x = torch.randn(4, 64)
    y_fp = linear_qat(x, w.detach(), qat_on=False, compute_dtype=torch.float32)
    y_qt = linear_qat(x, w.detach(), qat_on=True, compute_dtype=torch.float32)
    assert y_fp.shape == (4, 64) and y_qt.shape == (4, 64) and torch.isfinite(y_qt).all()

    # 3. split_2d_and_1d_params + NorMuonHybrid step
    class TinyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 64)
            self.proj = nn.Linear(64, 64, bias=True)
            self.norm = nn.LayerNorm(64)

        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return self.norm(self.proj(self.emb(ids)))

    net = TinyNet()
    p2d, p1d = split_2d_and_1d_params(net)
    assert [n for n, _ in p2d] == ["proj.weight"], f"Unexpected p2d: {[n for n, _ in p2d]}"
    assert len(p1d) == 4, f"Unexpected p1d: {[n for n, _ in p1d]}"

    opt = NorMuonHybrid(p2d, p1d, lr_muon=1e-4, lr_adam=5e-5)
    w_before = net.proj.weight.detach().clone()
    logits = net(torch.randint(0, 32, (2, 4)))  # [M=2, slots=4, V=64]
    tk_idx = torch.randint(0, 64, (2, 4, 8))
    tk_lp = F.log_softmax(torch.randn(2, 4, 8), dim=-1)
    tgt = torch.randint(0, 64, (2, 4))
    loss, kl = qad_topk_kl_loss(logits, tk_idx, tk_lp, target_tokens=tgt, slot_weights=[1.0, 0.8, 0.6, 0.4])
    assert torch.isfinite(loss) and torch.isfinite(kl) and float(kl) >= 0.0
    opt.zero_grad()
    loss.backward()
    opt.step(cosine_lr_mult(1, 10))
    assert not torch.equal(net.proj.weight, w_before), "NorMuonHybrid failed to update 2D weight"

    # 4. cosine_lr_mult bounds
    assert abs(cosine_lr_mult(1, 100, warmup_frac=0.10) - 0.10) < 1e-6
    assert abs(cosine_lr_mult(10, 100, warmup_frac=0.10) - 1.0) < 1e-6
    assert abs(cosine_lr_mult(100, 100, warmup_frac=0.10, min_mult=0.05) - 0.05) < 1e-6

    print("normuon_qad_qat.py self-test OK")


if __name__ == "__main__":
    _self_test()
