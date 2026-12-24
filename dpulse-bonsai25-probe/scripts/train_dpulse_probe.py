"""
DPulse v4 fast fine-tuning probe on Bonsai 2.5 PTQ1_0.
Combines compatible methods from ML_TRAINING_RESEARCH.md:
  1. LIFT-style offline teacher cache (tap_16, tap_40, h_nextn, top-32 log-probs)
  2. QATFactory-style QAD (top-32 KL + hard CE + h_nextn SmoothL1) + Q4_0 block-32 STE QAT (last 30% steps)
  3. NorMuon-Hybrid optimizer (5-step Newton-Schulz orthogonalized momentum + row-wise RMS scaling
     for 2D linear weights, FP32 AdamW for 1D norms/biases/slot embeddings)
  4. FP32 master weights, FP32 loss, BF16 forward compute, GGUF Q8_0 + Q4_0 export.
"""
import argparse
import json
import math
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, r"E:\Qwen3.8-27B-GGUF\prismml-looped-src\gguf-py")
import gguf
from gguf import GGMLQuantizationType, GGUFReader, GGUFWriter
from gguf.quants import dequantize, quantize


def rms_norm(x: torch.Tensor, w: torch.Tensor | None, eps: float) -> torch.Tensor:
    xf = x.float()
    r = xf * torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    if w is not None:
        r = r * w.float()
    return r.to(x.dtype)


def apply_rope_neox(x: torch.Tensor, pos: torch.Tensor, n_rot: int, theta: float) -> torch.Tensor:
    # x: [..., n_heads, head_dim] or [B, L, n_heads, head_dim], pos: [L] (int/float)
    orig_dtype = x.dtype
    xf = x.float()
    x_rot = xf[..., :n_rot]
    x_pass = xf[..., n_rot:]
    half = n_rot // 2
    freqs = theta ** (-torch.arange(0, n_rot, 2, device=x.device, dtype=torch.float32) / n_rot)
    # pos shape broadcast to x_rot[..., :half]
    ang = pos.float().unsqueeze(-1).unsqueeze(-1) * freqs  # [L, 1, half]
    cos = ang.cos()
    sin = ang.sin()
    x1 = x_rot[..., :half]
    x2 = x_rot[..., half:]
    y1 = x1 * cos - x2 * sin
    y2 = x1 * sin + x2 * cos
    out = torch.cat([y1, y2, x_pass], dim=-1)
    return out.to(orig_dtype)


def swiglu_fused(gu: torch.Tensor) -> torch.Tensor:
    # ggml_swiglu default (swapped=0): silu(first_half) * second_half
    g, u = gu.chunk(2, dim=-1)
    return F.silu(g) * u


def fake_quant_q4_0_ste(w: torch.Tensor) -> torch.Tensor:
    """Block-32 symmetric Q4_0 fake quantization with straight-through estimator."""
    orig_shape = w.shape
    n = w.numel()
    if n % 32 != 0:
        return w
    wf = w.float().view(-1, 32)
    # Q4_0: scale = max_abs_signed / -8 (matching ggml q4_0)
    amax = wf.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
    scale = amax / 7.0
    q = torch.round((wf / scale).clamp(-8.0, 7.0)) * scale
    out = wf + (q - wf).detach()
    return out.view(orig_shape).to(w.dtype)


def linear_qat(x: torch.Tensor, w: torch.Tensor, qat_on: bool) -> torch.Tensor:
    wq = fake_quant_q4_0_ste(w) if qat_on else w
    return F.linear(x.to(torch.bfloat16), wq.to(torch.bfloat16))


class DPulseV4(nn.Module):
    def __init__(self, gguf_path: str, config_json_path: str, device: torch.device):
        super().__init__()
        with open(config_json_path, "r", encoding="utf-8") as f:
            meta = json.load(f)
        self.cfg = meta["config"]
        self.expected_tensors = meta["tensors"]
        self.d2t_size = meta["d2t_size"]

        reader = GGUFReader(gguf_path)
        self.param_map = nn.ParameterDict()
        self.raw_names: list[str] = []
        self.tensor_types: dict[str, GGMLQuantizationType] = {}

        d2t_np = None
        for t in reader.tensors:
            name = t.name
            self.raw_names.append(name)
            self.tensor_types[name] = t.tensor_type
            if name == "dpulse.d2t":
                d2t_np = np.array(t.data, dtype=np.int32).copy()
                continue
            # Dequantize to FP32 numpy; gguf shape is (ne0, ne1), numpy dequantize returns (ne1, ne0) = PyTorch (out, in)!
            if t.tensor_type in (GGMLQuantizationType.F32,):
                arr = np.array(t.data, dtype=np.float32).copy()
            else:
                arr = dequantize(t.data, t.tensor_type).astype(np.float32)

            exp_shape = tuple(self.expected_tensors[name]["shape"])
            if arr.shape != exp_shape:
                raise RuntimeError(f"Shape mismatch for {name}: got {arr.shape}, expected {exp_shape}")

            key = name.replace(".", "__")
            self.param_map[key] = nn.Parameter(torch.from_numpy(arr).to(device=device, dtype=torch.float32))

        if d2t_np is None:
            raise RuntimeError("Missing dpulse.d2t in GGUF")
        self.register_buffer("d2t", torch.from_numpy(d2t_np).to(device=device, dtype=torch.int32))
        self.d2t_np = d2t_np

        self.d_model = self.cfg["d_model"]
        self.n_heads = self.cfg["n_heads"]
        self.n_kv_heads = self.cfg["n_kv_heads"]
        self.head_dim = self.cfg["head_dim"]
        self.n_rot = self.cfg["n_rot"]
        self.target_rope_theta = self.cfg["target_rope_theta"]
        self.d_coarse = self.cfg["d_coarse"]
        self.c_nh = self.cfg["coarse_heads"]
        self.c_nkv = self.cfg["coarse_kv_heads"]
        self.c_hd = self.cfg["coarse_head_dim"]
        self.c_enc = self.cfg["chunk_size_enc"]
        self.R = self.cfg["prefix_len"]
        self.W = self.cfg["local_win"]
        self.c_theta = self.cfg["coarse_rope_theta"]
        self.eps = self.cfg["rms_norm_eps"]
        self.max_draft_k = self.cfg["max_draft_k"]

    def p(self, name: str) -> torch.Tensor:
        return self.param_map[name.replace(".", "__")]

    def lin(self, x: torch.Tensor, name: str, qat_on: bool) -> torch.Tensor:
        return linear_qat(x, self.p(name), qat_on)

    def get_2d_and_1d_params(self):
        p2d, p1d = [], []
        for k, v in self.param_map.items():
            # Treat slot embeddings and biases as 1D AdamW params
            if v.ndim == 2 and "slot_emb" not in k and "eh_slot_bias" not in k:
                p2d.append((k, v))
            else:
                p1d.append((k, v))
        return p2d, p1d

    def fuse_h(self, h0: torch.Tensor, h1: torch.Tensor, h_high: torch.Tensor, qat_on: bool) -> torch.Tensor:
        z0 = self.lin(rms_norm(h0, self.p("dpulse.fh.norm_0.weight"), self.eps), "dpulse.fh.w0.weight", qat_on)
        z1 = self.lin(rms_norm(h1, self.p("dpulse.fh.norm_1.weight"), self.eps), "dpulse.fh.w1.weight", qat_on)
        zh = self.lin(rms_norm(h_high, self.p("dpulse.fh.norm_h.weight"), self.eps), "dpulse.fh.wh.weight", qat_on)
        z = F.silu(z0 + z1 + zh)
        hr = rms_norm(h_high, self.p("dpulse.fh.norm_res.weight"), self.eps)
        return hr.to(torch.bfloat16) + self.lin(z, "dpulse.fh.up.weight", qat_on)

    def fuse_eh(self, e: torch.Tensor, h: torch.Tensor, qat_on: bool) -> torch.Tensor:
        en = rms_norm(e, self.p("dpulse.eh.enorm.weight"), self.eps)
        hn = rms_norm(h, self.p("dpulse.eh.hnorm.weight"), self.eps)
        eh = self.lin(torch.cat([en, hn], dim=-1), "dpulse.eh.proj.weight", qat_on)
        eh = eh + (en.float() * self.p("dpulse.eh.skip_e")).to(torch.bfloat16)
        eh = eh + (hn.float() * self.p("dpulse.eh.skip_h")).to(torch.bfloat16)
        fn = rms_norm(eh, self.p("dpulse.eh.ff_norm.weight"), self.eps)
        act = swiglu_fused(self.lin(fn, "dpulse.eh.ff_gu.weight", qat_on))
        eh = eh + self.lin(act, "dpulse.eh.ff_down.weight", qat_on)
        return eh

    def converter_kv(self, x_coarse: torch.Tensor, frozen: dict, qat_on: bool, tgt_eps: float):
        # x_coarse: [B, d_coarse] -> k_u, v_u: [B, R, nkv, hd] (RoPE'd at 0..R-1)
        B = x_coarse.shape[0]
        u = self.lin(rms_norm(x_coarse, self.p("dpulse.conv.in_norm.weight"), self.eps), "dpulse.conv.proj.weight", qat_on)
        u = u.view(B, self.R, self.d_model)
        u = rms_norm(u, self.p("dpulse.conv.out_norm.weight"), self.eps)
        u_an = rms_norm(u, frozen["attn_norm"], tgt_eps).to(torch.bfloat16)

        ku_l = F.linear(u_an, frozen["wk"])
        vu_l = F.linear(u_an, frozen["wv"])
        qkv_d = self.lin(u_an, "dpulse.lora.qkv.down.weight", qat_on)
        r = qkv_d.shape[-1] // 3
        kd = qkv_d[..., r:2 * r]
        vd = qkv_d[..., 2 * r:3 * r]
        ku_l = ku_l + self.lin(kd, "dpulse.lora.k.up.weight", qat_on)
        vu_l = vu_l + self.lin(vd, "dpulse.lora.v.up.weight", qat_on)

        ku = ku_l.view(B, self.R, self.n_kv_heads, self.head_dim)
        vu = vu_l.view(B, self.R, self.n_kv_heads, self.head_dim)
        ku = rms_norm(ku, frozen["attn_k_norm"], tgt_eps)
        pos_r = torch.arange(self.R, device=x_coarse.device)
        ku = apply_rope_neox(ku, pos_r, self.n_rot, self.target_rope_theta)
        return ku, vu

    def compute_seq_context(self, e_seq: torch.Tensor, f_seq: torch.Tensor, frozen: dict, qat_on: bool, tgt_eps: float):
        """
        e_seq: [L_eh, D] embeddings for tokens[1..L-1] (so L_eh = L - 1)
        f_seq: [L_eh, D] fused hidden states f[0..L-2]
        Returns:
          k_eh_all: [L_eh, nkv, hd] (pre-RoPE)
          v_eh_all: [L_eh, nkv, hd]
          x_coarse_all: [n_chunks, d_coarse] (coarse output after chunk c=0..n_chunks-1)
        """
        L_eh = e_seq.shape[0]
        eh_all = self.fuse_eh(e_seq, f_seq, qat_on)  # [L_eh, D]
        an_all = rms_norm(eh_all, frozen["attn_norm"], tgt_eps).to(torch.bfloat16)

        k_lin = F.linear(an_all, frozen["wk"])
        v_lin = F.linear(an_all, frozen["wv"])
        qkv_d = self.lin(an_all, "dpulse.lora.qkv.down.weight", qat_on)
        r = qkv_d.shape[-1] // 3
        k_lin = k_lin + self.lin(qkv_d[..., r:2 * r], "dpulse.lora.k.up.weight", qat_on)
        v_lin = v_lin + self.lin(qkv_d[..., 2 * r:3 * r], "dpulse.lora.v.up.weight", qat_on)

        k_eh_all = rms_norm(k_lin.view(L_eh, self.n_kv_heads, self.head_dim), frozen["attn_k_norm"], tgt_eps)
        v_eh_all = v_lin.view(L_eh, self.n_kv_heads, self.head_dim)

        # Coarse chunker + 1-layer causal GQA transformer
        comp = self.lin(rms_norm(eh_all, self.p("dpulse.eh_down_norm.weight"), self.eps), "dpulse.eh_down.weight", qat_on)
        n_chunks = L_eh // self.c_enc
        if n_chunks == 0:
            return k_eh_all, v_eh_all, None

        chunk_in = comp[:n_chunks * self.c_enc].reshape(n_chunks, self.c_enc * (self.d_coarse // 2))
        cur = rms_norm(self.lin(chunk_in, "dpulse.chunker.proj.weight", qat_on), self.p("dpulse.chunker.norm.weight"), self.eps)

        an = rms_norm(cur, self.p("dpulse.coarse.0.attn_norm.weight"), self.eps)
        q = self.lin(an, "dpulse.coarse.0.wq.weight", qat_on).view(n_chunks, self.c_nh, self.c_hd)
        k = self.lin(an, "dpulse.coarse.0.wk.weight", qat_on).view(n_chunks, self.c_nkv, self.c_hd)
        v = self.lin(an, "dpulse.coarse.0.wv.weight", qat_on).view(n_chunks, self.c_nkv, self.c_hd)
        q = rms_norm(q, self.p("dpulse.coarse.0.q_norm.weight"), self.eps)
        k = rms_norm(k, self.p("dpulse.coarse.0.k_norm.weight"), self.eps)
        c_pos = torch.arange(n_chunks, device=e_seq.device)
        q = apply_rope_neox(q, c_pos, self.c_hd, self.c_theta)
        k = apply_rope_neox(k, c_pos, self.c_hd, self.c_theta)

        # GQA expand
        rep = self.c_nh // self.c_nkv
        k_e = k.unsqueeze(2).expand(n_chunks, self.c_nkv, rep, self.c_hd).reshape(n_chunks, self.c_nh, self.c_hd)
        v_e = v.unsqueeze(2).expand(n_chunks, self.c_nkv, rep, self.c_hd).reshape(n_chunks, self.c_nh, self.c_hd)
        attn_out = F.scaled_dot_product_attention(
            q.transpose(0, 1).unsqueeze(0).to(torch.bfloat16),
            k_e.transpose(0, 1).unsqueeze(0).to(torch.bfloat16),
            v_e.transpose(0, 1).unsqueeze(0).to(torch.bfloat16),
            is_causal=True,
        ).squeeze(0).transpose(0, 1).reshape(n_chunks, self.d_coarse).to(torch.bfloat16)
        cur = cur + self.lin(attn_out, "dpulse.coarse.0.wo.weight", qat_on)

        fn = rms_norm(cur, self.p("dpulse.coarse.0.ffn_norm.weight"), self.eps)
        gate = F.silu(self.lin(fn, "dpulse.coarse.0.w_gate.weight", qat_on))
        up = self.lin(fn, "dpulse.coarse.0.w_up.weight", qat_on)
        cur = cur + self.lin(gate * up, "dpulse.coarse.0.w_down.weight", qat_on)
        return k_eh_all, v_eh_all, cur

    def draft_from_anchors(
        self,
        anchor_pos: torch.Tensor,   # [M] int64: index a such that ingest saw tokens[0..a] (n_eh = a)
        e_anchors: torch.Tensor,    # [M, D] embedding of anchor token tokens[a+1]
        h_anchors: torch.Tensor,    # [M, D] fused hidden f[a]
        k_eh_all: torch.Tensor,     # [L_eh, nkv, hd]
        v_eh_all: torch.Tensor,     # [L_eh, nkv, hd]
        x_coarse_all: torch.Tensor | None,
        frozen: dict,
        qat_on: bool,
        tgt_eps: float,
        K: int = 4,
    ):
        """
        Matches llama_dpulse_ingest(0..a+1) + llama_dpulse_draft(anchor=tokens[a+1], K=4).
        For anchor index a:
          - n_eh = a  (uses eh[0..a-1])
          - wcur = min(a, W)  (slice [a - wcur : a])
          - n_coarse = a // c_enc  (uses x_coarse_all[n_coarse-1] if > 0 else coarse_init)
        Returns h_outs: [M, K, D] (after output_norm, BF16).
        """
        M = anchor_pos.shape[0]
        device = anchor_pos.device

        # Gather per-anchor window KV of fixed max width w_max (padded on left via mask)
        w_lens = anchor_pos.clamp(max=self.W)  # [M]
        w_max = int(w_lens.max().item())
        Lctx_max = self.R + w_max

        # Pad k_eh_all/v_eh_all with 0 at index 0 for out-of-range left indices
        offs = torch.arange(w_max, device=device).unsqueeze(0)  # [1, w_max]
        # Valid entries are at offs >= (w_max - w_lens), corresponding to idx = anchor_pos - (w_max - offs)
        raw_idx = anchor_pos.unsqueeze(1) - (w_max - offs)  # [M, w_max]
        valid_win = raw_idx >= 0  # [M, w_max]
        safe_idx = raw_idx.clamp(min=0, max=k_eh_all.shape[0] - 1)

        k_win = k_eh_all[safe_idx]  # [M, w_max, nkv, hd]
        v_win = v_eh_all[safe_idx]

        # Build RoPE positions per anchor: relative to its own start (R .. R + wcur - 1)
        pos_win = (self.R + offs - (w_max - w_lens.unsqueeze(1))).clamp(min=self.R)  # [M, w_max]
        # Apply NeoX RoPE with per-row pos_win
        half = self.n_rot // 2
        freqs = self.target_rope_theta ** (-torch.arange(0, self.n_rot, 2, device=device, dtype=torch.float32) / self.n_rot)
        ang = pos_win.float().unsqueeze(-1).unsqueeze(-1) * freqs  # [M, w_max, 1, half]
        cos_w, sin_w = ang.cos(), ang.sin()
        kw_f = k_win.float()
        kw_r = kw_f[..., :self.n_rot]
        kw_p = kw_f[..., self.n_rot:]
        kw_y = torch.cat([kw_r[..., :half] * cos_w - kw_r[..., half:] * sin_w,
                          kw_r[..., :half] * sin_w + kw_r[..., half:] * cos_w,
                          kw_p], dim=-1).to(torch.bfloat16)

        # Coarse prefix KV per anchor
        c_idx = (anchor_pos // self.c_enc) - 1  # [M], -1 means use coarse_init
        c_init = self.p("dpulse.coarse_init").unsqueeze(0).expand(M, -1)
        if x_coarse_all is not None:
            safe_c = c_idx.clamp(min=0, max=x_coarse_all.shape[0] - 1)
            xc = torch.where((c_idx >= 0).unsqueeze(-1), x_coarse_all[safe_c].float(), c_init.float())
        else:
            xc = c_init.float()
        k_u, v_u = self.converter_kv(xc.to(torch.bfloat16), frozen, qat_on, tgt_eps)  # [M, R, nkv, hd]

        k_ctx = torch.cat([k_u, kw_y], dim=1)   # [M, Lctx_max, nkv, hd]
        v_ctx = torch.cat([v_u, v_win], dim=1)

        # Base attention mask [M, nh, 1, Lctx_max + K]
        cb = self.p("dpulse.coarse_attn_bias").float()  # [nh]
        base_mask = torch.zeros((M, self.n_heads, 1, Lctx_max), device=device, dtype=torch.float32)
        base_mask[:, :, :, :self.R] = cb.view(1, self.n_heads, 1, 1)
        invalid_w = (~valid_win).view(M, 1, 1, w_max)
        base_mask[:, :, :, self.R:].masked_fill_(invalid_w, float("-inf"))

        rep = self.n_heads // self.n_kv_heads
        e_cur = e_anchors.to(torch.bfloat16)
        h_cur = h_anchors.to(torch.bfloat16)
        h_outs = []

        slot_gates = self.p("dpulse.lora.slot_gate")
        eh_slot_bias = self.p("dpulse.eh_slot_bias")
        lat_slot_emb = self.p("dpulse.lat.slot_emb.weight")

        for j in range(K):
            if j > 0:
                ln = rms_norm(h_cur, self.p("dpulse.lat.in_norm.weight"), self.eps)
                lx = ln.float() + lat_slot_emb[j].float().view(1, -1)
                lact = swiglu_fused(self.lin(lx.to(torch.bfloat16), "dpulse.lat.gu.weight", qat_on))
                e_cur = self.lin(lact, "dpulse.lat.down.weight", qat_on)

            eh_j = self.fuse_eh(e_cur, h_cur, qat_on)
            x_q = (eh_j.float() + eh_slot_bias[j].float().view(1, -1)).to(torch.bfloat16)
            g = slot_gates[j].float()

            an = rms_norm(x_q, frozen["attn_norm"], tgt_eps).to(torch.bfloat16)
            q_full = F.linear(an, frozen["wq"])
            k_cur = F.linear(an, frozen["wk"])
            v_cur = F.linear(an, frozen["wv"])

            qkv_d = self.lin(an, "dpulse.lora.qkv.down.weight", qat_on)
            r = qkv_d.shape[-1] // 3
            q_full = q_full + g.to(torch.bfloat16) * self.lin(qkv_d[..., :r], "dpulse.lora.q.up.weight", qat_on)
            k_cur = k_cur + g.to(torch.bfloat16) * self.lin(qkv_d[..., r:2 * r], "dpulse.lora.k.up.weight", qat_on)
            v_cur = v_cur + g.to(torch.bfloat16) * self.lin(qkv_d[..., 2 * r:3 * r], "dpulse.lora.v.up.weight", qat_on)

            # Interleaved Q and Gate per head: [M, nh, 2, hd]
            qg = q_full.view(M, self.n_heads, 2, self.head_dim)
            q = rms_norm(qg[:, :, 0, :], frozen["attn_q_norm"], tgt_eps)
            gate = qg[:, :, 1, :].reshape(M, self.n_heads * self.head_dim)

            k_cur = rms_norm(k_cur.view(M, self.n_kv_heads, self.head_dim), frozen["attn_k_norm"], tgt_eps)
            v_cur = v_cur.view(M, self.n_kv_heads, self.head_dim)

            # Per-anchor RoPE position Lctx + j = R + w_lens + j
            pos_q = (self.R + w_lens + j).float()  # [M]
            ang_q = pos_q.unsqueeze(-1).unsqueeze(-1) * freqs  # [M, 1, half]
            cq, sq = ang_q.cos(), ang_q.sin()

            qf = q.float()
            qr, qp = qf[..., :self.n_rot], qf[..., self.n_rot:]
            q = torch.cat([qr[..., :half] * cq - qr[..., half:] * sq,
                           qr[..., :half] * sq + qr[..., half:] * cq, qp], dim=-1).to(torch.bfloat16)

            kf = k_cur.float()
            kr, kp = kf[..., :self.n_rot], kf[..., self.n_rot:]
            k_cur = torch.cat([kr[..., :half] * cq - kr[..., half:] * sq,
                               kr[..., :half] * sq + kr[..., half:] * cq, kp], dim=-1).to(torch.bfloat16)

            k_ctx = torch.cat([k_ctx, k_cur.unsqueeze(1)], dim=1)  # [M, Lctx_max + j + 1, nkv, hd]
            v_ctx = torch.cat([v_ctx, v_cur.unsqueeze(1)], dim=1)

            # Append 0.0 mask for new self/draft token
            cur_mask = torch.cat([
                base_mask,
                torch.zeros((M, self.n_heads, 1, j + 1), device=device, dtype=torch.float32),
            ], dim=-1)

            # GQA attention
            k_e = k_ctx.unsqueeze(3).expand(M, Lctx_max + j + 1, self.n_kv_heads, rep, self.head_dim).reshape(M, Lctx_max + j + 1, self.n_heads, self.head_dim)
            v_e = v_ctx.unsqueeze(3).expand(M, Lctx_max + j + 1, self.n_kv_heads, rep, self.head_dim).reshape(M, Lctx_max + j + 1, self.n_heads, self.head_dim)
            # [M, nh, 1, L]
            attn = F.scaled_dot_product_attention(
                q.unsqueeze(2).to(torch.bfloat16),
                k_e.permute(0, 2, 1, 3).to(torch.bfloat16),
                v_e.permute(0, 2, 1, 3).to(torch.bfloat16),
                attn_mask=cur_mask.to(torch.bfloat16),
            ).squeeze(2).reshape(M, self.n_heads * self.head_dim).to(torch.bfloat16)

            attn = attn * torch.sigmoid(gate.float()).to(torch.bfloat16)
            o_out = F.linear(attn, frozen["wo"]) + g.to(torch.bfloat16) * self.lin(
                self.lin(attn, "dpulse.lora.o.down.weight", qat_on), "dpulse.lora.o.up.weight", qat_on
            )
            h = x_q + o_out

            fn = rms_norm(h, frozen["attn_post_norm"], tgt_eps).to(torch.bfloat16)
            fg = F.linear(fn, frozen["ffn_gate"])
            fu = F.linear(fn, frozen["ffn_up"])
            fd = F.linear(F.silu(fg) * fu, frozen["ffn_down"])
            ad_act = swiglu_fused(self.lin(fn, "dpulse.ffn_ad.gu.weight", qat_on))
            fd_ad = self.lin(ad_act, "dpulse.ffn_ad.down.weight", qat_on)
            h = h + fd + fd_ad

            h_out = rms_norm(h, frozen["output_norm"], tgt_eps).to(torch.bfloat16)
            h_outs.append(h_out)
            h_cur = h_out

        return torch.stack(h_outs, dim=1)  # [M, K, D]


def newton_schulz_5(G: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """5-step Newton-Schulz matrix orthogonalization (NorMuon / Muon)."""
    a, b, c = (3.4445, -4.7750, 2.0315)
    X = G.bfloat16()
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


class NorMuonHybrid:
    def __init__(self, p2d, p1d, lr_muon=1.5e-3, lr_adam=3e-4, wd_muon=0.01, momentum=0.95):
        self.p2d = [p for _, p in p2d]
        self.p1d = [p for _, p in p1d]
        self.lr_muon = lr_muon
        self.lr_adam = lr_adam
        self.wd_muon = wd_muon
        self.momentum = momentum
        self.bufs = [torch.zeros_like(p, dtype=torch.float32) for p in self.p2d]
        self.adam = torch.optim.AdamW(self.p1d, lr=lr_adam, betas=(0.9, 0.95), weight_decay=0.0)

    def zero_grad(self):
        for p in self.p2d:
            p.grad = None
        self.adam.zero_grad(set_to_none=True)

    @torch.no_grad()
    def step(self, lr_mult: float):
        lr_m = self.lr_muon * lr_mult
        for g in self.adam.param_groups:
            g["lr"] = self.lr_adam * lr_mult
        for p, buf in zip(self.p2d, self.bufs):
            if p.grad is None:
                continue
            grad = p.grad.float()
            if not torch.isfinite(grad).all():
                continue
            buf.mul_(self.momentum).add_(grad)
            # Nesterov lookahead
            u = grad.add(buf, alpha=self.momentum)
            orth = newton_schulz_5(u)
            # NorMuon: row-wise RMS normalization scaled to target aspect ratio
            row_rms = orth.pow(2).mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-6)
            scale = 0.2 * math.sqrt(max(p.shape[0], p.shape[1])) / math.sqrt(p.shape[1])
            update = (orth / row_rms) * scale
            if self.wd_muon > 0:
                p.mul_(1.0 - lr_m * self.wd_muon)
            p.add_(update, alpha=-lr_m)
        self.adam.step()


def load_frozen(frozen_dir: str, device: torch.device):
    def ld_w(name, in_d, out_d):
        arr = np.fromfile(os.path.join(frozen_dir, name), dtype=np.float16)
        assert arr.size == in_d * out_d, f"{name}: got {arr.size}, expected {in_d*out_d}"
        # File stored [in_dim, out_dim] row-major -> reshape(in_d, out_d).T -> PyTorch (out_d, in_d)
        return torch.from_numpy(arr.reshape(in_d, out_d).T.copy()).to(device=device, dtype=torch.bfloat16)

    def ld_1d(name):
        arr = np.fromfile(os.path.join(frozen_dir, name), dtype=np.float32)
        return torch.from_numpy(arr.copy()).to(device=device, dtype=torch.float32)

    frozen = {
        "wq": ld_w("blk63_wq.f16", 5120, 12288),
        "wk": ld_w("blk63_wk.f16", 5120, 1024),
        "wv": ld_w("blk63_wv.f16", 5120, 1024),
        "wo": ld_w("blk63_wo.f16", 6144, 5120),
        "ffn_gate": ld_w("blk63_ffn_gate.f16", 5120, 17408),
        "ffn_up": ld_w("blk63_ffn_up.f16", 5120, 17408),
        "ffn_down": ld_w("blk63_ffn_down.f16", 17408, 5120),
        "lm_head_sub": ld_w("lm_head_sub.f16", 5120, 49152),
        "attn_norm": ld_1d("blk63_attn_norm.f32"),
        "attn_q_norm": ld_1d("blk63_attn_q_norm.f32"),
        "attn_k_norm": ld_1d("blk63_attn_k_norm.f32"),
        "attn_post_norm": ld_1d("blk63_attn_post_norm.f32"),
        "output_norm": ld_1d("output_norm.f32"),
    }
    uniq_toks = np.fromfile(os.path.join(frozen_dir, "unique_toks.i32"), dtype=np.int32)
    emb_u = np.fromfile(os.path.join(frozen_dir, "tok_embd_unique.f16"), dtype=np.float16).reshape(len(uniq_toks), 5120)
    max_tid = int(uniq_toks.max())
    tok_to_row = torch.full((max_tid + 1,), -1, dtype=torch.int64, device=device)
    tok_to_row[torch.from_numpy(uniq_toks).to(device=device, dtype=torch.int64)] = torch.arange(len(uniq_toks), device=device)
    frozen["emb_table"] = torch.from_numpy(emb_u.copy()).to(device=device, dtype=torch.bfloat16)
    frozen["tok_to_row"] = tok_to_row
    return frozen


def lookup_emb(tokens_i32: torch.Tensor, frozen: dict) -> torch.Tensor:
    rows = frozen["tok_to_row"][tokens_i32.long()]
    return frozen["emb_table"][rows]


def export_dpulse_gguf(model: DPulseV4, src_gguf_path: str, out_path: str, quant_type: GGMLQuantizationType):
    reader = GGUFReader(src_gguf_path)
    writer = GGUFWriter(out_path, "dpulse")

    # Copy all KV metadata verbatim (skip GGUF.* and general.architecture already written)
    for k, field in reader.fields.items():
        if k.startswith("GGUF.") or k == "general.architecture":
            continue
        vtype = field.types[0]
        if vtype == gguf.GGUFValueType.STRING:
            val = bytes(field.parts[field.data[0]]).decode("utf-8")
            writer.add_string(k, val)
        elif vtype == gguf.GGUFValueType.UINT32:
            writer.add_uint32(k, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.INT32:
            writer.add_int32(k, int(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.FLOAT32:
            writer.add_float32(k, float(field.parts[field.data[0]][0]))
        elif vtype == gguf.GGUFValueType.BOOL:
            writer.add_bool(k, bool(field.parts[field.data[0]][0]))

    for name in model.raw_names:
        if name == "dpulse.d2t":
            writer.add_tensor(name, model.d2t_np.astype(np.int32), raw_dtype=GGMLQuantizationType.I32)
            continue
        t = model.p(name).detach().cpu().float().numpy()
        orig_type = model.tensor_types[name]
        if orig_type == GGMLQuantizationType.F32:
            writer.add_tensor(name, t.astype(np.float32), raw_dtype=GGMLQuantizationType.F32)
        else:
            qdata = quantize(t, quant_type)
            writer.add_tensor(name, qdata, raw_dtype=quant_type)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"[export] Wrote {out_path} ({os.path.getsize(out_path)/1024/1024:.2f} MiB, {quant_type.name})")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--dpulse-src", default=r"E:\Qwen3.8-27B-GGUF\DPulse\dpulse-qwen3.8-27b-d2t49k-q8_0.gguf")
    ap.add_argument("--config", default=r"E:\Qwen3.8-27B-GGUF\DPulse\dpulse_config.json")
    ap.add_argument("--out-dir", default=r"E:\Qwen3.8-27B-GGUF\DPulse\probe")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--anchors-per-seq", type=int, default=64)
    ap.add_argument("--lr-muon", type=float, default=1e-4)
    ap.add_argument("--lr-adam", type=float, default=5e-5)
    ap.add_argument("--optimizer", choices=["normuon", "adamw"], default="normuon")
    ap.add_argument("--skip-parity", action="store_true")
    args = ap.parse_args()

    device = torch.device("cuda")
    torch.manual_seed(42)

    with open(os.path.join(args.cache, "meta.json"), "r") as f:
        meta = json.load(f)
    N_seq = meta["n_seq"]
    L = meta["seq_len"]
    D = meta["n_embd"]
    K_top = meta["topk"]
    print(f"[train] Cache: {N_seq} seqs x {L} ({N_seq*L} tokens), topk={K_top}")

    # Load frozen weights & DPulse v4
    t0 = time.time()
    frozen = load_frozen(os.path.join(args.cache, "frozen"), device)
    model = DPulseV4(args.dpulse_src, args.config, device)
    tgt_eps = 1e-6
    print(f"[train] Loaded frozen + DPulse in {time.time()-t0:.1f}s, VRAM={torch.cuda.memory_allocated()/1e9:.2f} GB")

    # Memmap cache tensors
    tokens_mm = np.memmap(os.path.join(args.cache, "tokens.i32"), dtype=np.int32, mode="r", shape=(N_seq, L))
    tap16_mm = np.memmap(os.path.join(args.cache, "h_tap16.f16"), dtype=np.float16, mode="r", shape=(N_seq, L, D))
    tap40_mm = np.memmap(os.path.join(args.cache, "h_tap40.f16"), dtype=np.float16, mode="r", shape=(N_seq, L, D))
    nextn_mm = np.memmap(os.path.join(args.cache, "h_nextn.f16"), dtype=np.float16, mode="r", shape=(N_seq, L, D))
    topk_i_mm = np.memmap(os.path.join(args.cache, "topk_idx.i32"), dtype=np.int32, mode="r", shape=(N_seq, L, K_top))
    topk_p_mm = np.memmap(os.path.join(args.cache, "topk_logp.f16"), dtype=np.float16, mode="r", shape=(N_seq, L, K_top))
    top1_mm = np.memmap(os.path.join(args.cache, "top1_d2t.i32"), dtype=np.int32, mode="r", shape=(N_seq, L))

    # Mandatory pre-training parity check vs real C++ llama_dpulse_step
    if not args.skip_parity:
        ref_path = os.path.join(args.cache, "parity_ref.bin")
        with open(ref_path, "rb") as f:
            n_anc = struct.unpack("<i", f.read(4))[0]
            refs = []
            for _ in range(n_anc):
                a = struct.unpack("<i", f.read(4))[0]
                ng = struct.unpack("<i", f.read(4))[0]
                ot = struct.unpack("<4i", f.read(16))
                op = struct.unpack("<4f", f.read(16))
                refs.append((a, ng, ot, op))

        with torch.no_grad():
            seq_toks = torch.from_numpy(np.array(tokens_mm[0])).to(device)
            h0 = torch.from_numpy(np.array(tap16_mm[0])).to(device, dtype=torch.bfloat16)
            h1 = torch.from_numpy(np.array(tap40_mm[0])).to(device, dtype=torch.bfloat16)
            hn = torch.from_numpy(np.array(nextn_mm[0])).to(device, dtype=torch.bfloat16)
            f_all = model.fuse_h(h0, h1, hn, False)
            e_all = lookup_emb(seq_toks, frozen)
            k_eh, v_eh, xc = model.compute_seq_context(e_all[1:], f_all[:-1], frozen, False, tgt_eps)

            anc_pos = torch.tensor([r[0] for r in refs], device=device, dtype=torch.long)
            h_outs = model.draft_from_anchors(anc_pos, e_all[anc_pos + 1], f_all[anc_pos], k_eh, v_eh, xc, frozen, False, tgt_eps, K=4)
            logits = F.linear(h_outs, frozen["lm_head_sub"])  # [n_anc, 4, 49152]
            probs = F.softmax(logits.float(), dim=-1)
            top_p, top_i = probs.max(dim=-1)
            top_tok = model.d2t[top_i]

            matches = 0
            total_s = 0
            for idx, (a, ng, ot, op) in enumerate(refs):
                pt_t = top_tok[idx].tolist()
                pt_p = top_p[idx].tolist()
                slot_m = sum(1 for j in range(4) if pt_t[j] == ot[j])
                matches += slot_m
                total_s += 4
                print(f"[parity] anchor={a}: cpp={list(ot)} ({[round(x,3) for x in op]}) | pt={pt_t} ({[round(x,3) for x in pt_p]}) | match={slot_m}/4")
            print(f"[parity] TOTAL MATCH: {matches}/{total_s}")
            if matches < total_s // 2:
                print("[parity] WARNING: low parity match — inspect before trusting training!")
                sys.exit(2)

    # Train/val split
    n_val = min(20, max(4, N_seq // 20))
    val_ids = list(range(N_seq - n_val, N_seq))
    train_ids = list(range(N_seq - n_val))
    print(f"[train] Split: {len(train_ids)} train seqs, {len(val_ids)} val seqs")

    slot_w = torch.tensor([1.0, 0.8, 0.6, 0.4], device=device, dtype=torch.float32)

    @torch.no_grad()
    def eval_val(qat_on: bool = False):
        slot_hits = [0, 0, 0, 0]
        slot_tot = [0, 0, 0, 0]
        prefix_sum = 0
        n_anc_tot = 0
        total_kl = 0.0
        for sid in val_ids:
            seq_toks = torch.from_numpy(np.array(tokens_mm[sid])).to(device)
            h0 = torch.from_numpy(np.array(tap16_mm[sid])).to(device, dtype=torch.bfloat16)
            h1 = torch.from_numpy(np.array(tap40_mm[sid])).to(device, dtype=torch.bfloat16)
            hn = torch.from_numpy(np.array(nextn_mm[sid])).to(device, dtype=torch.bfloat16)
            t1 = torch.from_numpy(np.array(top1_mm[sid])).to(device, dtype=torch.long)
            ti = torch.from_numpy(np.array(topk_i_mm[sid])).to(device, dtype=torch.long)
            tp = torch.from_numpy(np.array(topk_p_mm[sid])).to(device, dtype=torch.float32)

            f_all = model.fuse_h(h0, h1, hn, qat_on)
            e_all = lookup_emb(seq_toks, frozen)
            k_eh, v_eh, xc = model.compute_seq_context(e_all[1:], f_all[:-1], frozen, qat_on, tgt_eps)

            anc_pos = torch.arange(32, L - 8, 8, device=device, dtype=torch.long)
            M = anc_pos.shape[0]
            h_outs = model.draft_from_anchors(anc_pos, e_all[anc_pos + 1], f_all[anc_pos], k_eh, v_eh, xc, frozen, qat_on, tgt_eps, K=4)
            logits = F.linear(h_outs, frozen["lm_head_sub"]).float()  # [M, 4, V]
            preds = logits.argmax(dim=-1)  # [M, 4]

            # Teacher prediction for drafting token j is at position (a + 1 + j)
            tgt_pos = anc_pos.unsqueeze(1) + 1 + torch.arange(4, device=device).unsqueeze(0)  # [M, 4]
            tgt_t1 = t1[tgt_pos]  # [M, 4]
            tgt_ti = ti[tgt_pos]  # [M, 4, K_top]
            tgt_p = tp[tgt_pos].exp()
            tgt_p = tgt_p / tgt_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            lsm = F.log_softmax(logits, dim=-1)
            stud_lp = lsm.gather(-1, tgt_ti)
            kl = (tgt_p * (tgt_p.clamp(min=1e-12).log() - stud_lp)).sum(dim=-1).mean().item()
            total_kl += kl

            # Acceptance against teacher argmax (and actual next tokens)
            for j in range(4):
                valid = tgt_t1[:, j] >= 0
                slot_hits[j] += int(((preds[:, j] == tgt_t1[:, j]) & valid).sum().item())
                slot_tot[j] += int(valid.sum().item())
            # Expected accepted draft prefix length (against teacher top-1)
            match_mat = (preds == tgt_t1) & (tgt_t1 >= 0)
            for m_i in range(M):
                acc = 0
                for j in range(4):
                    if match_mat[m_i, j]:
                        acc += 1
                    else:
                        break
                prefix_sum += acc
            n_anc_tot += M

        accs = [slot_hits[j] / max(1, slot_tot[j]) for j in range(4)]
        mean_kl = total_kl / len(val_ids)
        mean_len = prefix_sum / max(1, n_anc_tot)
        return accs, mean_len, mean_kl

    accs0, mlen0, kl0 = eval_val(False)
    print(f"[val step=0 BASELINE] slot_acc={[round(a*100,1) for a in accs0]}% | mean_acc_len={mlen0:.3f}/4 | KL={kl0:.3f}")

    p2d, p1d = model.get_2d_and_1d_params()
    if args.optimizer == "normuon":
        opt = NorMuonHybrid(p2d, p1d, lr_muon=args.lr_muon, lr_adam=args.lr_adam, wd_muon=0.01)
    else:
        adam = torch.optim.AdamW([p for _, p in p2d] + [p for _, p in p1d], lr=args.lr_adam, betas=(0.9, 0.95), weight_decay=0.01)
        opt = None

    total_steps = args.epochs * len(train_ids)
    qat_start_step = int(total_steps * 0.75)
    rng = np.random.default_rng(42)
    step = 0
    t_train = time.time()

    best_mlen = mlen0
    best_kl = kl0
    best_tag = "baseline"
    best_state = {k: v.detach().cpu().clone() for k, v in model.param_map.items()}

    for ep in range(args.epochs):
        order = rng.permutation(train_ids)
        ep_loss = 0.0
        for i_s, sid in enumerate(order):
            step += 1
            qat_on = step >= qat_start_step
            # Cosine LR with 10% linear warmup
            warmup = max(1, int(0.10 * total_steps))
            if step <= warmup:
                lr_mult = step / warmup
            else:
                prog = (step - warmup) / max(1, total_steps - warmup)
                lr_mult = 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

            seq_toks = torch.from_numpy(np.array(tokens_mm[sid])).to(device)
            h0 = torch.from_numpy(np.array(tap16_mm[sid])).to(device, dtype=torch.bfloat16)
            h1 = torch.from_numpy(np.array(tap40_mm[sid])).to(device, dtype=torch.bfloat16)
            hn = torch.from_numpy(np.array(nextn_mm[sid])).to(device, dtype=torch.bfloat16)
            t1 = torch.from_numpy(np.array(top1_mm[sid])).to(device, dtype=torch.long)
            ti = torch.from_numpy(np.array(topk_i_mm[sid])).to(device, dtype=torch.long)
            tp = torch.from_numpy(np.array(topk_p_mm[sid])).to(device, dtype=torch.float32)

            if opt is not None:
                opt.zero_grad()
            else:
                adam.zero_grad(set_to_none=True)
                for g in adam.param_groups:
                    g["lr"] = args.lr_adam * lr_mult

            f_all = model.fuse_h(h0, h1, hn, qat_on)
            e_all = lookup_emb(seq_toks, frozen)
            k_eh, v_eh, xc = model.compute_seq_context(e_all[1:], f_all[:-1], frozen, qat_on, tgt_eps)

            anc_pos = torch.randint(16, L - 6, (args.anchors_per_seq,), device=device, dtype=torch.long)
            h_outs = model.draft_from_anchors(anc_pos, e_all[anc_pos + 1], f_all[anc_pos], k_eh, v_eh, xc, frozen, qat_on, tgt_eps, K=4)

            # Pure FP32 QAD loss (top-32 KL + 0.15 hard CE)
            logits = F.linear(h_outs, frozen["lm_head_sub"]).float()  # [M, 4, V]
            tgt_pos = anc_pos.unsqueeze(1) + 1 + torch.arange(4, device=device).unsqueeze(0)  # [M, 4]
            tgt_t1 = t1[tgt_pos]
            tgt_ti = ti[tgt_pos]
            tgt_lp_raw = tp[tgt_pos]
            tgt_p = tgt_lp_raw.exp()
            tgt_p = tgt_p / tgt_p.sum(dim=-1, keepdim=True).clamp(min=1e-8)

            lsm = F.log_softmax(logits, dim=-1)
            stud_lp = lsm.gather(-1, tgt_ti)
            kl_per_slot = (tgt_p * (tgt_p.clamp(min=1e-12).log() - stud_lp)).sum(dim=-1).mean(dim=0)  # [4]
            loss_kl = (kl_per_slot * slot_w).sum() / slot_w.sum()

            ce_loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), tgt_t1.reshape(-1), ignore_index=-1)
            loss = loss_kl + 0.15 * ce_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

            if opt is not None:
                opt.step(lr_mult)
            else:
                adam.step()

            ep_loss += float(loss.item())
            if step % 100 == 0 or step == qat_start_step:
                tag = "QAT" if qat_on else "QAD"
                print(f"[ep {ep+1} step {step}/{total_steps} {tag}] loss={loss.item():.3f} kl={loss_kl.item():.3f} ce={ce_loss.item():.3f} lr_m={lr_mult:.3f} ({time.time()-t_train:.1f}s)")
            if step == 100:
                accs100, mlen100, kl100 = eval_val(False)
                print(f"[val step=100] slot_acc={[round(a*100,1) for a in accs100]}% | mean_acc_len={mlen100:.3f}/4 | KL={kl100:.3f} (baseline KL={kl0:.3f})")
                if kl100 >= kl0:
                    print(f"[ABORT] step=100 KL ({kl100:.3f}) >= baseline KL ({kl0:.3f}) — exiting with code 3")
                    sys.exit(3)
                if mlen100 > best_mlen or (mlen100 == best_mlen and kl100 < best_kl):
                    best_mlen, best_kl, best_tag = mlen100, kl100, "step100"
                    best_state = {k: v.detach().cpu().clone() for k, v in model.param_map.items()}

        accs, mlen, kl = eval_val(step >= qat_start_step)
        ep_tag = f"EP{ep+1}_{'QAT' if step>=qat_start_step else 'QAD'}"
        print(f"[val EP {ep+1}/{args.epochs} {'QAT' if step>=qat_start_step else 'QAD'}] train_loss={ep_loss/len(train_ids):.3f} | slot_acc={[round(a*100,1) for a in accs]}% | mean_acc_len={mlen:.3f}/4 | KL={kl:.3f} | elapsed={time.time()-t_train:.1f}s")
        if mlen > best_mlen or (mlen == best_mlen and kl < best_kl):
            best_mlen, best_kl, best_tag = mlen, kl, ep_tag
            best_state = {k: v.detach().cpu().clone() for k, v in model.param_map.items()}

    # Restore best checkpoint before final eval & export
    print(f"[train] Restoring BEST checkpoint: {best_tag} (mean_acc_len={best_mlen:.3f}/4, KL={best_kl:.3f})")
    with torch.no_grad():
        for k, v in model.param_map.items():
            v.copy_(best_state[k].to(device=device, dtype=torch.float32))

    # Also check Q4_0 fake-quant eval vs FP32 eval on BEST checkpoint
    accs_f, mlen_f, kl_f = eval_val(False)
    accs_q, mlen_q, kl_q = eval_val(True)
    print(f"[FINAL BEST VAL FP32] slot_acc={[round(a*100,1) for a in accs_f]}% | mean_acc_len={mlen_f:.3f}/4 | KL={kl_f:.3f}")
    print(f"[FINAL BEST VAL Q4_0] slot_acc={[round(a*100,1) for a in accs_q]}% | mean_acc_len={mlen_q:.3f}/4 | KL={kl_q:.3f}")

    os.makedirs(args.out_dir, exist_ok=True)
    export_dpulse_gguf(model, args.dpulse_src, os.path.join(args.out_dir, "dpulse-bonsai25-probe-q8_0.gguf"), GGMLQuantizationType.Q8_0)
    export_dpulse_gguf(model, args.dpulse_src, os.path.join(args.out_dir, "dpulse-bonsai25-probe-q4_0.gguf"), GGMLQuantizationType.Q4_0)
    print(f"[train] TOTAL TRAIN+EXPORT TIME: {time.time()-t_train:.1f}s")


if __name__ == "__main__":
    main()
