"""Coordinate embeddings, bidirectional cross-attention block, and mask-to-box helper for the host second-pass refiner."""
from __future__ import annotations
import math
import torch
import torch.nn as nn


class CoordEmb(nn.Module):
    """Fourier features of (x, y, log token size) in normalised image coordinates -> d."""

    def __init__(self, d, n_freq=8):
        super().__init__()
        self.register_buffer("freq", (2.0 ** torch.arange(n_freq)) * math.pi)
        self.mlp = nn.Sequential(nn.Linear(4 * n_freq + 1, d), nn.GELU(), nn.Linear(d, d))

    def forward(self, xy, size):
        f = xy[..., None] * self.freq
        f = torch.cat([f.sin(), f.cos()], -1).flatten(-2)
        return self.mlp(torch.cat([f, size.log()[..., None].expand(*f.shape[:-1], 1)], -1))


class RefinerBlock(nn.Module):
    """Crop tokens attend to themselves, the text, and the global state; global state and text attend back to the crop."""

    def __init__(self, d, heads, mlp=4):
        super().__init__()
        A = lambda: nn.MultiheadAttention(d, heads, batch_first=True)
        self.c_self, self.c_from_t, self.c_from_v, self.v_from_c, self.t_from_c = A(), A(), A(), A(), A()
        self.ln = nn.ModuleList([nn.LayerNorm(d) for _ in range(10)])
        F_ = lambda: nn.Sequential(nn.Linear(d, mlp * d), nn.GELU(), nn.Linear(mlp * d, d))
        self.c_ffn, self.v_ffn, self.t_ffn = F_(), F_(), F_()

    def forward(self, c, v, w, pad, pc, pv, exchange=True):
        """exchange=False (ablation): crop tokens attend only to themselves and the text without bidirectional exchange."""
        L = self.ln
        h = L[0](c) + pc; c = c + self.c_self(h, h, L[0](c), need_weights=False)[0]
        c = c + self.c_from_t(L[1](c), w, w, key_padding_mask=pad, need_weights=False)[0]
        if exchange:
            kv = L[2](v)
            c = c + self.c_from_v(L[3](c) + pc, kv + pv, kv, need_weights=False)[0]
            kc = L[4](c)
            v = v + self.v_from_c(L[5](v) + pv, kc + pc, kc, need_weights=False)[0]
            w = w + self.t_from_c(L[6](w), kc + pc, kc, need_weights=False)[0]
        c = c + self.c_ffn(L[7](c)); v = v + self.v_ffn(L[8](v)); w = w + self.t_ffn(L[9](w))
        return c, v, w


def mask_to_box(prob, thr=0.5):
    """prob [B,1,R,R] -> tight box (x0,y0,x1,y1) in [0,1] of pixels >= thr (falls back to >= 0.5*max)."""
    B, _, R, _ = prob.shape
    p = prob[:, 0]
    m = p >= thr
    empty = ~m.flatten(1).any(1)
    if empty.any():
        m[empty] = p[empty] >= 0.5 * p[empty].flatten(1).max(1)[0][:, None, None]
    cols, rows = m.any(1), m.any(2)
    ar = torch.arange(R, device=p.device)
    big = torch.full_like(ar, R)
    x0 = torch.where(cols, ar, big).min(1)[0]; x1 = torch.where(cols, ar, -1).max(1)[0] + 1
    y0 = torch.where(rows, ar, big).min(1)[0]; y1 = torch.where(rows, ar, -1).max(1)[0] + 1
    box = torch.stack([x0, y0, x1, y1], 1).float() / R
    bad = (x1 <= x0) | (y1 <= y0)
    box[bad] = torch.tensor([0.0, 0.0, 1.0, 1.0], device=p.device)
    return box
