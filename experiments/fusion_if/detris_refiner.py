"""Second-pass boundary refinement module on top of frozen DETRIS-L.

Round 1 runs the official frozen DETRIS-L at 448 letterbox resolution to obtain global decoder tokens and the
initial mask. A square crop around the predicted mask box (1.25x side, minimum 0.2 of frame) is re-encoded by
frozen DETRIS at crop resolution; one bidirectional RefinerBlock exchanges features between crop, global, and
text tokens before compositing the refined crop prediction inside the box via a learned scalar gate.
"""
from __future__ import annotations
import copy
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.ops import roi_align

from experiments.fusion_if import detris_common as DC
from experiments.fusion_if.refiner_arch import RefinerBlock, CoordEmb, mask_to_box


@torch.no_grad()
def detris_features(m, x, words):
    """Frozen DETRIS up to the decoder. -> fq [B,512,h,w], word [B,L,512], state [B,512], pad [B,L]."""
    pad = torch.zeros_like(words).masked_fill_(words == 0, 1).bool()
    vis, word, state = m.fusion(x, words, m.txt_backbone, m.dinov2)
    fq = m.neck(vis, state); b, c, h, w = fq.shape
    fq = m.decoder(fq, word, pad).reshape(b, c, h, w)
    return fq, word, state, pad


def square_box(box, scale=1.25, min_size=0.2):
    """Square around the box centre with side max(w,h)*scale (>= min_size, <= 1), shifted inside [0,1]."""
    c = (box[:, :2] + box[:, 2:]) / 2
    s = ((box[:, 2:] - box[:, :2]).max(1, keepdim=True)[0] * scale).clamp(min=min_size, max=1.0)
    lo = (c - s / 2).clamp(min=0.0); lo = torch.minimum(lo, 1.0 - s)
    return torch.cat([lo, lo + s], 1)


def crop_matrix(mat, box, size, frame):
    """Affine original pixels -> crop pixels for a box (normalised in the letterbox frame of side `frame`)."""
    k = size / (float(box[2] - box[0]) * frame)
    M = mat.copy() * k
    M[0, 2] = k * (mat[0, 2] - float(box[0]) * frame); M[1, 2] = k * (mat[1, 2] - float(box[1]) * frame)
    return M


def zero_(m):
    for p in m.parameters():
        nn.init.zeros_(p)


class DetrisRefiner(nn.Module):
    def __init__(self, detris, d=512, heads=8, crop_grid=16, out_res=448, gate_bias=-4.0, fixed_gate=None, exchange=True,
                 outside_gate=False):
        super().__init__()
        self.crop_grid, self.out_res = crop_grid, out_res
        self.fixed_gate, self.exchange = fixed_gate, exchange          # ablations: constant gate; no crop<->global attention
        self.coord = CoordEmb(d)
        self.block = RefinerBlock(d, heads)
        for a in (self.block.c_self, self.block.c_from_t, self.block.c_from_v, self.block.v_from_c, self.block.t_from_c):
            zero_(a.out_proj)
        for f in (self.block.c_ffn, self.block.v_ffn, self.block.t_ffn):
            zero_(f[-1])
        self.g_head = copy.deepcopy(detris.proj).float().requires_grad_(True)
        self.c_head = copy.deepcopy(detris.proj).float().requires_grad_(True)
        self.gate = nn.Sequential(nn.LayerNorm(d), nn.Linear(d, 1))
        nn.init.zeros_(self.gate[1].weight); nn.init.constant_(self.gate[1].bias, gate_bias)
        self.ogate = None                                                 # learned outside suppression (beta), off by default
        if outside_gate:
            self.ogate_ln = nn.LayerNorm(d)
            self.ogate = nn.Linear(d + 2, 1)
            nn.init.zeros_(self.ogate.weight); nn.init.constant_(self.ogate.bias, gate_bias)
        o = (torch.arange(out_res) + 0.5) / out_res
        self.register_buffer("o_xy", torch.stack(torch.meshgrid(o, o, indexing="xy"), -1))   # [R,R,2]
        cg = (torch.arange(crop_grid) + 0.5) / crop_grid
        self.register_buffer("c_uv", torch.stack(torch.meshgrid(cg, cg, indexing="xy"), -1).view(-1, 2))

    def global_xy(self, g):
        u = (torch.arange(g, device=self.o_xy.device) + 0.5) / g
        return torch.stack(torch.meshgrid(u, u, indexing="xy"), -1).view(-1, 2)

    def composite(self, p_g, c_logit, box, alpha, beta=None):
        """p_g [B,1,R,R] probabilities in the frame; crop mask placed into its box through a soft indicator."""
        lo, wh = box[:, None, None, :2], (box[:, 2:] - box[:, :2])[:, None, None, :]
        uv = (self.o_xy[None] - lo) / wh * 2 - 1
        p_c = F.grid_sample(torch.sigmoid(c_logit.float()), uv, mode="bilinear", padding_mode="border", align_corners=False)
        inside = torch.sigmoid((1 - uv.abs()) / 0.02).prod(-1)[:, None]
        a = alpha[:, :, None, None] * inside
        out = (1 - a) * p_g + a * p_c
        if beta is not None:                                              # outside the box: p_g * (1 - beta)
            out = out * (1 - beta[:, :, None, None] * (1 - inside))
        return out

    def forward(self, fq_g, word, state, pad, fq_c, box):
        """fq_g [B,512,G,G] round-1 decoder features; fq_c [B,512,g,g] crop features (pixels or feature zoom);
        box [B,4] the crop box in the frame. -> dict with final prob [B,1,R,R], crop logits, gate."""
        B, C, G, _ = fq_g.shape
        v = fq_g.float().flatten(2).transpose(1, 2)                          # [B,G*G,C]
        c = fq_c.float().flatten(2).transpose(1, 2)
        w = word.float()
        gxy = self.global_xy(G)
        pv = self.coord(gxy, torch.full_like(gxy[:, 0], 1.0 / G))
        wh = box[:, 2:] - box[:, :2]
        c_xy = box[:, None, :2] + self.c_uv[None] * wh[:, None]
        pc = self.coord(c_xy, (wh.mean(1, keepdim=True) / self.crop_grid).expand(-1, c_xy.shape[1]))
        c, v, w = self.block(c, v, w, pad, pc, pv, exchange=self.exchange)
        st = state.float()
        g_logit = self.g_head(v.transpose(1, 2).reshape(B, C, G, G), st)
        g = self.crop_grid
        c_logit = self.c_head(c.transpose(1, 2).reshape(B, C, g, g), st)
        alpha = torch.sigmoid(self.gate(c.mean(1)).float()) if self.fixed_gate is None \
            else torch.full((B, 1), float(self.fixed_gate), device=c.device)
        p_g = F.interpolate(torch.sigmoid(g_logit.float()), size=(self.out_res,) * 2, mode="bicubic", align_corners=True).clamp(0, 1)
        beta = None
        if self.ogate is not None:
            # inputs: pooled crop tokens, share of the global map inside the box, mean crop probability
            lo, wh_ = box.float()[:, None, None, :2], (box.float()[:, 2:] - box.float()[:, :2])[:, None, None, :]
            ins = torch.sigmoid((1 - ((self.o_xy[None] - lo) / wh_ * 2 - 1).abs()) / 0.02).prod(-1)[:, None]
            m_in = (p_g * ins).flatten(1).sum(1, keepdim=True) / p_g.flatten(1).sum(1, keepdim=True).clamp(min=1e-6)
            cm = torch.sigmoid(c_logit.float()).flatten(1).mean(1, keepdim=True)
            beta = torch.sigmoid(self.ogate(torch.cat([self.ogate_ln(c.mean(1)), m_in, cm], 1)).float())
        out = {"prob": self.composite(p_g, c_logit, box.float(), alpha, beta), "c_logit": c_logit, "alpha": alpha, "g_logit": g_logit}
        if beta is not None:
            out["beta"] = beta
        return out


class Rounds:
    """Frozen DETRIS calls and box/crop geometry around DetrisRefiner (no parameters of its own)."""

    def __init__(self, detris, global_size=448, crop_size=224, box_scale=1.25, box_min=0.2):
        self.m, self.G, self.S = detris, global_size, crop_size
        self.box_scale, self.box_min = box_scale, box_min

    def round1(self, imgs, words):
        """imgs: list of uint8 [3,H,W] (one per sentence row). -> features, round-1 prob in the frame [B,1,G,G] (G=global size)."""
        xs, mats = [], []
        for im in imgs:
            _, h, w = im.shape
            mat, _ = DC.letterbox_mat(h, w, self.G)
            xs.append(DC.preprocess(im, self.G)[0]); mats.append(mat)
        x = torch.stack(xs)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fq, word, state, pad = detris_features(self.m, x, words)
            logit = self.m.proj(fq, state)
        p1 = F.interpolate(torch.sigmoid(logit.float()), size=(self.G, self.G), mode="bicubic", align_corners=True).clamp(0, 1)
        return fq, word, state, pad, p1, mats

    def boxes(self, p1, policy, gt=None, tf_prob=0.0, tf_jitter=0.1, gen=None, ext=None):
        """ext: [B,4] external target hypothesis (tight box in the frame) for policy 'ext'; NaN rows fall back to pred."""
        B, dev = p1.shape[0], p1.device
        pred = square_box(mask_to_box(p1, thr=DC.THRESH), self.box_scale, self.box_min)
        if tf_prob > 0 and gt is not None:                                  # teacher forcing with jittered GT boxes
            use = torch.rand(B, device=dev, generator=gen) < tf_prob
            if use.any():
                gb = mask_to_box(gt[use]); c = (gb[:, :2] + gb[:, 2:]) / 2; s = gb[:, 2:] - gb[:, :2]
                c = c + (torch.rand(c.shape, device=dev, generator=gen) - 0.5) * (2 * tf_jitter) * s
                s = s * (1.0 + 0.4 * torch.rand(s.shape, device=dev, generator=gen))
                pred[use] = square_box(torch.cat([c - s / 2, c + s / 2], 1).clamp(0, 1), self.box_scale, self.box_min)
        if policy in ("pred", "featzoom"):
            return pred
        if policy == "oracle":
            return square_box(mask_to_box(gt), self.box_scale, self.box_min)
        if policy == "ext":
            bad = torch.isnan(ext).any(1, keepdim=True)
            return torch.where(bad, pred, square_box(ext.nan_to_num(0.0).clamp(0, 1), self.box_scale, self.box_min))
        side = pred[:, 2:3] - pred[:, 0:1]
        if policy == "center":
            lo = (0.5 - side / 2).expand(-1, 2)
        elif policy == "random":
            lo = torch.rand(B, 2, device=dev, generator=gen) * (1 - side)
        else:
            raise ValueError(policy)
        return torch.cat([lo, lo + side], 1)

    def crops(self, imgs, mats, box, words, fq_g=None, featzoom=False):
        """Crop features [B,512,g,g]: re-encode the box from the original image, or roi_align fq_g over it (featzoom)."""
        g = self.S // 14
        if featzoom:
            G = fq_g.shape[-1]
            rois = torch.cat([torch.arange(len(box), device=box.device)[:, None].float(), box * G], 1)
            return roi_align(fq_g.float(), rois, output_size=g, spatial_scale=1.0, sampling_ratio=2, aligned=True)
        border = torch.tensor([round(m * 255) for m in DC.MEAN], dtype=torch.float32, device=box.device)
        mean = torch.tensor(DC.MEAN, device=box.device).view(3, 1, 1); std = torch.tensor(DC.STD, device=box.device).view(3, 1, 1)
        xs = []
        for im, mat, bx in zip(imgs, mats, box.tolist()):
            M = crop_matrix(mat, bx, self.S, self.G)
            x = DC.warp_affine(im.float(), M, (self.S, self.S), border).clamp(0, 255).round() / 255
            xs.append((x - mean) / std)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            fq, *_ = detris_features(self.m, torch.stack(xs), words)
        return fq
