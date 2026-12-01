"""
Loading the published DETRIS (Huang et al., AAAI 2025; github.com/jiaqihuang01/DETRIS, MIT) without modifying its code.

The DETRIS source tree and weights are outside this repository (env DETRIS_ROOT; checkpoints/ and pretrain/ inside it).
Its model code imports `loguru` (logging) and `fvcore.nn.weight_init` (imported, never used); both are replaced by stubs,
nothing is installed. xFormers is optional in the bundled DINOv2 code and is not used. The official data pipeline
(lmdb/pyarrow/cv2) is not used either: images and masks come from our RefCOCO loader, and the letterbox / inverse warp
of DETRIS's dataset.py and engine.inference are reimplemented here with torch (`warp_affine`).
"""
from __future__ import annotations
import hashlib, logging, os, sys, types
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F

DETRIS_ROOT = Path(os.environ.get("DETRIS_ROOT", str(Path.home() / "third_party" / "DETRIS-main")))
CKPT = {"refcoco": "lagre_refcoco.pth", "refcoco+": "large_refcoco+.pth", "refcocog": "large_refcocog_u.pth"}
CONFIG = {"refcoco": "config/refcoco/DETRIS_large.yaml", "refcoco+": "config/refcoco+/DETRIS_large.yaml",
          "refcocog": "config/refcocog_u/DETRIS_large.yaml"}
MEAN = (0.48145466, 0.4578275, 0.40821073)
STD = (0.26862954, 0.26130258, 0.27577711)
THRESH = 0.35                       # engine.inference: pred > 0.35 after sigmoid and inverse warp


def _stubs():
    if "loguru" not in sys.modules:
        lg = types.ModuleType("loguru"); log = logging.getLogger("detris")
        log.catch = lambda f: f
        lg.logger = log
        sys.modules["loguru"] = lg
    if "fvcore.nn.weight_init" not in sys.modules:
        fv, fn, wi = types.ModuleType("fvcore"), types.ModuleType("fvcore.nn"), types.ModuleType("fvcore.nn.weight_init")
        fv.nn = fn; fn.weight_init = wi
        sys.modules.update({"fvcore": fv, "fvcore.nn": fn, "fvcore.nn.weight_init": wi})
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    if str(DETRIS_ROOT) not in sys.path:
        sys.path.insert(0, str(DETRIS_ROOT))


def gpu_guard(margin_gb=1.5, need_gb=0.0):
    """Cap this process at (free GPU memory at start - margin) so it fails with OOM instead of spilling into
    shared system memory (spilling into shared system memory degrades throughput). Refuses to start below need_gb."""
    free, total = torch.cuda.mem_get_info()
    cap = free - margin_gb * 2**30
    if cap < need_gb * 2**30 or cap <= 0:
        sys.exit(f"only {free / 2**30:.1f} GiB free on the GPU; not starting")
    torch.cuda.set_per_process_memory_fraction(cap / total)
    print(f"GPU memory cap {cap / 2**30:.1f} GiB (free {free / 2**30:.1f} - margin {margin_gb})", flush=True)
    return cap


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load_cfg(dataset):
    """Flatten the DETRIS yaml (DATA/TRAIN/TEST sections) into a namespace; pretrain paths made absolute."""
    import yaml
    raw = yaml.safe_load(open(DETRIS_ROOT / CONFIG[dataset]))
    cfg = types.SimpleNamespace(**{k: v for sec in raw.values() for k, v in sec.items()})
    cfg.clip_pretrain = str(DETRIS_ROOT / cfg.clip_pretrain)
    cfg.dino_pretrain = str(DETRIS_ROOT / cfg.dino_pretrain)
    return cfg


def load(dataset, device="cuda"):
    """-> (DETRIS model in eval mode on `device`, tokenizer function, cfg, checkpoint info)."""
    _stubs()
    from model.segmenter import DETRIS
    from utils.simple_tokenizer import SimpleTokenizer
    cfg = load_cfg(dataset)
    model = DETRIS(cfg)
    path = DETRIS_ROOT / "checkpoints" / CKPT[dataset]
    ck = torch.load(path, map_location="cpu", weights_only=True)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ck["state_dict"].items()}
    model.load_state_dict(sd, strict=True)
    tk = SimpleTokenizer()
    sot, eot = tk.encoder["<|startoftext|>"], tk.encoder["<|endoftext|>"]

    def tokenize(sentences):
        """utils.dataset.tokenize(sent, word_len, truncate=True) for a list of sentences -> [B, word_len]."""
        out = torch.zeros(len(sentences), cfg.word_len, dtype=torch.long)
        for i, s in enumerate(sentences):
            t = [sot] + tk.encode(s) + [eot]
            if len(t) > cfg.word_len:
                t = t[:cfg.word_len]; t[-1] = eot
            out[i, :len(t)] = torch.tensor(t)
        return out

    info = {"checkpoint": str(path), "sha256": sha256(path), "config": CONFIG[dataset],
            "source": "github.com/jiaqihuang01/DETRIS, huggingface.co/thuteam/DETRIS (official weights)"}
    return model.to(device).eval(), tokenize, cfg, info


def letterbox_mat(h, w, size):
    """DETRIS getTransformMat: keep aspect ratio, centre in size x size. -> (mat orig->input, mat_inv input->orig)."""
    s = min(size / h, size / w)
    bx, by = (size - w * s) / 2.0, (size - h * s) / 2.0
    mat = np.array([[s, 0, bx], [0, s, by]], np.float64)
    inv = np.array([[1 / s, 0, -bx / s], [0, 1 / s, -by / s]], np.float64)
    return mat, inv


def warp_affine(src, M, out_hw, border=0.0):
    """cv2.warpAffine(src, M, (W, H), flags=INTER_CUBIC, borderValue=border) for src [C,H,W] float:
    dst(x, y) = src(M^-1 [x, y, 1]), bicubic (a = -0.75 in both), constant border."""
    C, H, W = src.shape; Ho, Wo = out_hw
    A = np.vstack([M, [0, 0, 1]]); Ai = torch.tensor(np.linalg.inv(A)[:2], dtype=torch.float32, device=src.device)
    ys, xs = torch.meshgrid(torch.arange(Ho, device=src.device, dtype=torch.float32),
                            torch.arange(Wo, device=src.device, dtype=torch.float32), indexing="ij")
    p = torch.stack([xs, ys, torch.ones_like(xs)], -1) @ Ai.T          # [Ho,Wo,2] source pixel coords
    grid = torch.stack([2 * p[..., 0] / (W - 1) - 1, 2 * p[..., 1] / (H - 1) - 1], -1)[None]
    b = torch.as_tensor(border, dtype=src.dtype, device=src.device).reshape(-1, 1, 1)
    out = F.grid_sample((src - b)[None], grid, mode="bicubic", padding_mode="zeros", align_corners=True)[0]
    return out + b


def preprocess(img_u8, size):
    """img_u8 [3,H,W] uint8 RGB -> (normalised [3,size,size], mat_inv). Matches RefDataset: cubic warp with the
    mean colour as border, uint8 saturation, /255, CLIP mean/std."""
    _, h, w = img_u8.shape
    mat, inv = letterbox_mat(h, w, size)
    border = torch.tensor([round(m * 255) for m in MEAN], dtype=torch.float32)
    x = warp_affine(img_u8.float(), mat, (size, size), border.to(img_u8.device)).clamp(0, 255).round() / 255
    mean = torch.tensor(MEAN, device=x.device).reshape(3, 1, 1); std = torch.tensor(STD, device=x.device).reshape(3, 1, 1)
    return (x - mean) / std, inv


@torch.no_grad()
def predict_prob(model, x, words, inv, hw):
    """engine.inference for a batch of sentences on one image: logits -> sigmoid -> bicubic to input size
    (align_corners=True) -> inverse warp to the original size. Returns probabilities [B,H,W]."""
    pred = torch.sigmoid(model(x, words).float())                       # [B,1,h',w']
    size = x.shape[-1]
    if pred.shape[-2:] != (size, size):
        pred = F.interpolate(pred, size=(size, size), mode="bicubic", align_corners=True)
    return torch.stack([warp_affine(p, inv, hw, 0.0)[0] for p in pred])
