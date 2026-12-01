"""
Loading the published LAVT (Yang et al., CVPR 2022; github.com/yz93/LAVT-RIS, GPL-3.0) without modifying its code.

The LAVT source tree is outside this repository (env LAVT_ROOT). Its Swin backbone imports mmcv/mmseg only to load
ImageNet weights at training time, and its bundled BERT code (from transformers 3.0.2) imports `requests` (downloads) and `tokenizers` (fast-tokenizer names) only to
support features not used here; those imports are replaced by stubs, nothing is installed. BERT is built from the bert-base-uncased
config and its weights come from the LAVT checkpoint (`bert_model`), as in LAVT's test.py with --ddp_trained_weights.
"""
from __future__ import annotations
import hashlib, logging, os, sys, types
from pathlib import Path
import torch

LAVT_ROOT = Path(os.environ.get("LAVT_ROOT", str(Path.home() / "third_party" / "LAVT-RIS-main")))
BERT_DIR = Path(os.environ.get("LAVT_BERT_DIR", str(Path.home() / "third_party" / "bert-base-uncased")))
CKPT = {"refcoco": "refcoco.pth", "refcoco+": "refcoco+.pth", "refcocog": "gref_umd.pth"}
IMG_SIZE, MAX_TOKENS = 480, 20
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def _stubs():
    if "mmseg.utils" not in sys.modules:
        mmseg, mu = types.ModuleType("mmseg"), types.ModuleType("mmseg.utils")
        mu.get_root_logger = lambda **k: logging.getLogger("lavt"); mmseg.utils = mu
        sys.modules.update({"mmseg": mmseg, "mmseg.utils": mu})
    if "lib.mmcv_custom" not in sys.modules:
        mc = types.ModuleType("lib.mmcv_custom")
        def _no(*a, **k):
            raise RuntimeError("ImageNet weight loading is not used at test time")
        mc.load_checkpoint = _no
        sys.modules["lib.mmcv_custom"] = mc
    if "requests" not in sys.modules:
        sys.modules["requests"] = types.ModuleType("requests")
    if "tokenizers" not in sys.modules:       # fast-tokenizer names, used only in isinstance checks by the slow one
        tk = types.ModuleType("tokenizers")
        tk.AddedToken = type("AddedToken", (), {}); tk.Encoding = type("Encoding", (), {})
        sys.modules["tokenizers"] = tk
    if str(LAVT_ROOT) not in sys.path:
        sys.path.insert(0, str(LAVT_ROOT))


def sha256(path, chunk=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()


def load(dataset, device="cuda"):
    """-> (lavt model, bert model, tokenizer, checkpoint info); both models in eval mode on `device`."""
    _stubs()
    from lib import segmentation
    from bert.modeling_bert import BertModel
    from bert.configuration_bert import BertConfig
    from bert.tokenization_bert import BertTokenizer
    path = LAVT_ROOT / "checkpoints" / CKPT[dataset]
    ck = torch.load(path, map_location="cpu", weights_only=False)
    args = types.SimpleNamespace(swin_type="base", window12=True, mha="", fusion_drop=0.0)
    model = segmentation.lavt(pretrained="", args=args)
    model.load_state_dict(ck["model"])
    bert = BertModel(BertConfig.from_json_file(str(BERT_DIR / "config.json")))
    bert.pooler = None
    bert.load_state_dict(ck["bert_model"])
    tok = BertTokenizer(str(BERT_DIR / "vocab.txt"))
    info = {"checkpoint": str(path), "sha256": sha256(path), "source": "github.com/yz93/LAVT-RIS (original LAVT weights)"}
    return model.to(device).eval(), bert.to(device).eval(), tok, info


def encode_text(tok, sentences):
    """LAVT's tokenisation: BERT ids with special tokens, truncated/padded to 20 -> (ids [B,20], mask [B,20])."""
    ids = torch.zeros(len(sentences), MAX_TOKENS, dtype=torch.long); att = torch.zeros_like(ids)
    for i, s in enumerate(sentences):
        e = tok.encode(text=s, add_special_tokens=True)[:MAX_TOKENS]
        ids[i, :len(e)] = torch.tensor(e); att[i, :len(e)] = 1
    return ids, att


@torch.no_grad()
def forward(model, bert, images, ids, att):
    """images: normalised [B,3,480,480]; returns 2-class logits [B,2,480,480] (LAVT test.py, lavt model)."""
    emb = bert(ids, attention_mask=att)[0].permute(0, 2, 1)
    return model(images, emb, l_mask=att.unsqueeze(-1))
