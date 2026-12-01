# Third-party code, weights and data

This repository contains only the authors' code and results. Everything below is obtained from its original source and
is not redistributed here. The SHA-256 checksums of the third-party weight files we used are listed in `README.md`.

| Component | Used for | Source | Licence |
|---|---|---|---|
| DETRIS code | host model, cross-corpus expert, FLOP counts | https://github.com/jiaqihuang01/DETRIS | MIT |
| DETRIS-L weights (RefCOCO, RefCOCO+, RefCOCOg-umd) | host and cross-corpus expert | linked from the DETRIS README (Hugging Face `thuteam/DETRIS`) | see source |
| DINOv2 ViT-L/14 with registers | DETRIS image encoder | https://github.com/facebookresearch/dinov2 | Apache-2.0 |
| OpenAI CLIP ViT-B/16 weights | DETRIS text encoder; trunk of our verifier | linked from the DETRIS README; https://github.com/openai/CLIP | MIT |
| open_clip (library) | verifier | https://github.com/mlfoundations/open_clip | MIT |
| LAVT code | expert model | https://github.com/yz93/LAVT-RIS | **GPL-3.0** |
| LAVT weights (RefCOCO, RefCOCO+, G-Ref UMD) | expert | linked from the LAVT README | see source |
| BERT base uncased | LAVT text encoder | https://huggingface.co/bert-base-uncased | Apache-2.0 |
| RefCOCO, RefCOCO+, RefCOCOg annotations | data | https://github.com/lichengunc/refer | BSD-2-Clause |
| MS-COCO train2014 images | data | https://cocodataset.org | Flickr terms of use, per image |

**Repository licence structure.** All core fusion, arbitration, verification, refinement, statistical, and table-generation
code in this repository is independent of LAVT and is released under the MIT License (`LICENSE`). The three optional
runtime wrappers `experiments/fusion_if/lavt_common.py`, `lavt_boxes.py`, and `lavt_eval.py` import LAVT at run time
when exporting LAVT probability maps and are licensed under GPL-3.0; see `LICENSE` for details.
