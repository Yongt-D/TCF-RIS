# 目标一致的可靠性加权融合（TCF）：写定与确认计划

写于 2026-11-29 23:01（+08:00）。此时方法只在 RefCOCO val 上开发过；RefCOCO+ val、RefCOCOg val 上的融合结果和所有 test 划分都还没有看过（宿主细化模块和验证器各自在 val 上的训练监控数字已经看过）。本文件在测试评估开始前写定冻结，后续说明以带日期的补充条目追加在文末。

## 1. 依据（RefCOCO val，单种子，仲裁器 2 折交叉验证）

| 方法 | oIoU | mIoU | P@0.5 | 来源 |
|---|---|---|---|---|
| 宿主 DETRIS-L 第 1 轮 | 76.07 | 77.29 | 89.15 | analysis/hyp_choice_dev_lavt_xdetris_rcp_refcoco_val.json |
| 只细化（第 2 轮在宿主自己的框上） | 77.57 | 79.79 | 89.39 | 同上 |
| 像素平均（细化宿主 + 两个专家，校准 logit 平均） | 79.25 | 79.60 | 89.63 | analysis/hyp_pixel_refcoco_val.json |
| 先选再细化（仲裁器含验证器） | 78.88 | 80.63 | 90.45 | analysis/hyp_pixel_ver_refcoco_val.json |
| 目标内融合（硬选择，仲裁器含验证器） | 79.54 | 80.74 | 90.80 | 同上 |
| **TCF：可靠性加权融合，γ 交叉验证** | **79.82** | **80.84** | **90.91** | analysis/hyp_pixel_weighted_ver_refcoco_val.json |
| TCF，仲裁器不含验证器（γ 交叉验证选到 1） | 79.51 | 80.41 | 90.45 | analysis/hyp_pixel_weighted_nover_refcoco_val.json |

按图像的配对 bootstrap（2000 次，analysis/hyp_bootstrap_weighted_ver_refcoco_val.json）：TCF 比像素平均 oIoU +0.57 [0.31, 0.83]、mIoU +1.24 [1.06, 1.43]；比硬选择的目标内融合 oIoU +0.28 [0.06, 0.50]；比只细化 +2.25 [1.70, 2.81]；比宿主 +3.75 [3.22, 4.28]。γ 网格 {0, 0.5, 1, 2, 4, 8, 16}：两折分别选到 1 和 2；全部 val 上最好的是 2（79.84）。

## 2. 写定的方法

1. 宿主：该数据集的 DETRIS-L 官方权重，第 1 轮不变（448 letterbox，阈值 0.35）。
2. 宿主细化模块：反事实冲突训练（G 0.3 / B 0.2，句子模式，6 个 epoch，种子 7，`scripts/gpu_train.sh`），在该数据集 train 上训练；第 2 轮只在宿主自己的框上运行，使用学习到的门控。三个细化模块已训练完：`refiner_refcoco_s7`（RefCOCO）、`refiner_refcoco+_s7`（RefCOCO+）、`refiner_refcocog_s7`（RefCOCOg）。
3. 专家（训练图像与被评估划分的重叠为 0，analysis/split_overlap.json）：
   - RefCOCO：LAVT（RefCOCO 权重）、DETRIS-L（RefCOCO+ 权重）。
   - RefCOCO+：LAVT（RefCOCO+ 权重）、DETRIS-L（RefCOCO 权重）。
   - RefCOCOg：只有 LAVT（RefCOCOg-umd 权重）。
4. 验证器（verifier.py）：CLIP ViT-B/16（DETRIS 随附的 OpenAI 权重 `$DETRIS_ROOT/pretrain/ViT-B-16.pt`），336 letterbox；前 8 个视觉块冻结并按图缓存，后 4 块和文本塔最后 4 块微调；候选掩码按每个 16 像素块内的面积比例注入为 patch 嵌入，另加框几何项。在该数据集 train 上训练 6 个 epoch（批 16，预训练参数 lr 1e-5、新参数 1e-3，种子 7，每个表达最多 10 个候选），使用第 6 个 epoch 的检查点，不按 val 监控挑选。权重标识：`verifier_refcoco_s7`（RefCOCO）、`verifier_refcoco+_s7`（RefCOCO+）、`verifier_refcocog_s7`（RefCOCOg）。验证器在 RefCOCO 加权融合里贡献 +0.31 oIoU、+0.43 mIoU（上表最后两行），因此保留。
5. 仲裁器（hyp_select.py）：按候选打分的 L2 logistic（λ = 0.01，Newton 法）。候选是宿主和每个专家各自的第 1 轮答案。特征：来源 one-hot、置信度、与之一致的其他来源数（正方形框 IoU ≥ 0.5）、与其他来源的平均框 IoU、框面积、置信度 × 一致数、验证器 logit、它比最好的其他候选高多少、在候选间的 softmax 份额。标签：该候选自己的第 1 轮掩码 IoU ≥ 0.5。val：按图像 id 奇偶 2 折交叉验证；test：在同一数据集 val 的全部句子上拟合（`--save-weights`），每个 test 划分只应用一次（`--fit-from`）。
6. 融合（hyp_pixel.py，`select|weighted@γ`）：每个来源的概率图先做阈值校准，即 logit(p) − logit(该来源的阈值)（DETRIS 0.35，LAVT 0.5）；宿主使用细化后的概率图。权重 w_s ∝ σ(z_s)^γ（归一化），z_s 是仲裁器对来源 s 的目标正确的 logit；加权和 > 0 的像素为前景。γ 从 {0, 0.5, 1, 2, 4, 8, 16} 里选取：使用该数据集 val 上的交叉验证 logit，取全部 val 句子 oIoU 最高的值（RefCOCO：γ = 2）；test 使用该 γ。
7. RefCOCOg 只有两个来源（宿主 + LAVT），流程相同。

## 3. 判据（单种子；test 划分各运行一次）

记 TCF 为上面的方法，“像素平均”为同一组来源（宿主使用细化后的概率图）的校准 logit 平均，即 γ = 0。

在 RefCOCO testA、testB 和 RefCOCO+ testA、testB 这 4 个划分上分别判定：
1. TCF − 宿主第 1 轮 ≥ +2.0 oIoU。
2. TCF − 只细化 ≥ +1.0 oIoU。
3. TCF − 像素平均 > 0 oIoU，且 4 个划分合并（按图像配对 bootstrap，各划分的句子合并）≥ +0.3，95% 区间不含 0。
4. TCF − 像素平均 ≥ +0.5 mIoU。

“TCF 优于像素级融合”成立的条件：3 和 4 在 4 个划分上都成立。1、2 在 4 个划分上都成立时，才表述为“相对宿主和只细化有稳定提升”。

RefCOCOg test 单独报告（只有一个专家），参考标准：TCF − 宿主 ≥ +1.0，TCF − 像素平均 > 0（oIoU 和 mIoU 均成立）。

RefCOCO+ val 和 RefCOCOg val（2 折交叉验证）在本计划写定之后、运行 test 之前先查看一次，作为开发阶段复现核验，不作确认判据，也不据此修改方法。

## 4. test 的运行方式

- 每个 test 划分：宿主第 1 轮与第 2 轮细化（`eval_detris_refiner.py --allow-test`，导出概率图）、专家的概率图（`lavt_boxes.py` / `detris_boxes.py --allow-test --dump-maps`）、验证器缓存与打分（`verifier.py --allow-test`）。
- CPU：`hyp_select.py --fit-from`（val 上 `--save-weights` 保存的权重）→ `hyp_pixel.py --gammas <val 上选定的 γ>,0` → `hyp_bootstrap.py`。
- 每个划分只运行一次；脚本、运行日志和 JSON 全部归档保存。

## 补充（2026-11-30 01:45）

全部 5 个 test 划分已按第 4 节各运行一次，方法和判据未作任何改动。结果与机械判定见同目录下的 `TCF_test_result_2026-11-30.zh.md` 及 `experiments/fusion_if/analysis/tcf_test_verdict.json`：第 3 节的 4 条判据在全部 4 个划分上均满足，RefCOCOg 的参考标准亦满足。
