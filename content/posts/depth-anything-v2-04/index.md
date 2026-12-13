---
title: "DA-2K 评测基准与实验"
date: 2026-12-13T12:45:37+09:00
draft: false
categories: [论文笔记]
series: ["DepthAnythingV2"]
weight: 4
topics: ["视觉任务"]
tags: ["DepthAnythingV2", "深度估计", "自监督"]
summary: "先看一个“奇怪”的结果：在传统的 5 个零样本基准上，V2 只和 V1 打平。论文的说法是在两个数据集上略差；单看 ViT-L 这一行，NYU-D、Sintel、ETH3D 三项都略差（Table 2，p. 8）："
hiddenInHomeList: true
paper:
  title: "Depth Anything V2"
  arxiv: "2406.09414"
  code: "https://github.com/DepthAnything/Depth-Anything-V2"
  venue: "NeurIPS 2024"
---

> 对应论文第 6、7.2、7.3 节与附录 B.1、B.5、B.8、C。上一篇：[三步训练流程与损失函数](/posts/depth-anything-v2-03/)。

---

## 1. 为什么要另建一个基准

先看一个“奇怪”的结果：在传统的 5 个零样本基准上，V2 只和 V1 打平。论文的说法是在两个数据集上略差；单看 ViT-L 这一行，NYU-D、Sintel、ETH3D 三项都略差（Table 2，[p. 8](https://www.alphaxiv.org/pdf/2406.09414?page=8)）：

| ViT-L | KITTI AbsRel ↓ | NYU-D AbsRel ↓ | Sintel AbsRel ↓ | ETH3D AbsRel ↓ | DIODE AbsRel ↓ |
|---|---|---|---|---|---|
| V1 | 0.076 | **0.043** | **0.458** | **0.127** | 0.066 |
| V2 | **0.074** | 0.045 | 0.487 | 0.131 | 0.066 |

作者认为问题出在**基准本身**，有三个缺陷（[p. 7](https://www.alphaxiv.org/pdf/2406.09414?page=7)）：

```
旧基准的三个问题
├── 标签噪声：NYU-D 里镜子、细结构的“真值”是错的（Figure 8）
│              → 更好的模型反而得分更低
├── 多样性差：NYU-D 只有几个室内房间，KITTI 只有几条街
└── 分辨率低：大多约 500×500，而现代相机常是 1000×2000
```

> [!tip] Insight
> “更好的模型得分更低”并不是 V2 独有的现象。论文指出 MiDaS V3.1 和 Metric3D V2 也遇到过（[p. 8](https://www.alphaxiv.org/pdf/2406.09414?page=8)）。**当真值本身有噪声时，指标会惩罚“比真值更准”的预测。**

---

## 2. DA-2K 怎么建

**核心思路**：给每个像素标注深度不现实，所以只标**稀疏的点对**：在图上选两个点，标出哪个更近（这种做法借鉴自 DIW 数据集）。

**两条选点流水线**（[p. 7–8](https://www.alphaxiv.org/pdf/2406.09414?page=7)）：

```
流水线 1（自动 + 人工）
  SAM 预测物体 mask → 取 mask 的提示点作为候选像素 → 随机配对
        │
        ▼
  4 个模型投票：V1、Marigold、Geowizard、V2
        │
   ┌────┴─────┐
 全部同意    有分歧
   │           │
 跳过，重新采样  └──▶ 人工标注（可以跳过拿不准的）
                     只弹出预测深度比 > 3 的点对（附录 C.3）

流水线 2（纯人工）
  专门挑模型可能全错的难点对，作为对流水线 1 的补充
  （“透明”和“物体”两类场景只用这条流水线）
```

所有标注都由另外两名标注员复核。最终有 **1000 张图、2000 个点对**，大多数图是 1500×2000 的高分辨率图。

**8 类场景**（Figure 9b）：室内 20%、室外 17%、风格恶劣（雾、夜、模糊）16%、非真实图（AI 生成、绘画、卡通）15%、透明/反光 10%、航拍 9%、物体 7%、水下 6%。图片是用 GPT-4 为每类场景生成关键词后，从 Flickr 下载的。

**作者对 DA-2K 的定位**：不是要取代现有基准。稀疏的点对远远不够做场景重建，但它可以作为稠密深度的**前置检验**，也可以帮用户在特定场景下快速挑选模型。

---

## 3. 结果

### 3.1 DA-2K（Table 3，[p. 8](https://www.alphaxiv.org/pdf/2406.09414?page=8)）

| 模型 | 准确率 |
|---|---|
| DepthFM | 85.8% |
| Marigold | 86.8% |
| Geowizard | 88.1% |
| Depth Anything V1 | 88.5% |
| **V2 ViT-S（25M）** | **95.3%** |
| V2 ViT-B | 97.0% |
| V2 ViT-L | 97.1% |
| V2 ViT-G | 97.4% |

### 3.2 迁移到度量深度（Table 4，[p. 9](https://www.alphaxiv.org/pdf/2406.09414?page=9)）

沿用 ZoeDepth 的流程，只把编码器换成 V2 的，然后在 NYU-D 和 KITTI 上微调。论文强调最小的 ViT-S 已经超过了同为 ViT-L 级的 ZoeDepth；但看下表，ViT-S 的 δ1 还略低于 VPD：

| NYU-D | δ1 ↑ | AbsRel ↓ |
|---|---|---|
| ZoeDepth | 0.951 | 0.077 |
| VPD（之前最好） | 0.964 | 0.069 |
| **V2 ViT-S** | 0.961 | 0.073 |
| **V2 ViT-L** | **0.984** | **0.056** |

但作者也指出：在 NYU、KITTI 上微调的模型会继承这两个数据集的标签噪声，细节差、对透明物体也不鲁棒。所以**官方发布的度量深度模型**改为在 Hypersim（室内）和 Virtual KITTI（室外）两个**合成**数据集上微调。两者的差别见 [模型结构与代码对照](/posts/depth-anything-v2-05/)。

### 3.3 其他亮点

- **透明表面**（Table 12，[p. 13](https://www.alphaxiv.org/pdf/2406.09414?page=13)）：零样本 δ1 方面，MiDaS 为 0.259，V1 为 0.535，V2 为 **0.836**。用比赛训练数据简单微调后达到 0.912，第一名是 0.917。
- **语义分割**（Table 8，[p. 12](https://www.alphaxiv.org/pdf/2406.09414?page=12)）：把 V2 编码器接到 Mask2Former 上，ADE20K 达到 58.6 mIoU（ViT-L）。深度预训练也带来了很强的语义能力。
- **推理时提高分辨率**（附录 B.8，[p. 14](https://www.alphaxiv.org/pdf/2406.09414?page=14)）：输入分辨率从 518 提高到 2 倍、4 倍，深度图会越来越锐利（Figure 11）。代码里对应的就是 `--input-size` 参数（见 [模型结构与代码对照](/posts/depth-anything-v2-05/)）。

> [!tip] Insight
> “推理时提高分辨率就更锐利”说明模型学到的是**局部**的深度线索，而不是把整张图当作固定大小来记忆。这和 DINOv2 的 patch 特征“自带语义部件”的性质有关（见 [DINOv2 Figure 1 详解](/posts/dinov2-02/)）。不过这是我的推测，论文没有解释原因。
