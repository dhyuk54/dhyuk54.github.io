---
title: "DINOv2 概览：不靠任何标注训练出来的通用视觉特征"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv2"]
topics: ["视觉任务"]
weight: 1
tags: ["DINOv2", "自监督", "ViT"]
summary: "一句话概括：DINOv2 是 Meta 在 2023 年发布的一组 ViT 模型（DINOv2: Learning Robust Visual Features without Supervision，TMLR 2024）。它只用图像做自…"
hiddenInHomeList: true
paper:
  title: "DINOv2: Learning Robust Visual Features without Supervision"
  arxiv: "2304.07193"
  code: "https://github.com/facebookresearch/dinov2"
  venue: "TMLR 2024"
---

**一句话概括**：DINOv2 是 Meta 在 2023 年发布的一组 ViT 模型（[DINOv2: Learning Robust Visual Features without Supervision](https://www.alphaxiv.org/abs/2304.07193)，TMLR 2024）。它只用图像做自监督训练，不用文字也不用标签。训练好的 backbone **冻结后直接用**，在分类、分割、深度估计、检索等任务上都能达到或超过 OpenCLIP 这类图文弱监督模型。

作者对目标的描述是：

> "These models should generate visual features that work out of the box on any task, both at the image level, e.g., image classification, and pixel level, e.g., segmentation." — [p. 1](https://www.alphaxiv.org/pdf/2304.07193?page=1)

---

## 1. 先看效果：patch 特征自带"语义部件"

![DINOv2 patch 特征的 PCA 可视化](figures/dinov2_fig1_pca.png)

*Figure 1. 对同一列图像的 patch 特征做 PCA，取前 3 个主成分分别映射到 RGB。姿态、风格甚至物种不同时（比如鸟和飞机），对应部位（翅膀、头部）仍然是相近的颜色。训练时完全没有分割或部件标注。[p. 2](https://www.alphaxiv.org/pdf/2304.07193?page=2)*

这张图最能说明 DINOv2 为什么流行。它的 **patch 级特征**带有跨实例对齐的语义：鸟翅膀和飞机机翼落在颜色空间里相近的位置。所以很多下游工作直接拿 DINOv2 的 patch token 做对应点匹配、分割和机器人感知。

> 这张图的逐步解读见 [Figure 1 详解：PCA 彩色图是怎么画出来的、该怎么读](/posts/dinov2-02/)。

---

## 2. 核心规律：自监督特征也能随规模变强

![模型规模扩展曲线](figures/dinov2_fig2_scaling.png)

*Figure 2. 横轴是 FLOPs。蓝线是 DINOv2 从 ViT-S 到 ViT-g，橙色三角是以往的 SSL 方法，粉色三角是弱监督方法（如 CLIP），粉色虚线是最好的弱监督模型。分割、深度、检索三项中 DINOv2 明显高于虚线；ImageNet 分类和 Video 大致持平。[p. 3](https://www.alphaxiv.org/pdf/2304.07193?page=3)*

几个值得注意的地方：
- **Segmentation、Monocular Depth、Instance Retrieval**：蓝线远离虚线。这类像素级或细粒度任务是 DINOv2 最大的优势。
- **ImageNet-1k、Video**：只是追平弱监督模型，并没有大幅超过。
- 作者的解释是，文本监督只能"近似"图像内容：

> "This form of text-guided pretraining limits the information that can be retained about the image since captions only approximate the rich information in images, and complex pixel-level information may not surface with this supervision." — [p. 2](https://www.alphaxiv.org/pdf/2304.07193?page=2)

---

## 3. 数据：LVD-142M 自动筛选流程

![数据处理流程](figures/dinov2_fig3_data.png)

*Figure 3. 从 12 亿张未筛选的网络图片出发：先做嵌入，再用 copy detection 去重，最后以 ImageNet-22k、Google Landmarks 等精选数据集为 query 做检索，把相似图片补进来，得到 1.42 亿张的 LVD-142M。全程不使用文本或元数据。[p. 4](https://www.alphaxiv.org/pdf/2304.07193?page=4)*

这是 DINOv2 和前人方法拉开差距的关键之一。以往把 SSL 扩展到大规模时，用的都是未筛选数据，效果反而下降。下面这张表直接给出了对比：

![预训练数据来源消融](figures/dinov2_table2_data.png)

*Table 2. 同为 ViT-g、迭代数相同时，未筛选数据（Uncurated）在 Im-A 和 iNat 上明显落后。LVD-142M 在 ImageNet-1k 上与 INet-22k 持平，在其他域上全面领先。[p. 8](https://www.alphaxiv.org/pdf/2304.07193?page=8)*

`★ Insight ─────────────────────────────────────`
- 同样是 1.42 亿张，**未筛选数据比精选数据在 iNat2018 上低了 14 个点**（68.0 对 82.3）。对自监督来说，数据分布的多样性和平衡比数据量本身更关键。
- 检索步骤用的是"以精选集为锚点，去网上找近邻"，思路借鉴了 NLP 里用 Wikipedia 训练的语言模型给网页打分来筛文本（CCNet）的做法。
`─────────────────────────────────────────────────`

---

## 4. 训练目标：DINO + iBOT + 几个稳定性技巧

作者说得很直接，方法本身基本是已有技术的组合：

> "We learn our features with a discriminative self-supervised method that can be seen as a combination of DINO and iBOT losses with the centering of SwAV (Caron et al., 2020). We also add a regularizer to spread features and a short high-resolution training phase." — [p. 5](https://www.alphaxiv.org/pdf/2304.07193?page=5)

数据流如下：

```
                  同一张图片
                      │
        ┌─────────────┴─────────────┐
        ▼                           ▼
  ┌────────────┐              ┌─────────────┐
  │ 全局/局部  │              │ 全局 crop   │
  │ crop       │              │ (不遮挡)    │
  │ + 随机遮挡 │              └─────┬───────┘
  │ patch      │                     ▼
  └─────┬──────┘              ┌─────────────┐
        ▼                     │ Teacher ViT │ ◀── EMA(student 权重)
  ┌────────────┐              └──┬──────┬───┘
  │Student ViT │                 │      │
  └──┬─────┬───┘                 │      │
     │     │                     │      │
 [CLS] [mask patch]           [CLS] [对应 patch]
     │     │                     │      │
     ▼     ▼                     ▼      ▼
  DINO   iBOT                  DINO   iBOT       ← 两个独立的 head
  head   head                  head   head         (untied)
     │     │                     │      │
  softmax softmax        Sinkhorn-Knopp 中心化
     │     │                     │      │
     └──┬──┴──── 交叉熵 ─────────┴──┬───┘
        ▼                           ▼
   L_DINO (图像级)             L_iBOT (patch  级, 掩码重建)
        │
        └────  + L_KoLeo (让 batch 内特征均匀分散)
```

**每个改动各贡献了多少**，可以看消融表：

![iBOT 到 DINOv2 的逐项消融](figures/dinov2_table1_ablation.png)

*Table 1. 以 ViT-L、ImageNet-22k 为设定，从 iBOT 出发逐项叠加改动。k-NN 从 72.9 提升到 82.0。LayerScale 和 Stochastic Depth 会让 linear probe 下降，但作者保留它们是为了避免训练出现 NaN。[p. 8](https://www.alphaxiv.org/pdf/2304.07193?page=8)*

阅读要点：
- **KoLeo 正则**带来的 k-NN 提升最大（+2.3）。另一组消融显示，它让 Oxford 检索提升了 8 个点以上（[p. 9](https://www.alphaxiv.org/pdf/2304.07193?page=9)）。原因是它把特征在超球面上撑开，最近邻检索因此更容易区分。
- **iBOT 的掩码 patch 损失**主要服务于稠密任务。作者称它 "is critical for dense prediction tasks, leading to almost 3% performance improvement"（[p. 9](https://www.alphaxiv.org/pdf/2304.07193?page=9)）。
- 训练末尾有一段**短暂的 518×518 高分辨率训练**，用很少的算力换取分割和深度任务上的收益。

> 训练过程的详细拆解见 [DINOv2 训练过程详解（面向初学者）](/posts/dinov2-03/)。

---

## 5. 工程与蒸馏：小模型是从 ViT-g 蒸出来的

- 实现上用了自研的 FlashAttention、sequence packing（把不同长度的 crop 拼成一条序列，再用 block-diagonal mask 隔开）、跳过计算的 stochastic depth 和 FSDP。论文称 **"around 2× faster using only 1/3 of the memory"**，对比对象是 iBOT 的实现（[p. 6](https://www.alphaxiv.org/pdf/2304.07193?page=6)）。
- ViT-S/B/L 都不是从头训练的，而是由 1.1B 参数的 ViT-g/14 蒸馏得到。蒸馏复用同一个训练循环，用冻结的大模型当 teacher（[p. 7](https://www.alphaxiv.org/pdf/2304.07193?page=7)）。消融显示，蒸馏出的 ViT-L 在 12 个 benchmark 上全部优于从头训练的 ViT-L（[p. 9](https://www.alphaxiv.org/pdf/2304.07193?page=9)）。

`★ Insight ─────────────────────────────────────`
- DINO 系列本身就是"自蒸馏"（student 学 EMA teacher），所以把 teacher 换成冻结的 ViT-g，就几乎不用改代码，直接得到模型压缩流程。这是一个很省事的设计复用。
- 发布的模型 patch size 是 **14**，不是常见的 16。下游使用时输入分辨率最好取 14 的倍数（比如 224、518），否则会被裁剪或插值。
`─────────────────────────────────────────────────`

---

## 6. 已知缺陷：高范数的"伪影 token"

同一团队后来发表的 [Vision Transformers Need Registers](https://www.alphaxiv.org/abs/2309.16588)（ICLR 2024）指出了 DINOv2 的一个问题：

![有无 register 时的注意力图](figures/registers_fig1.png)

*Registers 论文 Figure 1。不加 register 时，DINOv2（以及 DeiT-III、OpenCLIP）的注意力图里有零散的高亮异常点，多数落在背景上。加入几个额外的 register token 后，注意力图变得干净，集中在物体上。[p. 1](https://www.alphaxiv.org/pdf/2309.16588?page=1)*

> "We observe that they are tokens with roughly 10x higher norm at the output and correspond to a small fraction of the total sequence (around 2%). We also show that these tokens appear around the middle layers of the vision transformer, and that they only appear after a sufficiently long training of a sufficiently big transformer." — [Registers, p. 2](https://www.alphaxiv.org/pdf/2309.16588?page=2)

**实际影响**（推断）：如果下游任务直接使用 patch token，比如做无监督目标发现、注意力可视化或稠密匹配，建议优先选官方的 `dinov2_vit*14_reg` 版本（带 register），避免背景区域出现异常 token 带来干扰。

---

## 小结：什么时候用 DINOv2

```
        ┌─────────────────────────┐
        │ 你的任务需要什么特征？  │
        └───────────┬─────────────┘
                    ▼
        ┌─────────────────────────┐
        │ 需要和文本对齐？        │
        │ (零样本分类/图文检索)   │
        └───┬───────────────┬─────┘
         是 │               │ 否
            ▼               ▼
     ┌────────────┐   ┌───────────────────────┐
     │ CLIP/SigLIP│   │ 需要像素级/几何信息？ │
     └────────────┘   │ (分割/深度/对应点)    │
                      └───┬───────────────┬───┘
                       是 │               │ 否（通用分类、检索）
                          ▼               ▼
                ┌─────────────────┐ ┌──────────────┐
                │  DINOv2 (+reg)  │ │ DINOv2 冻结  │
                │  冻结 + 线性头  │ │ + 线性/k-NN  │
                └─────────────────┘ └──────────────┘
```

延伸阅读：后续工作 [DINOv3](https://www.alphaxiv.org/abs/2508.10104)（本次讨论未精读）。
