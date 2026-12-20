---
title: "Depth Anything V2 概览：用合成数据换掉真实标注"
date: 2026-12-13T12:45:37+09:00
draft: false
categories: [论文笔记]
series: ["DepthAnythingV2"]
weight: 1
topics: ["视觉任务"]
tags: ["DepthAnythingV2", "深度估计", "自监督"]
summary: "一句话概括：Depth Anything V2 是 HKU 和 TikTok 在 2024 年发布的单目深度估计模型（Depth Anything V2，NeurIPS 2024）。它没有提出新结构，只改了数据配方：用合成图训练一个最大的…"
hiddenInHomeList: true
paper:
  title: "Depth Anything V2"
  arxiv: "2406.09414"
  code: "https://github.com/DepthAnything/Depth-Anything-V2"
  venue: "NeurIPS 2024"
---

**一句话概括**：Depth Anything V2 是 HKU 和 TikTok 在 2024 年发布的单目深度估计模型（[Depth Anything V2](https://www.alphaxiv.org/abs/2406.09414)，NeurIPS 2024）。它没有提出新结构，只改了**数据配方**：用合成图训练一个最大的教师模型，再让它给 6200 万张真实图打伪标签，最后用这些伪标签图训练 25M 到 1.3B 参数的一系列学生模型。

---

## 1. 背景：两条路线各有短板

单目深度估计（Monocular Depth Estimation，MDE）就是从**一张**图片估计每个像素离相机多远。目前能处理任意图片的模型分两派：

```
           单目深度估计（开放世界）
                   │
       ┌───────────┴────────────┐
       ▼                        ▼
  判别式模型                 生成式模型
  DINOv2 / BEiT 编码器       Stable Diffusion 去噪
  代表：Depth Anything V1    代表：Marigold
  ✓ 鲁棒、快、有多种尺寸     ✓ 细节好、透明/反光物体好
  ✗ 细节粗、透明物体差       ✗ 慢、大、复杂布局容易错
```

![Figure 2：V1 和 Marigold 的典型失败](figures/dav2_figure2.png)

*Figure 2. 第一行：黑白条纹的房间。Marigold 被条纹纹理误导，把墙面画成了起伏的曲面；V1 正确判断出房间的纵深。第二行：篮网。Marigold 画出了每一根网线，V1 把网糊成了一片。[p. 2](https://www.alphaxiv.org/pdf/2406.09414?page=2)*

![Table 1：理想深度模型应具备的六个属性](figures/dav2_table1.png)

*Table 1. 细节、透明物体、反光、复杂场景、效率、可迁移性：Marigold 只占前三项，V1 只占后三项，V2 的目标是六项全占。[p. 2](https://www.alphaxiv.org/pdf/2406.09414?page=2)*

---

## 2. 论文的三问三答

作者把整篇论文组织成三个问题（[p. 3](https://www.alphaxiv.org/pdf/2406.09414?page=3)）：

| | 问题 | 回答 | 详见 |
|---|---|---|---|
| Q1 | V1 细节粗，是判别式模型本身的问题吗？必须换成扩散模型吗？ | **不是**。判别式模型也能出细节，关键是把真实标注图全部换成精确的合成图 | [真实标注的问题与合成数据](/posts/depth-anything-v2-02/) |
| Q2 | 合成数据这么好，为什么以前大家还在用真实图？ | 合成图有**分布偏移**和**场景覆盖窄**两个硬伤 | [真实标注的问题与合成数据](/posts/depth-anything-v2-02/) |
| Q3 | 怎么既保留合成数据的精度，又避开它的硬伤？ | 只用合成图训练**最大**的教师，再用大规模**伪标签真实图**把知识传给学生 | [三步训练流程与损失函数](/posts/depth-anything-v2-03/) |

---

## 3. 整体流程

```
 595K 合成图（精确但窄）             6200 万无标注真实图（广但没标签）
          │                                      │
          ▼                                      │
 ┌──────────────────────┐   推理打标签            │
 │ 教师：DINOv2-G       │   ──────────────────────▶ ▼
 │ （1.3B，只看合成图） │                6200 万伪标签真实图
 └──────────────────────┘                        │
                                                 ▼
                           ┌───────────────────────────────────────┐
                           │ 学生：DINOv2-S / B / L / G            │
                           │ 只在伪标签真实图上训练（不再用合成图）│
                           └───────────────────────────────────────┘
```

和 V1 的区别一目了然：

| | V1 | V2 |
|---|---|---|
| 有标签数据 | 150 万**真实**标注图 | 59.5 万**合成**图 |
| 教师 | ViT-L | **ViT-G**（1.3B） |
| 学生训练数据 | 真实标注图 + 伪标签图 | **只用**伪标签图 |
| 无标签数据 | 6200 万（8 个数据集） | 同样的 6200 万 |

---

## 4. 结论先看

- **DA-2K 自建基准**：最小的 ViT-S（25M）准确率 95.3%，高于 Marigold（86.8%）和 V1（88.5%）；ViT-G 达到 97.4%（Table 3，[p. 8](https://www.alphaxiv.org/pdf/2406.09414?page=8)）。
- **传统基准**（KITTI、NYU-D 等）：和 V1 基本持平，个别数据集略差（Table 2，[p. 8](https://www.alphaxiv.org/pdf/2406.09414?page=8)）。作者认为这些基准本身有噪声，反映不出细节上的进步，详见 [DA-2K 评测基准与实验](/posts/depth-anything-v2-04/)。
- **透明物体**：NTIRE 2024 透明表面挑战赛零样本 δ1 从 V1 的 0.535 提升到 0.836（Table 12，[p. 13](https://www.alphaxiv.org/pdf/2406.09414?page=13)）。
- **速度**：比基于 Stable Diffusion 的模型快 10 倍以上（摘要，[p. 1](https://www.alphaxiv.org/pdf/2406.09414?page=1)）。

> [!tip] Insight
> 作者的原话是不追求花哨的技术，而是揭示关键发现。整篇论文几乎没有新模块：DPT 解码器、DINOv2 编码器、损失函数都是现成的。真正的贡献是回答了“**数据该怎么配**”这个问题。
