---
title: "Depth Anything V2 学习笔记 · 目录"
date: 2026-12-13T12:45:37+09:00
draft: false
categories: [论文笔记]
series: ["DepthAnythingV2"]
weight: 0
topics: ["视觉任务"]
tags: ["DepthAnythingV2", "深度估计", "自监督"]
summary: "一句话概括：Depth Anything V2 是 HKU 和 TikTok 在 2024 年发布的单目深度估计模型（Depth Anything V2，NeurIPS 2024）。它没有提出新结构，只改了数据配方：用合成图训练一个最大的…"
cover:
  image: "figures/dav2_figure2.png"
  alt: "DepthAnythingV2"
  hiddenInSingle: true
paper:
  title: "Depth Anything V2"
  arxiv: "2406.09414"
  code: "https://github.com/DepthAnything/Depth-Anything-V2"
  venue: "NeurIPS 2024"
---

> 整理自 2026-12-13 与 Claude 的讨论。图表从原论文 PDF 裁剪，存放在 `figures/`；原论文 PDF 在本目录顶层。代码链接指向官方仓库 commit `a561b84`。
> 前置知识：[DINOv2 学习笔记](/posts/dinov2-00/)（V2 的编码器就是 DINOv2）。

## TL;DR

- **问题**：单目深度估计里，判别式模型（Depth Anything V1）鲁棒但细节粗；扩散模型（Marigold）细节好但慢、复杂场景易错。
- **方法**：把所有真实标注图换成**合成图**训练一个最大的教师模型（DINOv2-G），再用它给 **6200 万张无标注真实图**打伪标签，学生模型只在这些伪标签图上训练。
- **效果**：细节和透明/反光物体明显好于 V1；比 Marigold 快 10 倍以上；在自建基准 DA-2K 上最小模型也超过所有对比模型。传统基准上的分数只和 V1 持平。

## 笔记

| # | 文件 | 内容 |
|---|---|---|
| 1 | [Depth Anything V2 概览：用合成数据换掉真实标注](/posts/depth-anything-v2-01/) | V1→V2 改了什么、论文的三问三答、一张图看懂整体流程 |
| 2 | [真实标注的问题与合成数据](/posts/depth-anything-v2-02/) | 真实标注的噪声与细节缺失、合成数据的优点和两个局限、编码器预实验 |
| 3 | [三步训练流程与损失函数](/posts/depth-anything-v2-03/) | 教师→伪标签→学生、仿射不变损失/梯度匹配损失（含数字例子）、消融 |
| 4 | [DA-2K 评测基准与实验](/posts/depth-anything-v2-04/) | 为什么旧基准不可信、DA-2K 怎么建、零样本与度量深度结果 |
| 5 | [模型结构与代码对照](/posts/depth-anything-v2-05/) | DPT 头接 DINOv2 中间层、相对/度量两种输出头、论文与代码对不上的地方 |

建议阅读顺序：1 → 2 → 3 → 4 → 5（5 偏工程，只想了解思路可以跳过）。

## 原论文

| 文件 | 论文 | 在线阅读 |
|---|---|---|
| `2406.09414_DepthAnythingV2.pdf` | Depth Anything V2（NeurIPS 2024） | [alphaXiv](https://www.alphaxiv.org/abs/2406.09414) |
| — | Depth Anything V1（CVPR 2024）：伪标签与特征对齐损失的出处 | [alphaXiv](https://www.alphaxiv.org/abs/2401.10891) |
| — | MiDaS（TPAMI 2020）：$\mathcal{L}_{ssi}$ 与 $\mathcal{L}_{gm}$ 的出处 | [alphaXiv](https://www.alphaxiv.org/abs/1907.01341) |

官方代码：<https://github.com/DepthAnything/Depth-Anything-V2>

## 图表索引

| 图 | 内容 | 所在笔记 |
|---|---|---|
| `dav2_figure2.png` | Figure 2：V1 被条纹房间误导 / Marigold 篮网细节 | [Depth Anything V2 概览：用合成数据换掉真实标注](/posts/depth-anything-v2-01/) |
| `dav2_table1.png` | Table 1：理想深度模型的六个属性 | [Depth Anything V2 概览：用合成数据换掉真实标注](/posts/depth-anything-v2-01/) |
| `dav2_figure4.png` | Figure 4：真实标注 vs 合成标注，以及各自训出的模型 | [真实标注的问题与合成数据](/posts/depth-anything-v2-02/) |
| `dav2_figure7.png` | Figure 7：教师 → 伪标签 → 学生 三步流程 | [三步训练流程与损失函数](/posts/depth-anything-v2-03/) |

## 我的看法

> [!question] 待补充（下面是 Claude 列的讨论点，请改写成你自己的判断，不需要的删掉）
> - 论文“真实标注有害”的证据大多是定性图（Figure 4、Figure 12），定量只有 Table 6 一组（DIML 上伪标签 vs 人工标签）。够不够支撑“把真实标注全部换掉”？
> - 传统基准上 V2 只和 V1 持平（Table 2），作者归因于基准噪声，转而用自建的 DA-2K 证明优势。DA-2K 的点对是由包括 V2 在内的 4 个模型投票、**挑出模型意见不一致的点对**再人工标注的，这种选样方式会不会偏向某些模型？
> - 相对深度的训练代码没有公开，$\mathcal{L}_{gm}$ 权重 2.0、忽略 top-10% 损失等配方无法从代码核对（见 [模型结构与代码对照](/posts/depth-anything-v2-05/)）。

> [!warning] 局限
> - 论文自己承认：6200 万张无标注图的计算代价很高；合成数据的场景仍不够多样（附录 D，[p. 17](https://www.alphaxiv.org/pdf/2406.09414?page=17)）。

> [!tip] 洞见
> - V2 的核心不是新结构，而是**数据配方**：精确但窄的合成数据负责“准”，大规模真实图负责“广”，两者用伪标签接起来。这和 DINOv2 “靠数据而不是算法”的思路一脉相承。

## 回顾与延伸

- 一句话回顾：**合成数据给精度，伪标签真实图给泛化，大教师给小学生传知识。**
- 延伸阅读：Depth Anything V1（伪标签 + 特征对齐的出处）；Marigold（扩散模型路线的代表）；Depth Anything 3（同团队后续工作，见本库 `3D/` 目录下的笔记）。

## 更新记录

- 2026-12-13：初版
