---
title: "DINOv2 学习笔记 · 目录"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv2"]
topics: ["视觉任务"]
weight: 0
tags: ["DINOv2", "自监督", "ViT"]
summary: "一句话概括：DINOv2 是 Meta 在 2023 年发布的一组 ViT 模型（DINOv2: Learning Robust Visual Features without Supervision，TMLR 2024）。它只用图像做自…"
cover:
  image: "figures/dinov2_fig1_pca.png"
  alt: "DINOv2"
  hiddenInSingle: true
paper:
  title: "DINOv2: Learning Robust Visual Features without Supervision"
  arxiv: "2304.07193"
  code: "https://github.com/facebookresearch/dinov2"
  venue: "TMLR 2024"
---

> 整理自 2026-10-23 与 Claude 的讨论。图表均从原论文 PDF 裁剪，存放在 `figures/`；原论文 PDF 在本目录顶层。

## 笔记

| # | 文件 | 内容 |
|---|---|---|
| 1 | [DINOv2 概览：不靠任何标注训练出来的通用视觉特征](/posts/dinov2-01/) | DINOv2 是什么、效果、数据、训练目标、蒸馏、已知缺陷（registers） |
| 2 | [Figure 1 详解：PCA 彩色图是怎么画出来的、该怎么读](/posts/dinov2-02/) | Figure 1 彩色图是怎么画出来的、该怎么读、为什么对下游有用 |
| 3 | [DINOv2 训练过程详解（面向初学者）](/posts/dinov2-03/) | multi-crop、师生自蒸馏、EMA、softmax/温度、交叉熵、坍塌、Sinkhorn-Knopp、iBOT、KoLeo、训练配方 |
| 4 | [什么是"伪类别"（原型 prototype）？为什么是 13 万个？](/posts/dinov2-04/) | "伪类别 / 原型"是什么、为什么是 13 万个、训练完为何被扔掉 |
| 5 | [基础概念：backbone、分类头、抽取特征](/posts/dinov2-05/) | 基础概念：backbone、特征、抽取特征、分类头；冻结 vs 微调 |
| 6 | [DINOv2 做下游任务有几个头？](/posts/dinov2-06/) | 下游任务有几个头：免头任务、官方现成的头（分类/分割/深度/dino.txt）、自己训练的头 |
| 7 | [DINOv2 是如何做深度估计的？](/posts/dinov2-07/) | 深度估计：线性头（256 区间加权平均）、DPT 解码器、RMSE、效果、用法、与 Depth Anything 3 的关系 |
| 8 | [DINOv2 的损失函数](/posts/dinov2-08/) | 损失函数：交叉熵、L_DINO（18 对平均 + SK）、L_iBOT（每图平均）、L_KoLeo、总损失怎么加 |


建议阅读顺序：5（基础概念，初学者先读）→ 1 → 2 → 3 → 8 → 4 → 6 → 7。

## 原论文

| 文件 | 论文 | 在线阅读 |
|---|---|---|
| `DINOv2_2304.07193.pdf` | DINOv2: Learning Robust Visual Features without Supervision (TMLR 2024) | [alphaXiv](https://www.alphaxiv.org/abs/2304.07193) |
| `DINO_2104.14294.pdf` | Emerging Properties in Self-Supervised Vision Transformers (DINO v1, ICCV 2021) | [alphaXiv](https://www.alphaxiv.org/abs/2104.14294) |
| `iBOT_2111.07832.pdf` | iBOT: Image BERT Pre-Training with Online Tokenizer (ICLR 2022) | [alphaXiv](https://www.alphaxiv.org/abs/2111.07832) |
| `Registers_2309.16588.pdf` | Vision Transformers Need Registers (ICLR 2024) | [alphaXiv](https://www.alphaxiv.org/abs/2309.16588) |

官方代码：<https://github.com/facebookresearch/dinov2>

## 图表索引（`figures/`）

| 文件 | 来源 |
|---|---|
| `dinov2_fig1_pca.png` | DINOv2 Figure 1（patch 特征 PCA 可视化）|
| `dinov2_fig1_col_a.png` | DINOv2 Figure 1 第 (a) 列放大 |
| `dinov2_fig2_scaling.png` | DINOv2 Figure 2（规模扩展曲线）|
| `dinov2_fig3_data.png` | DINOv2 Figure 3（LVD-142M 数据流程）|
| `dinov2_table1_ablation.png` | DINOv2 Table 1（iBOT → DINOv2 逐项消融）|
| `dinov2_table2_data.png` | DINOv2 Table 2（预训练数据来源消融）|
| `dino_fig2_selfdistill.png` | DINO Figure 2（自蒸馏结构）|
| `dino_alg1.png` | DINO Algorithm 1（PyTorch 伪代码）|
| `dino_fig7_collapse.png` | DINO Figure 7（坍塌实验）|
| `ibot_fig3.png` | iBOT Figure 3（掩码图像建模框架）|
| `registers_fig1.png` | Registers Figure 1（有/无 register 的注意力图）|
| `dinov2_table11_depth.png` | DINOv2 Table 11（深度估计 RMSE）|
| `dinov2_fig7_depth.png` | DINOv2 Figure 7 深度部分（OpenCLIP vs DINOv2 线性头）|
| `dinov2_fig8_ood.png` | DINOv2 Figure 8（分布外样本上的深度与分割）|
