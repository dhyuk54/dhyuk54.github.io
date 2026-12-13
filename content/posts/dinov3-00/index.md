---
title: "DINOv3 学习笔记 · 目录"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv3"]
topics: ["视觉任务"]
weight: 0
tags: ["DINOv3", "自监督", "ViT"]
summary: "DINOv3 = 沿用 DINOv2 的自监督训练方法，把模型放大到 7B、数据放大到 17 亿张图，再用一个新损失 Gram anchoring 修复「训得越久、局部特征越差」的问题，最后蒸馏出一系列小模型。"
cover:
  image: "figures/dinov3_fig1.png"
  alt: "DINOv3"
  hiddenInSingle: true
paper:
  title: "DINOv3"
  arxiv: "2508.10104"
  code: "https://github.com/facebookresearch/dinov3"
  venue: "2025"
---

> 整理自 2026-10-25 与 Claude 的讨论。图表均从原论文 PDF 裁剪，存放在 `figures/`；DINOv3 原论文 PDF 在本目录顶层。代码链接指向官方仓库 commit `6876159`。
> 前置知识见 [DINOv2 学习笔记](/posts/dinov2-00/)。

## 笔记

| # | 文件 | 内容 |
|---|---|---|
| 1 | [DINOv3 一次训练迭代的数据流（代码解读）](/posts/dinov3-01/) | 读 `train.py` / `ssl_meta_arch.py`：多裁剪、三个网络、四个损失在哪算、teacher/student 怎么更新；pretrain 与 gram_anchor 两份配置的差异 |
| 2 | [DINOv3 论文与代码 / 配置逐项对照](/posts/dinov3-02/) | 论文 §3.2/§4/§5.1/附录 C 与代码配置逐项核对：一致项、6 处对不上或论文没写的地方 |
| 3 | [DINOv3 与 DINOv2 的区别](/posts/dinov3-03/) | 哪些是 v2 已有的、真正新增的是什么（规模/数据/常数调度/Gram）、dense 效果对比 |
| 4 | [什么是 dense 特征](/posts/dinov3-04/) | CLS 全局特征 vs patch dense 特征、怎么评估、什么算「好」、各损失管哪类特征 |
| 5 | [iBOT 是什么？损失、head 还是 backbone？](/posts/dinov3-05/) | iBOT 是方法而非模块；在代码里拆成 mask 策略、mask_token、ibot_head、iBOTPatchLoss |
| 6 | [DINOv3 论文详解（按章节，面向初学者）](/posts/dinov3-06/) | 按章节通读全文：数据、架构、损失（含数字例子）、Gram anchoring、后训练、蒸馏、dino.txt、实验、卫星、成本 |
| 7 | [KoLeo 是什么](/posts/dinov3-07/) | KoLeo 正则：出处、直觉与数字例子、公式、为什么权重只给 0.1、代码位置、与 Sinkhorn-Knopp 的区别 |

建议阅读顺序：6（全景）→ 4 → 5 → 7 → 3 → 1 → 2。

## 原论文

| 文件 | 论文 | 在线阅读 |
|---|---|---|
| `DINOv3_2508.10104.pdf` | DINOv3 (2025) | [alphaXiv](https://www.alphaxiv.org/abs/2508.10104) |
| `../DINOv2/DINOv2_2304.07193.pdf` | DINOv2: Learning Robust Visual Features without Supervision | [alphaXiv](https://www.alphaxiv.org/abs/2304.07193) |
| `../DINOv2/iBOT_2111.07832.pdf` | iBOT: Image BERT Pre-Training with Online Tokenizer | [alphaXiv](https://www.alphaxiv.org/abs/2111.07832) |
| `KoLeo_1806.03198.pdf` | Spreading vectors for similarity search（KoLeo 出处，ICLR 2019） | [alphaXiv](https://www.alphaxiv.org/abs/1806.03198) |

官方代码：<https://github.com/facebookresearch/dinov3>

## 图表索引（`figures/`）

| 文件 | 来源 | 用在 |
|---|---|---|
| `dinov3_fig1.png` | DINOv3 Figure 1（SSL 发展、dense 优势、PCA 图）| 06 |
| `dinov3_fig5.png` | DINOv3 Figure 5（CLS-patch 相似度上升、分割精度下降）| 02 |
| `dinov3_fig8.png` | DINOv3 Figure 8（加 Gram 后各 benchmark 变化）| 02 |
| `dinov3_fig9.png` | DINOv3 Figure 9（高分辨率 Gram、Gram teacher 消融）| 02 |
| `dinov3_fig12.png` | DINOv3 Figure 12（多学生并行蒸馏）| 06 |
| `dinov3_fig13.png` | DINOv3 Figure 13（各模型 dense 特征 PCA 对比）| 03 |
| `dinov3_table2.png` | DINOv3 Table 2（DINOv2 vs DINOv3 架构）| 03 |
| `dinov3_table3.png` | DINOv3 Table 3（dense 线性探测）| 03 |
| `dinov2_table1.png` | DINOv2 Table 1（iBOT → DINOv2 逐项消融）| 03 |
| `ibot_fig3.png` | iBOT Figure 3（框架图）| 05 |
| `koleo_fig2.png` | KoLeo 原论文 Figure 2（不同权重 λ 下点的分布）| 07 |
| `dinov2_table3a_koleo.png` | DINOv2 Table 3(a)（KoLeo 消融）| 07 |
