---
title: "iBOT 是什么？损失、head 还是 backbone？"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv3"]
topics: ["视觉任务"]
weight: 5
tags: ["DINOv3", "自监督", "ViT"]
summary: "结论：iBOT 不是某一个模块，而是一种训练方法（自监督学习任务），出自 2021 年的论文 iBOT: Image BERT Pre-Training with Online Tokenizer（PDF 在 ../DINOv2/iBOT…"
hiddenInHomeList: true
paper:
  title: "DINOv3"
  arxiv: "2508.10104"
  code: "https://github.com/facebookresearch/dinov3"
  venue: "2025"
---

**结论：iBOT 不是某一个模块，而是一种训练方法（自监督学习任务）**，出自 2021 年的论文 [iBOT: Image BERT Pre-Training with Online Tokenizer](https://www.alphaxiv.org/abs/2111.07832)（PDF 在 `../DINOv2/iBOT_2111.07832.pdf`）。在 DINOv3 的代码里，「ibot」这个名字同时挂在**损失函数、head 和 mask 配置**上，这三样东西一起实现了这个方法。**backbone 不属于 iBOT**，它是所有损失共用的同一个 ViT。

---

## 1. 原论文怎么说

![iBOT Figure 3](figures/ibot_fig3.png)
*iBOT 框架图。两个增强视图 u、v；学生 f_s 看到部分 patch 被换成 [MASK] 的图（带斜线的格子），教师 f_t 看到完整的图。L_[CLS] 对齐两个视图的 CLS 输出，L_MIM 让学生在被遮位置预测教师在同一位置的输出。[iBOT, p. 4](https://www.alphaxiv.org/pdf/2111.07832?page=4)*

> "Specifically, we perform self-distillation on masked patch tokens and take the teacher network as the online tokenizer, along with self-distillation on the class token to acquire visual semantics." — [iBOT, p. 1](https://www.alphaxiv.org/pdf/2111.07832?page=1)

用大白话说，就是**图像版的「完形填空」**：
- 把图中一部分 patch 遮住，让学生猜被遮住的地方是什么。
- 「标准答案」不是原始像素，而是教师网络看完整张图后，在同一位置给出的输出。
- 教师是学生的 EMA，所以答案会随训练一起进步。这就是论文名里「online tokenizer」的意思。

注意：原始 iBOT 同时包含 CLS 损失和 patch 损失。到了 DINOv2/v3，CLS 那部分归入 DINO loss，**「iBOT」专门指 patch 级的完形填空损失**。

---

## 2. 在 DINOv3 代码里，iBOT 拆成了哪几块

```
 ① 数据侧：决定遮哪些 patch                     collate.py           L42-65
 ┌─────────────────────────────────────────┐
 │ 2B 张 global crop 中随机挑 50%          │
 │ 每张遮 10%~50% 的 patch（块状  mask）   │
 │ → masks [2B,256]  mask_indices_list     │
 └───────────────┬─────────────────────────┘
                 │
     ┌───────────┴──────────────────────────────┐
     ▼ 学生（带 mask）                            ▼ 教师（不带           mask，no_grad）
 ┌───────────────────────────────┐        ┌────────────────────────────────────────┐
 │ ② backbone 内的 mask_token    │        │ backbone 看完整图像                    │
 │ 被遮的 patch embedding 替换为 │        │                                        │
 │ 一个可学习向量                │        │                                        │
 │ vision_transformer.py L196    │        │                                        │
 └──────────────┬────────────────┘        └────────────────────────┬───────────────┘
                ▼ 只取被遮位置的输出                                   ▼ 只取同样位置的输出
 ┌───────────────────────────────┐        ┌────────────────────────────────────────┐
 │ ③ student.ibot_head           │        │ teacher.ibot_head           (EMA)      │
 │ MLP: 4096→8192→8192→384→96k   │        │ → Sinkhorn-Knopp           居中        │
 │ ssl_meta_arch.py L553-555     │        │ → 「答案」概率分布                     │
 └──────────────┬────────────────┘        │ ssl_meta_arch.py           L449-465    │
                │                         └────────────────────────┬───────────────┘
                └──────────────┬───────────────────────────────────┘
                               ▼
              ┌─────────────────────────────────────────────────┐
              │ ④ iBOTPatchLoss.forward_masked                  │
              │ 每个被遮位置：交叉熵(教师答案,  学生猜测)       │
              │ 每张图按 1/被遮数量  加权后求平均               │
              │ ibot_patch_loss.py  / ssl_meta_arch.py L640-649 │
              └─────────────────────────────────────────────────┘
```

| 带「ibot」名字的东西 | 它是什么 | 位置 |
|---|---|---|
| `cfg.ibot.mask_*` | **mask 策略**：遮哪些图、遮多少 | [collate.py L42-65](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/data/collate.py#L42-L65) |
| `mask_token` | backbone 里的一个可学习向量，专门给 iBOT 用（backbone 本身不叫 iBOT） | [vision_transformer.py L190-199](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/models/vision_transformer.py#L190-L199) |
| `ibot_head` | **head**：3 层 MLP，类与 DINO head 相同（`DINOHead`），参数独立 | [ssl_meta_arch.py L116-125](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L116-L125) |
| `iBOTPatchLoss` | **损失函数**：交叉熵 + 教师输出的 Sinkhorn-Knopp | [ibot_patch_loss.py](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/loss/ibot_patch_loss.py) |

损失本身，用 DINOv2 论文的原话：

> "We then apply the student iBOT head to the student mask tokens. Similarly, we apply the teacher iBOT head to the (visible) teacher patch tokens corresponding to the ones masked in the student." — [DINOv2, p. 5](https://www.alphaxiv.org/pdf/2304.07193?page=5)

公式 $\mathcal{L}_{iBOT} = -\sum_i p_{t,i}\log p_{s,i}$：
- $i$：只取被遮住的 patch 位置。
- $p_{t,i}$：教师在位置 $i$ 给出的概率分布，表示这一格属于 96k 个「原型」中的哪些。
- $p_{s,i}$：学生在同一位置的猜测分布。
- 两个分布越接近，损失越小。（交叉熵的数字例子见 [DINOv3 论文详解（按章节，面向初学者）](/posts/dinov3-06/) 第 3 节。）

---

## 3. 一个演变细节

原始 iBOT 中，CLS 和 patch **共用一个 head**：

> "We empirically find that it produces better results than using separate heads." — [iBOT, p. 4](https://www.alphaxiv.org/pdf/2111.07832?page=4)

DINOv2 放大规模后发现结论反过来，改成分开的 head（DINOv2 Table 1 最后一行）。DINOv3 代码直接写成强制要求：`assert cfg.ibot.separate_head is True`（ssl_meta_arch.py L40）。

mask 策略则从 iBOT 原论文一直沿用到现在：

> "We use random MIM, with prediction ratio r set as 0 with a probability of 0.5 and uniformly sampled from range [0.1, 0.5] with a probability of 0.5." — [iBOT, p. 4](https://www.alphaxiv.org/pdf/2111.07832?page=4)

这和 DINOv3 配置的 `mask_sample_probability: 0.5`、`mask_ratio_min_max: [0.1, 0.5]` 完全一致。

> [!tip] Insight
> - 按「**方法 = 数据处理 + 模型部件 + 损失**」理解：iBOT 是方法名，`ibot_head` 和 `iBOTPatchLoss` 是它在代码里的零件。DINO 也一样，`dino_head` + `DINOLoss` 才构成 DINO 方法。
> - iBOT 是 DINOv3 中**直接训练 dense 特征**的损失（见 [什么是 dense 特征](/posts/dinov3-04/)）。DINO 只看 CLS，没有 iBOT，patch token 就没有任何直接监督。论文 Fig 7「加 Gram 后 iBOT loss 下降更快」也说明两者都作用在 patch 上。
> - 「答案」不是像素，而是教师的语义输出。这是 iBOT 与 MAE 这类重建像素方法的根本区别，原论文称之为 semantically meaningful tokenizer。
