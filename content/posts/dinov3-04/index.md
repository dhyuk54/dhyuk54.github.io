---
title: "什么是 dense 特征"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv3"]
topics: ["视觉任务"]
weight: 4
tags: ["DINOv3", "自监督", "ViT"]
summary: "结论：dense 特征就是图像中每个小块（patch）各自对应的特征向量，合起来是一张「特征图」。与之相对的是全局特征：整张图只有一个向量，也就是 CLS token。"
hiddenInHomeList: true
paper:
  title: "DINOv3"
  arxiv: "2508.10104"
  code: "https://github.com/facebookresearch/dinov3"
  venue: "2025"
---

**结论：dense 特征就是图像中每个小块（patch）各自对应的特征向量，合起来是一张「特征图」**。与之相对的是**全局特征**：整张图只有一个向量，也就是 CLS token。

---

## 1. 一张图看懂

以 DINOv3 训练时 256×256 的 global crop 为例（patch 大小 16）：

```
 输入图像 256×256
 ┌────────────────┐
 │ 🐑   🐑        │      切成    16×16 = 256 个 patch
 │      草地      │  ────────────────────────────────▶  [CLS] [reg×4] [p1]  [p2] ... [p256]
 └────────────────┘                                             │
                                                                ▼
                                                     ┌──────────────────────┐
                                                     │  ViT backbone (40层) │
                                                     └──────────┬───────────┘
                         ┌──────────────────────────────────────┼───────────────────────────┐
                         ▼                                      ▼                           ▼
              x_norm_clstoken     [D]                x_storage_tokens [4, D]      x_norm_patchtokens [256, D]
              ┌─────────────────┐                    （register，丢弃不用）        ┌──┬──┬──┬──┬──┐
              │ 一个向量        │                                                  │v │v │v │..│  │ 16×16 网格
              │ 「这是羊和草地」│                                                  ├──┼──┼──┼──┼──┤ 每格一个 D 维向量
              └──────┬──────────┘                                                  │v │羊│羊│..│  │ 「这一格是什么」
                     │                                                             └──┴──┴──┴──┴──┘
                     ▼                                                                  ▼
              ══ 全局特征 ══                                                      ══ dense 特征 ══
              分类、检索                                                           分割、深度估计、
              （整张图是什么）                                                      对应点匹配、跟踪
                                                                                  （每个位置是什么）
```

两个输出在代码里是分开的（[ssl_meta_arch.py L444-447](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L444-L447)）：`x_norm_clstoken` 的形状是 `[n_crops·B, D]`，`x_norm_patchtokens` 的形状是 `[n_crops·B, P, D]`。

---

## 2. 论文里怎么定义、怎么评估

DINOv3 衡量 dense 特征的方法是冻结 backbone，只在 **patch 输出**上训练一个线性层：

> "In both cases, we train a linear transform on top of the frozen patch outputs of DINOv3." — [p. 18](https://www.alphaxiv.org/pdf/2508.10104?page=18)

这就是 [DINOv3 与 DINOv2 的区别](/posts/dinov3-03/) 里 Table 3 的分割（mIoU）和深度（RMSE）指标。Figure 13 的做法是把每个 patch 的 D 维向量用 PCA 降到 3 维，再映射成 RGB。所以图里每个色块就是一个 patch 的 dense 特征，颜色相近表示特征相近。

---

## 3. 什么样的 dense 特征算「好」

好的 dense 特征应该**具有局部性**：同一物体上的 patch 彼此相似，不同物体上的 patch 不相似。论文就是用这个标准判断 dense 特征是否退化：取一个 patch，计算它和所有其他 patch 的余弦相似度。好的结果只亮出同一个物体；训练太久后，很多无关位置也会亮起来（见 [DINOv3 论文与代码 / 配置逐项对照](/posts/dinov3-02/) 的 Figure 5、Figure 9）。

> "At 200k iterations, the similarity maps are smooth and well-localized, indicating consistent patch-level representations. However, by 600k iterations and beyond, the maps degrade substantially, with an increasing number of irrelevant patches with high similarity to the reference patch." — [p. 11](https://www.alphaxiv.org/pdf/2508.10104?page=11)

---

## 4. 和训练代码的对应

| 损失 | 作用对象 | 管哪类特征 |
|---|---|---|
| DINO | CLS token（经过 head） | 全局 |
| KoLeo | CLS token（经过 head 之前） | 全局 |
| iBOT | 被 mask 的 patch token | **dense** |
| Gram | 全部 patch token 两两之间的相似度矩阵 | **dense** |

> [!tip] Insight
> - 「dense」的意思是**空间上密集**：每个位置都有一个向量，而不是整张图一个。所以它天然适合「逐像素」类任务，如分割、深度估计。
> - DINOv3 中 dense 特征退化的表现是：patch 特征越来越像 CLS，每个格子都在描述「整张图」，不再描述「这一格」。Gram loss 约束 patch 之间的相似度结构，相当于直接守住「局部性」。
> - 这也解释了为什么分类精度一直上升，分割精度却在下降：前者只依赖 CLS，后者依赖 patch 网格，两者可以朝相反方向变化。
