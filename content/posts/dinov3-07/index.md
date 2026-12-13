---
title: "KoLeo 是什么"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv3"]
topics: ["视觉任务"]
weight: 7
tags: ["DINOv3", "自监督", "ViT"]
summary: "结论：KoLeo 是一个「正则项」（辅助损失），作用是让一个 batch 里各张图的特征向量在空间中尽量均匀地散开，不要挤成一团。 名字取自 Kozachenko–Leonenko 这两位数学家提出的熵估计方法。它最早出现在 2018 年…"
hiddenInHomeList: true
paper:
  title: "DINOv3"
  arxiv: "2508.10104"
  code: "https://github.com/facebookresearch/dinov3"
  venue: "2025"
---

**结论：KoLeo 是一个「正则项」（辅助损失），作用是让一个 batch 里各张图的特征向量在空间中尽量均匀地散开，不要挤成一团。** 名字取自 **Ko**zachenko–**Leo**nenko 这两位数学家提出的熵估计方法。它最早出现在 2018 年 Meta 的论文 [Spreading vectors for similarity search](https://www.alphaxiv.org/abs/1806.03198)（ICLR 2019，PDF：`KoLeo_1806.03198.pdf`），后来被 DINOv2 和 DINOv3 沿用。

---

## 1. 先看图

![KoLeo Figure 2](figures/koleo_fig2.png)
*KoLeo 原论文 Figure 2：λ 是 KoLeo 的权重。λ=0 时点仍挤在原来的弯曲带上，大片空间空着；λ 越大，点越均匀地铺满整个圆；λ→∞ 时完全均匀，但同色的邻居关系也被打乱了。[p. 2](https://www.alphaxiv.org/pdf/1806.03198?page=2)*

![DINOv2 Table 3a](figures/dinov2_table3a_koleo.png)
*DINOv2 Table 3(a)：加上 KoLeo 后，图像检索 Oxford-M 从 55.6 升到 63.9，分类基本持平，分割 ADE-20k 几乎不变。[DINOv2, p. 9](https://www.alphaxiv.org/pdf/2304.07193?page=9)*

第一张图展示了 KoLeo 的作用，也说明了为什么只能**少量加**：

- 不加（λ=0）时，点挤在一起，空间利用率很低：

  > "Without the KoLeo regularization term, neighboring points tend to collapse and most of the output space is not exploited." — [KoLeo, p. 4](https://www.alphaxiv.org/pdf/1806.03198?page=4)

- 加得太多（λ→∞）时，点虽然铺得很均匀，但原本的邻居关系被打乱了（颜色混在一起）。

第二张图是 DINOv2 的消融实验，效果主要体现在检索任务上：

> "We see that the instance retrieval performance improves by more than 8%, confirming that this term helps spread features in the output space. At the same time, the other metrics do not suffer from this regularization." — [DINOv2, p. 9](https://www.alphaxiv.org/pdf/2304.07193?page=9)

---

## 2. 按 5 步拆开讲

### ① 一句话直觉
对 batch 里的每张图，找到离它最近的另一张图。两者挨得越近，惩罚越大。这样所有图就会被推开。

### ② 类比
公交车上的乘客。每个人只关心离自己最近的那个人，谁挨得太近就往旁边挪一挪。最后大家会均匀地分散在整节车厢里。

### ③ 小数字例子
为了好懂，假设只有 4 张图，特征只有 2 维，并且都放在单位圆上（DINOv3 中特征是 4096 维，同样会先归一化到长度 1）。每张图的惩罚是 −log(到最近邻的距离)，总损失取平均。数字已用 python 验算。

```
 情况 A：两两扎堆              情况 C：只有一对挨着           情况 B：均匀分布
 角度 0°,10°,180°,190°         角度 0°,10°,120°,240°          角度 0°,90°,180°,270°
      ●●                             ●●                             ●
                                 ●                              ●       ●
      ●●                                  ●                         ●
 最近邻距离 都是 0.174          0.174, 0.174, 1.638, 1.732      都是 1.414
 −log 后   都是 1.75            1.75, 1.75, −0.49, −0.55        都是 −0.35
 损失 ≈ 1.75（最大）            损失 ≈ 0.61                    损失 ≈ −0.35（最小）
```

损失从 A 到 B 逐渐变小，所以训练时梯度会把挨得近的点往外推，让分布趋向 B。补充一个直觉：−log 0.174 ≈ 1.75，而 −log 1.414 ≈ −0.35；距离越小，惩罚增长得越快，所以模型会优先推开最挤的那几对。

### ④ 公式（可跳过）

$$
\mathcal{L}_{\text{KoLeo}} = -\frac{1}{n}\sum_{i=1}^{n} \log\left(d_{n,i}\right), \qquad d_{n,i} = \min_{j\neq i}\|x_i - x_j\|
$$

| 符号 | 读法 | 含义 |
|---|---|---|
| $n$ | n | 这一组里的图片数量（DINOv3 中是 16） |
| $x_i$ | x 下标 i | 第 i 张图的特征向量，已归一化为长度 1 |
| $\min_{j\neq i}\|x_i - x_j\|$ | 除自己以外的最小距离 | 第 i 张图到它最近邻居的距离 $d_{n,i}$ |
| $-\log$ | 负对数 | 距离越小，值越大，惩罚越重 |
| $\frac{1}{n}\sum$ | 求平均 | 所有图的惩罚取平均 |

DINOv2 原文的定义与此一致，并补充了「We also ℓ2-normalize the features before computing this regularizer.」（[DINOv2, p. 6](https://www.alphaxiv.org/pdf/2304.07193?page=6)）

### ⑤ 为什么需要它
- 在原论文中，它的作用是**让向量均匀分布**，从而更方便做量化和最近邻搜索。
- 在 DINO 系列中，它让不同图片的 CLS 特征不会挤在同一小块区域里。特征区分度更高，检索时「最近的邻居」才真正有意义，这就是 Oxford-M 提升 8 分以上的原因。
- 权重只给 0.1，正是第一张图里的那个权衡：要散开，但不能把相似图片之间的邻居关系也打乱。

---

## 3. 在 DINOv3 代码中的位置

```
 student 的 global CLS 特征（过 head 之前）  [16, 4096]   ← 每个 GPU 上 16 张图，两个 global crop 各算一次
                 │
                 ▼  F.normalize               koleo_loss.py L39：每个向量长度变为 1
 ┌──────────────────────────────┐
 │ dots = x · xᵀ   [16, 16]      │           L21-31：两两点积（点积越大，距离越小）
 │ 对角线填 −1（排除自己）          │           L29
 │ argmax → 每张图的最近邻居       │
 └──────────────┬───────────────┘
                ▼
 ┌──────────────────────────────┐
 │ d = ‖x − x_最近邻‖             │
 │ loss = −log(d + 1e-8) 的平均   │           L42
 └──────────────┬───────────────┘
                ▼
 两个 global crop 取平均 × 0.1 × 2 → 加进总损失   ssl_meta_arch.py L635-638
```

- 损失实现：[koleo_loss.py L33-44](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/loss/koleo_loss.py#L33-L44)
- 加进总损失：[ssl_meta_arch.py L635-638](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L635-L638)
- 「两个 global crop 都算」与论文附录「只用第一个 global crop」不一致，详见 [DINOv3 论文与代码 / 配置逐项对照](/posts/dinov3-02/)。

---

> [!tip] Insight
> - **KoLeo 和 Sinkhorn-Knopp 都是「防挤」，但作用位置不同**（个人理解）：Sinkhorn-Knopp 作用在**教师 head 之后的原型上**，防止所有图被分到同一个原型；KoLeo 作用在**学生 backbone 输出的 CLS 特征上**，直接把特征向量本身推开。前者防止「答案坍塌」，后者提升「特征的区分度」。Sinkhorn-Knopp 的数字例子见 [DINOv3 论文详解（按章节，面向初学者）](/posts/dinov3-06/#3-模型与预训练32)。
> - KoLeo 只管 CLS 这个**全局**特征，不管 patch，所以它对检索帮助大，对分割几乎没影响（Table 3a 中 ADE-20k 47.2 → 47.1）。dense 特征由 iBOT 和 Gram 负责，见 [什么是 dense 特征](/posts/dinov3-04/)、[iBOT 是什么？损失、head 还是 backbone？](/posts/dinov3-05/)。
> - 它只看「最近的一个邻居」，计算量很小：16 张图只需一个 16×16 的点积矩阵。DINOv3 每 16 张一组计算，既控制了开销，也让「推开」只发生在小范围内。
