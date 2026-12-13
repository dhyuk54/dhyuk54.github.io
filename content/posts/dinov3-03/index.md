---
title: "DINOv3 与 DINOv2 的区别"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv3"]
topics: ["视觉任务"]
weight: 3
tags: ["DINOv3", "自监督", "ViT"]
summary: "结论：训练目标基本沿用 v2，真正的变化在规模、数据、训练调度，以及专门修复 dense 特征的 Gram anchoring。"
hiddenInHomeList: true
paper:
  title: "DINOv3"
  arxiv: "2508.10104"
  code: "https://github.com/facebookresearch/dinov3"
  venue: "2025"
---

> 对照了两篇原论文：DINOv2（[arXiv 2304.07193](https://www.alphaxiv.org/abs/2304.07193)，PDF 在 `../DINOv2/`）和 DINOv3（[arXiv 2508.10104](https://www.alphaxiv.org/abs/2508.10104)）。DINOv2 的系列笔记见 [DINOv2 目录](/posts/dinov2-00/)。

**结论：训练目标基本沿用 v2，真正的变化在规模、数据、训练调度，以及专门修复 dense 特征的 Gram anchoring。**

---

## 1. 常见误解：很多「v3 特性」其实 v2 已经有了

![DINOv3 Table 2](figures/dinov3_table2.png)
*DINOv3 Table 2：两代 teacher 架构对比。深度仍是 40 层，宽度 1536 → 4096，patch 14 → 16，位置编码可学习 → RoPE，DINO/iBOT head 也都加宽。[p. 9](https://www.alphaxiv.org/pdf/2508.10104?page=9)*

![DINOv2 Table 1](figures/dinov2_table1.png)
*DINOv2 Table 1：从 iBOT 逐步加组件得到 DINOv2。KoLeo、Sinkhorn-Knopp、拆分 head、teacher momentum 0.994 都已在这张表里。[DINOv2, p. 8](https://www.alphaxiv.org/pdf/2304.07193?page=8)*

KoLeo、Sinkhorn-Knopp 居中、DINO/iBOT 分开的 head 都是 **v2 已有的组件**。DINOv3 自己也写明是沿用：

> "Following DINOv2 (Oquab et al., 2024), we use an image-level objective (Caron et al., 2021) L_DINO, and balance it with a patch-level latent reconstruction objective (Zhou et al., 2021) L_iBOT." — [DINOv3, p. 9](https://www.alphaxiv.org/pdf/2508.10104?page=9)

DINOv3 引言给出了 v2 继续放大时遇到的三个问题，后面几乎所有改动都针对这三点：

> "First, it is unclear how to collect useful data from unlabeled collections. Second, in usual training practice, employing cosine schedules implies knowing the optimization horizon a priori, which is difficult when training on large image corpora. Third, the performance of the features gradually decreases after early training, confirmed by visual inspection of the patch similarity maps." — [DINOv3, p. 2](https://www.alphaxiv.org/pdf/2508.10104?page=2)

---

## 2. 两代训练流程对比

```
 DINOv2                                         DINOv3
┌────────────────────────────┐                ┌──────────────────────────────────────┐
│ 数据: LVD-142M              │                │ 数据: LVD-1689M (层次 k-means 聚类)    │
│ (检索式筛选)                 │     ──▶        │ + 检索式筛选 + 公开数据集              │
│                            │                │ 10% 的 batch 只含 ImageNet1k          │
└─────────────┬──────────────┘                └──────────────────┬───────────────────┘
              ▼                                                  ▼
┌────────────────────────────┐                ┌──────────────────────────────────────┐
│ ViT-g/14, 1.1B              │                │ ViT-7B/16, 6.7B                       │
│ 可学习位置编码               │     ──▶        │ RoPE + box jittering                  │
│ 输入 224                    │                │ 输入 256 (序列长度与 v2 相同)          │
│                            │                │ local/global 分别使用独立的 LayerNorm  │
└─────────────┬──────────────┘                └──────────────────┬───────────────────┘
              ▼                                                  ▼
┌────────────────────────────┐                ┌──────────────────────────────────────┐
│ DINO + iBOT + KoLeo         │                │ DINO + iBOT + 0.1·KoLeo (分组 16 个)  │
│ 625k 步, cosine 调度        │     ──▶        │ 1M 步, warmup 后超参全部为常数         │
│ wd 0.04→0.2, mom 0.994→1    │                │ lr 4e-4, wd 0.04, mom 0.999          │
│ fp16                        │                │ bf16 + fp8 矩阵乘                     │
└─────────────┬──────────────┘                └──────────────────┬───────────────────┘
              │                                                  ▼
              │                                ┌──────────────────────────────────────┐
              │            （v2 没有这一阶段）   │ ★ Gram anchoring refinement           │
              │                                │   早期 teacher 作为锚，2× 分辨率        │
              │                                └──────────────────┬───────────────────┘
              ▼                                                  ▼
┌────────────────────────────┐                ┌──────────────────────────────────────┐
│ 高分辨率: 518, 训练 10k 步    │     ──▶        │ 高分辨率: 混合 {512,768}，10k 步        │
│                            │                │ + Gram anchoring（论文称其必不可少）    │
└─────────────┬──────────────┘                └──────────────────┬───────────────────┘
              ▼                                                  ▼
       蒸馏为 ViT-S/B/L                            蒸馏为 ViT-S/S+/B/L/H+ 和 ConvNeXt
                                                  （teacher 固定，不用 Gram）
```

出处：v2 超参 [DINOv2, p. 31](https://www.alphaxiv.org/pdf/2304.07193?page=31)，v2 的 518 高分辨率阶段 [DINOv2, p. 6](https://www.alphaxiv.org/pdf/2304.07193?page=6)；v3 数据 [p. 8–9](https://www.alphaxiv.org/pdf/2508.10104?page=8)，v3 超参与精度 [p. 58](https://www.alphaxiv.org/pdf/2508.10104?page=58)，v3 高分辨率 [p. 15](https://www.alphaxiv.org/pdf/2508.10104?page=15)。

| 维度 | DINOv2 | DINOv3 | DINOv3 代码中的位置 |
|---|---|---|---|
| **Gram anchoring** | 无 | 新增，v3 最核心的方法贡献 | `dinov3/loss/gram_loss.py` |
| 训练调度 | cosine，需事先定好总步数 | warmup 后全部为常数，可以一直训下去 | `schedules` 里 peak = end（`train.py` L155-224） |
| 位置编码 | 可学习 | RoPE，坐标框随机缩放到 $[-s,s]$，$s\in[0.5,2]$ | `pos_embed_type: rope`；`pos_embed_rope_rescale_coords: 2` 应该就是这个 jitter（推断） |
| local/global crop 的 norm | 共用 | 分开，论文报告 ADE20k +1 mIoU | `untie_global_and_local_cls_norm` |
| Registers | 原论文没有（后续工作 Darcet et al. 2024 才加入） | 4 个 | `n_storage_tokens: 4` |
| 精度 | fp16 | bf16 + fp8 | `fp8_enabled: true` |

---

## 3. 效果差在哪里：主要在 dense 特征

![DINOv3 Figure 13](figures/dinov3_fig13.png)
*Figure 13：dense 特征 PCA 后映射到 RGB。第 4 列 DINOv2 ViT-g（带 registers），第 5 列 DINOv3 7B。v3 的物体边界更干净，背景噪点明显更少。[p. 18](https://www.alphaxiv.org/pdf/2508.10104?page=18)*

![DINOv3 Table 3](figures/dinov3_table3.png)
*Table 3：冻结 backbone 做线性探测。比较 DINOv2 g/14 和 DINOv3 7B/16 两行，分割与深度五项 v3 全部更好，ADE20k 差距最大。7B/14 的 Web-DINO 明显不如 DINOv2，说明单纯放大模型不够。[p. 19](https://www.alphaxiv.org/pdf/2508.10104?page=19)*

最值得看的是 **Web-DINO 7B/14 那一行**：它也是把 DINOv2 放大到 7B，dense 指标却全部低于 1.1B 的 DINOv2。这正是引言的第三个问题——模型变大、训练变长后 dense 特征变差。v3 的 Gram anchoring 就是为解决它而加的。退化过程见 [DINOv3 论文与代码 / 配置逐项对照](/posts/dinov3-02/) 中的 Figure 5。

> [!tip] Insight
> - 一句话：**v2 解决「SSL 能不能训到 1B 规模」，v3 解决「训到 7B、1M 步之后 dense 特征为什么变差，怎么修」**。损失函数几乎没变，变的是规模、数据，以及能否长期训练。
> - 「常数超参」和「Gram anchoring」互相配合：常数调度让训练可以无限延长；训得越久 dense 越差，所以需要 Gram 在后期修回来。少了任何一个，另一个的价值都打折扣。（个人解读。）
> - `pretrain.yaml` 里的 teacher momentum 0.994 正是 DINOv2 的取值（v2 Table 1 / [p. 31](https://www.alphaxiv.org/pdf/2304.07193?page=31)），而 DINOv3 附录写的是 0.999。可能是预训练配置沿用了 v2，但论文和代码都没有说明。

**说明**：两篇论文的训练方法、超参、高分辨率阶段，以及 v3 的 dense 评测都读了原文；v3 的多学生蒸馏、dino.txt、卫星模型在 [DINOv3 论文详解（按章节，面向初学者）](/posts/dinov3-06/) 中补充。
