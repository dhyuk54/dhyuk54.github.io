---
title: "DINOv2 做下游任务有几个头？"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv2"]
topics: ["视觉任务"]
weight: 6
tags: ["DINOv2", "自监督", "ViT"]
summary: "头是按任务配的，不属于 DINOv2 本身。backbone 只有一个，需要做几种任务，就接几个头。下游用的头可以分成三类："
hiddenInHomeList: true
paper:
  title: "DINOv2: Learning Robust Visual Features without Supervision"
  arxiv: "2304.07193"
  code: "https://github.com/facebookresearch/dinov2"
  venue: "TMLR 2024"
---

## 先回答：没有固定数量

头是**按任务配的**，不属于 DINOv2 本身。backbone 只有一个，需要做几种任务，就接几个头。下游用的头可以分成三类：

```
                        ┌─────────────────────────┐
                        │ DINOv2   backbone (冻结)│
                        └──┬────────────┬─────────┘
                    CLS 特征│            │patch   特征
        ┌──────────────────┤            ├────────────────────────────────┐
        ▼                  ▼            ▼                                ▼
 ┌────────────┐   ┌────────────────┐ ┌───────────────────────┐ ┌────────────────────┐
 │ ① 不需要头 │   │ ② 官方训好的头 │ │ ② 官方训好的头        │ │ ③ 你自己训练的头   │
 │ k-NN 分类  │   │ 图像分类       │ │ 语义分割   / 深度估计 │ │ 你的类别、你的任务 │
 │ 以图搜图   │   │ (ImageNet)     │ │ (ADE20K/NYU/...)      │ │                    │
 └────────────┘   └────────────────┘ └───────────────────────┘ └────────────────────┘
```

---

## ① 不需要头的任务：直接比较特征

| 任务 | 做法 | 出处 |
|---|---|---|
| **k-NN 分类** | 新图的特征和带标签图片的特征逐一比较，取最像的 k 张投票 | Table 4 的 kNN 列 |
| **实例检索（以图搜图）** | 按余弦相似度给图库排序 | [p. 14](https://www.alphaxiv.org/pdf/2304.07193?page=14) |

> "In this experiment, we probe our model on the task of instance-level recognition using a non-parametric approach. Images from a database are ranked according to their cosine similarity with a query image." — [p. 14](https://www.alphaxiv.org/pdf/2304.07193?page=14)

"non-parametric" 就是"没有要训练的参数"，也就是不需要头。

---

## ② 官方训练好、可以直接下载的头

以下内容核对自官方 [README](https://github.com/facebookresearch/dinov2) 的 "Pretrained heads" 部分：

| 任务 | 头的种类 | 训练所用的数据集 | 加载方式 |
|---|---|---|---|
| **图像分类** | 线性头（只用最后 1 层 / 用最后 4 层） | ImageNet-1k（1000 类） | `torch.hub` 的 `dinov2_vit*14_lc` |
| **深度估计** | 线性头（1 层 / 4 层）、DPT 解码器 | NYU（室内）、KITTI（驾驶） | `dinov2_vit*14_ld`（线性）、`_dd`（DPT） |
| **语义分割** | 线性头、multi-scale 头；ViT-g 另有 Mask2Former | ADE20K（150 类）、VOC2012 | 从 README 下载权重 |
| **零样本分类（dino.txt）** | vision head + 文本编码器 | — | 仅 ViT-L/14（带 register） |

所以，**官方提供了 4 类任务的头**。每类又有简单和复杂的版本，并且按数据集分别训练。

### 每种头长什么样

**分类线性头**：
```
CLS 特征 (+ 平均后的 patch 特征) ──▶ 一个 Linear ──▶ 1000 个类别分数
"4 层"版本：把最后 4 层的输出拼在一起再送进 Linear
```

**分割线性头**：
```
每个 patch 特征 ──▶ 同一个 Linear ──▶ 这个 patch 属于哪一类
                                    │
                    低分辨率类别图 (输入边长 / 14) ──▶ 上采样到原图大小
```
multi-scale 版本：拼接最后 4 层的 patch 特征、用更大的输入分辨率（640）、测试时做多尺度增强（[p. 15](https://www.alphaxiv.org/pdf/2304.07193?page=15)）。

**深度线性头**：它把深度估计**当成了分类问题**，这个设计很有意思：

> "lin. 1: we extract the last layer of the frozen transformer and concatenate the [CLS] token to each patch token. Then we bi-linearly upsample the tokens by a factor of 4 to increase the resolution. Finally we train a simple linear layer using a classification loss by dividing the depth prediction range in 256 uniformly distributed bins..." — [p. 15–16](https://www.alphaxiv.org/pdf/2304.07193?page=15)

```
每个 patch 特征 ⊕ CLS 特征 ──▶ 上采样 4 倍 ──▶ Linear ──▶ 256 个"深度区间"的权重
                                                          ──▶ 按权重对区间中心取加权平均 = 深度
```

（更正：最终深度不是"选分数最高的那一格"，而是所有区间的**加权平均**，详见 [07](/posts/dinov2-07/)。）

**DPT 解码器**：比线性头复杂得多的卷积解码器，会融合 backbone 多层的特征，逐级上采样，输出更精细的深度图。

### 简单头和复杂头差多少（深度，RMSE，越低越好）

DINOv2 ViT-g/14 在 NYUd 上的结果（[Table 11, p. 16](https://www.alphaxiv.org/pdf/2304.07193?page=16)）：

| 头 | lin. 1 | lin. 4 | DPT |
|---|---|---|---|
| RMSE | 0.344 | 0.298 | 0.279 |

头越复杂越好，但从 1 层线性头换到 DPT 只改善了约 19%。这说明**大部分深度信息已经在特征里了**。

---

## ③ 你自己训练的头

官方头**和训练数据集的类别绑定在一起**：

- ADE20K 分割头只认识那 150 个类别，你的"钢管""模板"它不认识。
- ImageNet 分类头只会输出那 1000 个类别。
- 深度头分别在室内（NYU）或驾驶场景（KITTI）上训练，换到其他场景，效果需要自己验证。

所以实际项目里通常是：**backbone 用官方的，头自己训练**，并且可以选用官方的结构（线性 / multi-scale / DPT），只换成你自己的数据。

论文里还有两个任务只做了评估、没有发布头：

| 任务 | 头 | 出处 |
|---|---|---|
| 视频动作识别 | 均匀取 8 帧的特征，取平均（SSv2 改为拼接）后接线性分类器 | [p. 13](https://www.alphaxiv.org/pdf/2304.07193?page=13) |
| 细粒度分类（iNaturalist 等） | 线性分类器 | [p. 13](https://www.alphaxiv.org/pdf/2304.07193?page=13) |

---

## 汇总

```
任务            需要头吗   头的复杂度            官方有现成的吗
─────────────────────────────────────────────────────────────
k-NN 分类        ✗         —                     —
以图搜图         ✗         —                     —
图像分类         ✓         Linear                ✓ (ImageNet)
语义分割         ✓         Linear → Mask2Former  ✓ (ADE20K / VOC)
深度估计         ✓         Linear → DPT          ✓ (NYU / KITTI)
零样本分类       ✓         vision head + 文本模型 ✓ (dino.txt, 仅 ViT-L)
视频分类         ✓         Linear                ✗ (论文评估用)
你的任务         ✓         自己选                 ✗
```

`★ Insight ─────────────────────────────────────`
- 一个 backbone **可以同时挂多个头**：图片只过一次 backbone，同一份特征同时送进分类头、分割头和深度头，得到三种结果。真正耗时的部分只算了一次。Depth Anything 3 就是这种思路：一个 DINOv2 backbone 接一个双分支的 DPT 头（Dual-DPT），同时预测深度和光线（DA3 PDF, p. 5）。
- 把深度"切成 256 个区间、再按权重加权平均"（AdaBins 风格的"分类-回归"）是一种常见技巧：既有分类式输出的稳定性，又能输出连续的深度值，不会被区间宽度卡住精度。
`─────────────────────────────────────────────────`
