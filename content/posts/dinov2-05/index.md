---
title: "基础概念：backbone、分类头、抽取特征"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv2"]
topics: ["视觉任务"]
weight: 5
tags: ["DINOv2", "自监督", "ViT"]
summary: "把一个视觉模型想象成两个人合作："
hiddenInHomeList: true
paper:
  title: "DINOv2: Learning Robust Visual Features without Supervision"
  arxiv: "2304.07193"
  code: "https://github.com/facebookresearch/dinov2"
  venue: "TMLR 2024"
---

## 一个比喻

把一个视觉模型想象成两个人合作：

```
┌──────────┐     ┌────────────────────────┐     ┌────────────────┐     ┌──────────────┐
│  图片    │────▶│ 观察员 (backbone)      │────▶│ 一份描述       │────▶│ 判断员 (头)  │─────▶ 答案
└──────────┘     │ 见过上亿张图，经验丰富 │     │ = 一串数字     │     │ 针对具体任务 │     "这是鸟"
                 │ 只负责"描述看到什么"   │     │ = 特征 feature │     └──────────────┘
                 └────────────────────────┘     └────────────────┘
```

| 术语 | 比喻 | 实际是什么 |
|---|---|---|
| **backbone（主干网络）** | 见多识广的观察员 | 模型中又大又贵的部分，比如 DINOv2 的 ViT |
| **特征（feature）** | 观察员写下的描述 | backbone 输出的一串数字（向量） |
| **抽取特征（feature extraction）** | 让观察员看图，把描述拿出来 | 把图片送进 backbone 跑一遍，取出输出的数字 |
| **头（head）** | 根据描述做判断的人 | 接在 backbone 后面的小网络，把特征变成任务的答案 |
| **分类头（classification head）** | 专门判断"这是哪一类"的人 | 最常见的头：特征 → 每个类别一个分数 |

---

## 1. 特征：一串数字

DINOv2 ViT-S/14 看一张 224×224 的图，会输出：

```
CLS 特征   : 384 个数          ← 描述"整张图"
patch 特征 : 256 × 384 个数    ← 16×16 个小方块，每块各有 384 个数
```

（384 是 ViT-S 的特征维度，ViT-L 是 1024，ViT-g 是 1536，见 [Table 17, p. 31](https://www.alphaxiv.org/pdf/2304.07193?page=31)。）

**这些数字人看不懂**，每一维不对应"有没有羽毛"这种明确含义。但它们有一个关键性质：**内容相似的图，特征也相近**（Figure 1 的 PCA 图就是在展示这一点，见 [02](/posts/dinov2-02/)）。

---

## 2. 抽取特征：只用 backbone 跑一遍，不训练它

"抽取"的意思是：模型参数**冻结不动**，只做一次前向计算，把结果存下来。

```python
import torch

backbone = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")  # 下载 backbone
backbone.eval()                                     # 推理模式

x = torch.randn(1, 3, 224, 224)                     # 一张图（这里用随机数代替）
with torch.no_grad():                               # 不计算梯度 = 不训练
    out = backbone.forward_features(x)

cls_feat   = out["x_norm_clstoken"]                  # 形状 [1, 384]
patch_feat = out["x_norm_patchtokens"]               # 形状 [1, 256, 384]
```

（`forward_features` 返回的 key 名称已核对官方 [`vision_transformer.py`](https://github.com/facebookresearch/dinov2/blob/main/dinov2/models/vision_transformer.py)。）

---

## 3. 分类头：特征 → 类别分数

最简单的分类头就是**一个线性层**：每个类别有一组权重，和特征做"加权求和"，得到这个类别的分数。

**数字例子**（为了好懂，假装特征只有 4 维，并且每一维有含义；真实特征没有这种可解释性）：

```
特征 f = [0.9,   0.1,   0.8,   0.0]
          羽毛   轮子   翅膀形  金属光泽

分类头的权重（每类一行）：
  鸟   = [1.0,  0.0,  1.0,  0.0]  → 0.9×1 + 0.1×0 + 0.8×1 + 0.0×0 = 1.7  ← 最高
  飞机 = [0.0,  1.0,  1.0,  1.0]  → 0.1 + 0.8 + 0.0               = 0.9
  汽车 = [0.0,  1.0,  0.0,  1.0]  → 0.1 + 0.0                     = 0.1

softmax 后 ≈ [鸟 0.61, 飞机 0.27, 汽车 0.12] → 预测：鸟
```

用 PyTorch 写就是一行：

```python
head = torch.nn.Linear(384, 3)   # 384 维特征 → 3 个类别分数
scores = head(cls_feat)          # 形状 [1, 3]
```

ViT-S/14 backbone 有约 2100 万个参数（官方 [README](https://github.com/facebookresearch/dinov2)），而这个分类头只有 384 × 3 + 3 = **1155 个参数**。

---

## 4. 为什么要把模型拆成"backbone + 头"

```
                    ┌──────────────────────┐
                    │ DINOv2 backbone      │   训练一次（Meta   花了大量算力）
                    │ (冻结，所有任务共用) │
                    └──────────┬───────────┘
                               │ 特征
        ┌───────────────┬──────┴───────┬─────────────────┐
        ▼               ▼              ▼                 ▼
  ┌───────────┐  ┌────────────┐ ┌─────────────┐  ┌──────────────┐
  │ 分类头    │  │ 分割头     │ │ 深度头      │  │ 检索         │
  │ 你的 5 类 │  │ 每个patch  │ │ (DPT 解码器)│  │ (不需要头,   │
  │           │  │ 一个类别   │ │             │  │  直接比特征) │
  └───────────┘  └────────────┘ └─────────────┘  └──────────────┘
     各自训练，又小又便宜，几分钟到几小时
```

- **backbone 很贵**：需要上亿张图、大量 GPU，普通人训不起。
- **头很便宜**：只有几千到几百万个参数，用几百张标注图、一张显卡就能训练。
- **一个 backbone 可以配很多头**：换一个任务只需要换头，backbone 不用动。

DINOv2 论文评估分类效果时，就是这样做的：

> "We evaluate the quality of features by training a simple classifier over a frozen backbone, and do not perform finetuning of the backbone weights." — [p. 11](https://www.alphaxiv.org/pdf/2304.07193?page=11)

---

## 5. 三种用法：冻结、微调、从头训练

| 用法 | backbone | 头 | 需要的数据和算力 | 什么时候用 |
|---|---|---|---|---|
| **冻结 + 训头**（linear probe） | 不动 | 训练 | 少 | 数据少、想快速验证。DINOv2 的主打用法 |
| **微调**（finetune） | 跟着一起小幅更新 | 训练 | 中等 | 数据较多、想再提几个点 |
| **从头训练** | 随机初始化后训练 | 训练 | 非常多 | 基本不建议 |

对 DINOv2 来说，微调的收益不大。在 ImageNet 上，ViT-g 从冻结 + 线性头的 86.5% 微调到 88.5%，只多了 2 个点（[Table 5, p. 12](https://www.alphaxiv.org/pdf/2304.07193?page=12)）。作者因此说：

> "As DINOv2 leads to features that are strong in both the linear and finetuning settings, a strong property of our approach is that finetuning is optional." — [p. 12](https://www.alphaxiv.org/pdf/2304.07193?page=12)

---

## 6. 和前面笔记的联系：训练时也有"头"

在 [04](/posts/dinov2-04/) 里讲过的 **DINO head**（带 13 万个原型）也是一个"头"，只不过它是**训练时用的头**：

```
预训练阶段：  backbone ──▶ DINO 头 / iBOT 头 ──▶ 自监督损失   （训练完丢掉头）
使用阶段：    backbone ──▶ 你自己的头 ──────────▶ 你的任务     （换上新头）
```

backbone 是唯一被保留和发布的部分。

`★ Insight ─────────────────────────────────────`
- 判断一个预训练模型好不好，业界常用的标准就是"冻结 backbone + 最简单的线性头"能达到多少分（linear probe）。头越简单，分数就越能反映**特征本身**的质量，而不是头的能力。
- 同一个"抽取特征"的步骤可以只跑一次、把特征存到硬盘上，之后反复训练各种头，完全不用再跑 backbone。论文附录里的 linear probe 网格搜索就利用了这一点：backbone 只推理一次，同时喂给很多个线性分类器（[p. 31](https://www.alphaxiv.org/pdf/2304.07193?page=31)）。
`─────────────────────────────────────────────────`
