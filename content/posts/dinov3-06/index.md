---
title: "DINOv3 论文详解（按章节，面向初学者）"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv3"]
topics: ["视觉任务"]
weight: 6
tags: ["DINOv3", "自监督", "ViT"]
summary: "DINOv3 = 沿用 DINOv2 的自监督训练方法，把模型放大到 7B、数据放大到 17 亿张图，再用一个新损失 Gram anchoring 修复「训得越久、局部特征越差」的问题，最后蒸馏出一系列小模型。"
hiddenInHomeList: true
paper:
  title: "DINOv3"
  arxiv: "2508.10104"
  code: "https://github.com/facebookresearch/dinov3"
  venue: "2025"
---

> 通读论文正文 §1–§10 与附录 A、C 后整理。公式部分都先用白话和小数字例子说明，数字已用 python 验算。原文 PDF：`DINOv3_2508.10104.pdf`（本目录）。

---

## 0. 一句话总结

**DINOv3 = 沿用 DINOv2 的自监督训练方法，把模型放大到 7B、数据放大到 17 亿张图，再用一个新损失 Gram anchoring 修复「训得越久、局部特征越差」的问题，最后蒸馏出一系列小模型。**

```
┌───────────────┐   ┌───────────────┐   ┌─────────────────┐   ┌───────────────┐   ┌──────────────┐
│ §3.1 数据     │──▶│ §3.2 预训练   │──▶│ §4 Gram 修复    │──▶│ §5.1 高分辨率 │──▶│ §5.2 蒸馏    │
│ 170亿张原图   │   │ ViT-7B, 1M 步 │   │ 1M 步之后开始   │   │ 512/768 混合  │   │ ViT-S…H+     │
│ → 精选16.89亿 │   │ DINO+iBOT     │   │ 早期teacher当锚 │   │ + Gram        │   │ ConvNeXt T…L │
└───────────────┘   │ +KoLeo        │   └─────────────────┘   └───────────────┘   └──────┬───────┘
                    └───────────────┘                                                       ▼
                                                                              §5.3 文本对齐 dino.txt
                                                                              §8   卫星图像版 DINOv3
```

---

## 1. 动机（§1）

![DINOv3 Figure 1](figures/dinov3_fig1.png)
*Figure 1：(a) ImageNet 线性分类精度历年变化，自监督（SSL，蓝）起步晚但已追上监督（SL）和弱监督（WSL）；(b) 在深度、跟踪、分割三类 dense 任务上，最强的弱监督模型只有 DINOv3 的 67%–78%；(c)(d) DINOv3 在自然图像和航拍图像上的 PCA 特征图。[p. 2](https://www.alphaxiv.org/pdf/2508.10104?page=2)*

论文的立场：自监督学习（SSL）不需要标签、也不需要图文配对，数据规模几乎没有上限。分类精度已经追平其他路线，而 **dense 特征**是它独有的优势（图 b）。

DINOv2 继续放大时的三个障碍（原文见 [DINOv3 与 DINOv2 的区别](/posts/dinov3-03/)）：
1. 不知道如何从无标签数据中挑出有用的图像；
2. cosine 学习率调度要求事先定好总步数；
3. 训练越久，dense 特征越差。

后面三章分别解决这三个问题。

---

## 2. 数据（§3.1）

起点是 Instagram 公开帖子中约 **170 亿**张图（[p. 8](https://www.alphaxiv.org/pdf/2508.10104?page=8)），整理出三部分：

| 部分 | 怎么得到 | 目的 |
|---|---|---|
| **LVD-1689M**（16.89 亿张） | 用 DINOv2 特征做 5 层层次 k-means（每层簇数从 2 亿到 2.5 万），再按簇均衡采样 | **多样性**：各类视觉概念都覆盖到 |
| 检索集 | 从数据池中找与种子数据集相似的图像（沿用 DINOv2） | **实用性**：贴近下游任务 |
| 公开数据集 | ImageNet-1k/22k、Mapillary 街景 | 针对常用 benchmark 优化 |

训练时 **10% 的 batch 只含 ImageNet-1k**，其余混合所有数据（[p. 9](https://www.alphaxiv.org/pdf/2508.10104?page=9)）。论文 Table 1 用 200k 步短训练对比：单用聚类或检索各有短板，三部分混合后五项指标最好或接近最好。

---

## 3. 模型与预训练（§3.2）

### 3.1 架构
详见 [DINOv3 与 DINOv2 的区别](/posts/dinov3-03/) 的 Table 2，要点：
- 40 层，宽度 4096，6.7B 参数；patch 大小 16；
- 位置编码改为 **RoPE**，加入「box jittering」：坐标框随机缩放到 $[-s,s]$，$s\in[0.5,2]$，提升对分辨率、长宽比变化的鲁棒性（[p. 10](https://www.alphaxiv.org/pdf/2508.10104?page=10)）；
- 4 个 register token，吸收异常的高范数 patch（附录 A，[p. 53](https://www.alphaxiv.org/pdf/2508.10104?page=53)）；
- local crop 和 global crop 使用各自独立的 LayerNorm。

### 3.2 训练目标：师生自蒸馏

**学生**被梯度训练，**教师**是学生权重的滑动平均，学生要模仿教师的输出。

#### ① 交叉熵（DINO 和 iBOT 都用它）

- **直觉**：衡量学生猜得有多准。老师认为可能性大的类别，学生给的概率越高，损失越小。
- **类比**：老师心里有一份答案（「70% 是猫，20% 是狗，10% 是狐狸」），学生交卷，越接近答案分越高。
- **数字例子**：老师的分布 `[0.7, 0.2, 0.1]`

  | 学生的猜测 | 计算 | 损失 |
  |---|---|---|
  | `[0.6, 0.3, 0.1]`（接近） | −(0.7·log0.6 + 0.2·log0.3 + 0.1·log0.1) | **0.83** |
  | `[0.1, 0.2, 0.7]`（猜反） | −(0.7·log0.1 + 0.2·log0.2 + 0.1·log0.7) | **1.97** |

- **两个损失的区别**：DINO 用 CLS 做这道题（学生的 local 小图模仿教师的 global 大图），管全局语义；iBOT 用被遮 patch 做这道题（完形填空，见 [iBOT 是什么？损失、head 还是 backbone？](/posts/dinov3-05/)），管 dense 特征。

#### ② Sinkhorn-Knopp 居中（作用于教师输出）

- **直觉**：强制教师把一个 batch 的图片**均匀地**分配到各个「原型」上，防止所有图被分到同一类。
- **类比**：分班时规定每个班人数要差不多，不能都挤进一个班。
- **数字例子**（假设只有 3 张图、3 个原型，三张图都偏向原型 1）：

  ```
  普通 softmax 每张图的分布        各原型分到的「总人数」
  图1 [0.67 0.25 0.09]
  图2 [0.74 0.16 0.10]      ──▶  [2.07, 0.50, 0.43]  ← 原型1 被挤爆
  图3 [0.67 0.09 0.25]

  Sinkhorn-Knopp 迭代 3 次后
  图1 [0.32 0.48 0.21]
  图2 [0.39 0.36 0.26]      ──▶  [1.00, 1.00, 1.00]  ← 均衡了
  图3 [0.30 0.17 0.54]
  ```
  图 3 被「劝」去了原型 3，因为它本来就对原型 3 打分较高。

- **为什么需要**：没有这一步，师生可能都学会输出同一个答案，损失照样很低，但特征毫无用处。这叫「坍塌」。

#### ③ KoLeo 正则（作用于学生的 CLS 特征）

- **直觉**：让一个 batch 里各图的特征在空间中尽量**散开**。
- **类比**：公交车上乘客尽量分散着坐。
- **数字例子**：对每张图找离它最近的另一张图，距离为 d，惩罚为 −log d。

  | 最近邻距离 d | −log d | 含义 |
  |---|---|---|
  | 0.1（几乎挨着） | 2.30 | 惩罚大 |
  | 0.5 | 0.69 | |
  | 1.0（离得远） | 0 | 不惩罚 |

- DINOv3 每 16 个样本一组计算（[p. 10](https://www.alphaxiv.org/pdf/2508.10104?page=10)）。

#### ④ EMA（教师如何更新）

- **直觉**：教师不参与反向传播，每一步只把自己的权重向学生靠近一点点。
- **数字例子**：教师某个权重 1.0，学生 2.0，动量 m = 0.999 → 新教师 = 0.999×1.0 + 0.001×2.0 = **1.001**。教师变化很慢，给出的「答案」就比较稳定。

#### 合起来：预训练损失（公式，可跳过）

$$\mathcal{L}_{\text{Pre}} = \mathcal{L}_{\text{DINO}} + \mathcal{L}_{\text{iBOT}} + 0.1 \cdot \mathcal{L}_{\text{DKoleo}}$$

| 符号 | 读法 | 含义 |
|---|---|---|
| $\mathcal{L}_{\text{Pre}}$ | L pre | 第一阶段（预训练）的总损失 |
| $\mathcal{L}_{\text{DINO}}$ | L DINO | CLS 上的交叉熵，管全局语义 |
| $\mathcal{L}_{\text{iBOT}}$ | L iBOT | 被遮 patch 上的交叉熵，管 dense 特征 |
| $\mathcal{L}_{\text{DKoleo}}$ | L D-KoLeo | 分组计算的 KoLeo，「D」表示分布式实现 |
| 0.1 | | KoLeo 只是辅助项，所以权重小 |

### 3.3 优化：去掉所有调度

> "To overcome this, we get rid of all parameter scheduling, and train with constant learning rate, weight decay, and teacher EMA momentum. This has two main benefits. First, we can continue training as long as downstream performance continues to improve." — [p. 10](https://www.alphaxiv.org/pdf/2508.10104?page=10)

设置：总 batch 4096，256 张 GPU，每张图 2 个 256px global crop + 8 个 112px local crop，训练 1M 步。

---

## 4. Gram anchoring（§4，论文核心）

**问题**（[DINOv3 论文与代码 / 配置逐项对照](/posts/dinov3-02/) 的 Figure 5）：ViT-7B 在约 200k 步后，分类精度继续上升，分割精度却开始下降。原因是 patch 特征越来越像 CLS，失去局部性。

**Gram 矩阵是什么**
- **直觉**：给一张图的所有 patch 两两计算相似度，排成一张表（行和列都是 patch，格子里是相似度）。这张表描述「哪些 patch 彼此相像」。
- **余弦相似度**：两个向量方向一致为 1，垂直为 0。Gram 矩阵每一格就是两个 patch 的余弦相似度。

**Gram loss**
- **直觉**：要求学生的「相似度表」和早期教师（Gram teacher）的那张表一致，但不要求特征本身一样。
- **类比**：要求一群人的「相对站位」不变（谁挨着谁、谁离谁远），但整体可以平移或旋转。
- **数字例子**（假设每张图只有 3 个 patch，特征只有 2 维）：

  ```
  Gram teacher 的相似度表          学生 A（乱了）               学生 B（整体旋转 90°）
        p1    p2    p3              p1   p2   p3                 p1    p2    p3
  p1  1.00  0.995 0.00         p1  1.0  0.60 0.80          p1  1.00  0.995 0.00
  p2  0.995 1.00  0.10         p2  0.6  1.00 0.96          p2  0.995 1.00  0.10
  p3  0.00  0.10  1.00         p3  0.8  0.96 1.00          p3  0.00  0.10  1.00

  逐格相减后平方再求和：          学生 A → 3.07（惩罚）         学生 B → 0（不惩罚）
  ```
  学生 B 的每个特征向量都变了，但相对关系没变，所以完全不受惩罚。这正是论文的设计意图：

  > "By operating on the Gram matrix rather than the feature themselves, the local features are free to move, provided the structure of similarities remains the same." — [p. 12](https://www.alphaxiv.org/pdf/2508.10104?page=12)

- （公式，可跳过）$\mathcal{L}_{\text{Gram}} = \left\| X_S X_S^\top - X_G X_G^\top \right\|_F^2$

  | 符号 | 读法 | 含义 |
  |---|---|---|
  | $X_S$ | X 下标 S | 学生的 patch 特征表（行 = patch，列 = 特征维度），每行归一化为长度 1 |
  | $X_G$ | X 下标 G | Gram teacher 的 patch 特征表 |
  | $X X^\top$ | X 乘 X 转置 | 得到 patch 两两相似度表，即 Gram 矩阵 |
  | $\|\cdot\|_F^2$ | Frobenius 范数的平方 | 表中每一格先平方再全部相加 |

**refinement 阶段的总损失**（公式，可跳过）：

$$\mathcal{L}_{\text{Ref}} = w_D \mathcal{L}_{\text{DINO}} + \mathcal{L}_{\text{iBOT}} + w_{DK} \mathcal{L}_{\text{DKoleo}} + w_{\text{Gram}} \mathcal{L}_{\text{Gram}}$$

即在预训练损失基础上加 Gram 项，各 $w$ 是权重，附录给出 $w_{\text{Gram}} = 2$。

**三个关键设计**：
1. **1M 步之后才启用**，每 10k 步把 Gram teacher 刷新为当前 EMA 教师，最多 3 次（[p. 12](https://www.alphaxiv.org/pdf/2508.10104?page=12)、[p. 58](https://www.alphaxiv.org/pdf/2508.10104?page=58)）。
2. **Gram teacher 要用早期的**：100k 或 200k 步的教师效果好，1M 步的明显变差（Figure 9b）。
3. **Gram teacher 输入 2 倍分辨率**，特征图再 bicubic 下采样到学生尺寸。特征图更平滑，ADE20k 额外提升约 2 mIoU（[p. 13](https://www.alphaxiv.org/pdf/2508.10104?page=13)）。

**效果**：Figure 8 显示加入 Gram 后 10k 步内 dense 指标明显回升，分类基本不受影响。加 Gram 后 iBOT loss 下降更快、DINO loss 几乎不变，说明 Gram 和 iBOT 对特征的作用方向相近。

---

## 5. 后训练（§5）

### 5.1 高分辨率适配
混合尺寸再训练 10k 步：global crop 取 {512, 768}，local crop 取 {112, 168, 224, 336}。同样加 Gram，Gram teacher 为上一阶段的 7B 教师：

> "We found this component to be essential: without it, the model performance on dense prediction tasks degrades significantly." — [p. 15](https://www.alphaxiv.org/pdf/2508.10104?page=15)

训练时最高分辨率只有 768，但模型在 4K 以上分辨率仍能输出稳定的特征图。

### 5.2 蒸馏为小模型

![DINOv3 Figure 12](figures/dinov3_fig12.png)
*Figure 12：多学生并行蒸馏。所有 GPU 先一起跑 7B 教师推理（绿色），all-gather 共享结果后再分组训练 3 个不同大小的学生。按学生计算量分配 GPU 数，让各组用时接近，减少在同步屏障前的等待。[p. 16](https://www.alphaxiv.org/pdf/2508.10104?page=16)*

- 蒸馏时教师固定为 7B 模型，不用 EMA，也**不加 Gram**：「We do not observe patch-level consistency issues and therefore do not apply the Gram anchoring technique.」（[p. 15](https://www.alphaxiv.org/pdf/2508.10104?page=15)）
- 蒸馏出 ViT-S（21M）、S+（29M）、B（86M）、L（0.3B）、H+（0.8B），以及 ConvNeXt T/S/B/L。
- 并行蒸馏的好处：教师推理只算一次，所有学生共享。每多一个学生，只增加它自己的训练开销。

### 5.3 文本对齐（dino.txt）
冻结 DINOv3 视觉部分，从头训练文本编码器做对比学习（LiT 范式）。关键改进是把 **patch 特征平均值与 CLS 拼接**后再对齐文本，让局部特征也能对应文本（[p. 17](https://www.alphaxiv.org/pdf/2508.10104?page=17)）。ViT-L 规模对比（Table 16，[p. 33](https://www.alphaxiv.org/pdf/2508.10104?page=33)）：开放词汇分割 ADE20k 达 24.7，高于 PE 的 17.6；但全局任务（分类、检索）仍不如 SigLIP 2 和 PE。

---

## 6. 实验结果（§6–§7）

评测原则：**backbone 始终冻结**，只在上面训练轻量的头或解码器。

| 类别 | 代表结果 | 出处 |
|---|---|---|
| Dense 线性探测 | ADE20k 55.9，比 DINOv2 高 6.4 mIoU；深度估计 5 项全部最好 | [DINOv3 与 DINOv2 的区别](/posts/dinov3-03/) Table 3 |
| 特征可视化 | PCA 图明显更干净 | Figure 13 |
| 目标检测 | 冻结 7B，只训 100M 参数的 Plain-DETR 解码器，COCO 66.1 mAP，当时最好 | [p. 26](https://www.alphaxiv.org/pdf/2508.10104?page=26) |
| 语义分割 | 冻结 backbone + Mask2Former，ADE20k 63.0 mIoU，与 ONE-PEACE 持平 | [p. 27](https://www.alphaxiv.org/pdf/2508.10104?page=27) |
| 分类 | ObjectNet 比 DINOv2 高 13%；ImageNet val 比 SigLIP 2/PE 低 0.7–0.9 | [p. 23](https://www.alphaxiv.org/pdf/2508.10104?page=23) |
| 小模型家族 | ViT-L 在 ADE20k 上比 DINOv2 同尺寸高 6 mIoU 以上；H+ 接近 7B | [p. 29](https://www.alphaxiv.org/pdf/2508.10104?page=29) |

> "We argue that achieving such strong performance without specializing the backbone is an enabler for various practical applications: A single backbone forward can provide features that support multiple tasks, reducing compute requirements." — [p. 27](https://www.alphaxiv.org/pdf/2508.10104?page=27)

---

## 7. 卫星图像（§8）

同一套方法在 **SAT-493M**（4.93 亿张 Maxar 卫星图）上训练了卫星版 7B，只改了 RGB 归一化参数和训练长度：预训练 100k 步，Gram 10k 步，高分辨率 8k 步（[p. 33](https://www.alphaxiv.org/pdf/2508.10104?page=33)）。

值得注意：在 LoveDA、iSAID、DIOR 这些高分辨率遥感任务上，**网页图训练的 Web 7B 反而比卫星版 7B 更好**（Table 19，[p. 36](https://www.alphaxiv.org/pdf/2508.10104?page=36)）。§8.2 冠层高度估计未细读。

---

## 8. 成本（§9）

| | GPU 小时 | 耗电 | 碳排放 |
|---|---|---|---|
| DINOv2 ViT-g（625k 步，A100） | 22,016 | 9.7 MWh | 3.7 t |
| DINOv3 ViT-7B（1M 步，H100） | 61,440 | 47 MWh | 18 t |
| DINOv3 整个项目（所有实验合计） | 约 900 万 | — | 约 2600 t |

数据来自 [p. 36](https://www.alphaxiv.org/pdf/2508.10104?page=36)。整个项目的总开销约为单次训练的 150 倍，大部分算力花在探索和消融上。

---

> [!tip] Insight
> - **全文主线**：「长期训练 → dense 特征退化 → Gram 修复」。常数调度让训练可以无限延长；Gram 解决延长带来的副作用；高分辨率阶段和蒸馏也围绕「dense 特征是否保住」设计（蒸馏不加 Gram，是因为固定教师不会退化）。
> - **Gram 只约束相对结构**（数字例子中旋转后损失为 0），所以几乎不影响全局分类，却能修复局部特征。这是它能「后期补救」的关键：不推翻 1M 步学到的语义，又把局部结构拉回正轨。
> - **论文没讲清楚的地方**（见 [DINOv3 论文与代码 / 配置逐项对照](/posts/dinov3-02/)）：预训练 EMA 动量（0.994 vs 附录 0.999）、KoLeo 用一个还是两个 global crop、高分辨率阶段 10k 还是 30k 步、Gram 阶段的 lr 和 DINO local 权重。复现时以代码配置为准。

**未细读的部分**：§6.1.3–6.1.6（3D 对应、物体发现、视频）、§6.3.3 深度系统、§8.2 冠层高度、附录 A 中 attention bias 的结论、附录 B/D 的评测细节。
