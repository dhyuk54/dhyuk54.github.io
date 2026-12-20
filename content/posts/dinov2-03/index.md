---
title: "DINOv2 训练过程详解（面向初学者）"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv2"]
topics: ["视觉任务"]
weight: 3
tags: ["DINOv2", "自监督", "ViT"]
summary: "这一讲尽量不用公式，改用具体数字的小例子来解释。顺序是先看全景，再把每个零件拆开讲。"
hiddenInHomeList: true
paper:
  title: "DINOv2: Learning Robust Visual Features without Supervision"
  arxiv: "2304.07193"
  code: "https://github.com/facebookresearch/dinov2"
  venue: "TMLR 2024"
---

这一讲尽量不用公式，改用**具体数字的小例子**来解释。顺序是先看全景，再把每个零件拆开讲。

---

## 0. 全景：一次训练迭代在做什么

一句话概括：**同一张图片切出几个不同的局部，让"学生"网络看这些局部，去猜"老师"网络看完整大图后给出的答案。** 整个过程没有任何人工标签，答案来自老师网络自己。

```
                         一张图片    x
                                │
            ┌───────────────────┼───────────────────┐
            ▼                   ▼                   ▼
     ┌─────────────┐  ┌────────────────┐   ┌──────────────────┐
     │ 全局 crop 1 │  │ 全局    crop 2 │   │ 若干局部   crop  │
     │ 224×224     │  │ 224×224        │   │ 98×98 (小块)     │
     └──┬─────┬────┘  └──┬────────┬────┘   └───────┬──────────┘
        │     │          │        │                │
        │     └──────────┼────────┼────────┐       │
        │   (遮掉部分        │     │        ▼       ▼
        │    patch)      │        │    ┌──────────────────┐
        ▼                ▼        │    │  学生 Student    │ ◀── 用梯度下降更新
  ┌──────────────────────────┐    │    └───┬────────┬─────┘
  │    老师 Teacher          │       │        │        │
  │ (只看两张全局图,不遮挡)  │   ◀───┼─── EMA:老师 = 慢慢跟随学生
  └───┬──────────┬───────────┘    │        │        │
      │          │                │        │        │
  [CLS]答案   [patch]答案           │    [CLS]猜测  [被遮patch]猜测
      │          │                │        │        │
      └────┬─────┼────────────────┘        │        │
           ▼     ▼                         ▼        ▼
     ┌────────────────────────────────────────────────────┐
     │ L_DINO : 学生的  CLS    猜测 vs  老师的 CLS 答案   │   图像级
     │ L_iBOT : 学生补出的     patch vs  老师看到的 patch │   像素级
     │ L_KoLeo: 同一批图片的特征彼此不要挤在一起          │   正则项
     └────────────────────────────────────────────────────┘
```

DINOv2 自己的描述是：

> "We learn our features with a discriminative self-supervised method that can be seen as a combination of DINO and iBOT losses with the centering of SwAV (Caron et al., 2020). We also add a regularizer to spread features and a short high-resolution training phase." — [DINOv2, p. 5](https://www.alphaxiv.org/pdf/2304.07193?page=5)

所以，**弄懂 DINO（v1）和 iBOT，DINOv2 的训练就懂了八成**。下面一个零件一个零件地讲。

---

## 1. 造"不同的视角"：multi-crop

每张图片会随机裁出：
- **2 张全局 crop**：覆盖原图的大部分区域，缩放到 224×224。
- **若干张局部 crop**：只覆盖一小块区域，缩放到 98×98（DINOv2 用 98，见 [DINOv2, p. 6](https://www.alphaxiv.org/pdf/2304.07193?page=6)；DINO v1 用的是 96）。官方代码默认配置为 8 张局部 crop（`local_crops_number: 8`，见 [ssl_default_config.yaml](https://github.com/facebookresearch/dinov2/blob/main/dinov2/configs/ssl_default_config.yaml)）。

每张 crop 还会随机做颜色抖动、模糊等变换。

关键规则：**学生看所有 crop，老师只看全局 crop。**

> "All crops are passed through the student while only the global views are passed through the teacher, therefore encouraging "local-to-global" correspondences." — [DINO, p. 3](https://www.alphaxiv.org/pdf/2104.14294?page=3)

可以这样理解：学生只看到"一只鸟的爪子"这一小块，却必须给出和老师看完整张鸟图时一样的答案。为了做到这一点，学生必须学会**从局部推断整体是什么**，这正是有用的视觉理解能力。

---

## 2. 学生和老师：自蒸馏（self-distillation）

![DINO 自蒸馏结构图](figures/dino_fig2_selfdistill.png)

*DINO 原理图。同一张图 x 生成两个视角 x₁、x₂，分别送入学生和老师。两个网络结构完全相同，只是参数不同。老师的输出要先经过 centering 再做 softmax，并且 sg（stop-gradient）表示梯度不会传回老师。老师的参数由学生参数的 EMA 得到。[DINO, p. 2](https://www.alphaxiv.org/pdf/2104.14294?page=2)*

这张图里有三个要点：

### 2.1 老师和学生结构完全一样

两者都是同一种 ViT，只是参数不同。这里不存在一个"预先训练好的大老师"。

### 2.2 老师不通过反向传播学习（图中的 `sg`）

只有学生通过梯度下降更新。老师的输出被视为"标准答案"，梯度不会流回老师。

### 2.3 老师 = 学生的"慢速平均"（EMA）

每一步训练结束后，按下面的规则更新老师：

```
新老师参数 = λ × 旧老师参数 + (1 − λ) × 当前学生参数
```

**数字例子**：假设某个参数，老师当前是 1.000，学生是 2.000，λ = 0.994。

```
新老师 = 0.994 × 1.000 + 0.006 × 2.000 = 1.006
```

老师每一步只往学生的方向挪 0.6%。DINOv2 中 λ 按余弦曲线**从 0.994 逐渐升到 1.0**（[Table 16, p. 31](https://www.alphaxiv.org/pdf/2304.07193?page=31)），所以训练越到后期，老师越稳定。

**为什么老师反而比学生强？** DINO 作者的解释是，EMA 相当于把学生在过去很多步的版本做了平均，形成一个"集成模型"：

> "Our method can be interpreted as applying Polyak-Ruppert averaging during the training to constantly build a model ensembling that has superior performances. This model ensembling then guides the training of the student network." — [DINO, p. 9](https://www.alphaxiv.org/pdf/2104.14294?page=9)

`★ Insight ─────────────────────────────────────`
- 这形成了一个**自举（bootstrap）循环**：学生学老师 → 老师平均学生 → 老师变得更强 → 学生继续学更强的老师。整个过程不需要外部标签。
- 只有梯度不流回老师时，这个循环才成立。否则两个网络会"串通"，一起走向最省事的解（见第 4 节"坍塌"）。
`─────────────────────────────────────────────────`

---

## 3. 网络输出怎么变成可比较的"答案"

### 3.1 投影头和"原型"（prototypes）

ViT 输出的 CLS 特征会再经过一个小型 MLP（叫 **DINO head**），得到 K 个分数。DINOv2 中 K 大约是 **128k**（Table 1 中的 "+128k prototypes"；官方 ViT-g 配置为 131,072）。

可以把这 K 个分数理解为：网络**自己发明了约 13 万个"伪类别"**，每个分数表示"这张图有多像第 k 个伪类别"。这些伪类别没有名字，完全由训练自动形成。

> 详见 [什么是"伪类别"（原型 prototype）？为什么是 13 万个？](/posts/dinov2-04/)。

### 3.2 softmax：把分数变成概率

softmax 会把一串分数变成加起来等于 1 的概率。**温度 τ（tau）** 控制这个分布有多"尖锐"。具体做法是先把分数除以 τ，再做 softmax。

**数字例子**：3 个伪类别，分数分别是 `[2, 1, 0]`。

| 温度 τ | 除以 τ 后 | softmax 结果 | 直观感受 |
|---|---|---|---|
| 1.0 | [2, 1, 0] | [0.67, 0.24, 0.09] | 比较"犹豫" |
| 0.5 | [4, 2, 0] | [0.87, 0.12, 0.02] | 比较确定 |
| 0.1 | [20, 10, 0] | [≈1.00, ≈0.00, ≈0.00] | 非常确定（尖锐） |

**τ 越小，分布越尖锐。** DINO 给老师设了更低的温度：学生用 0.1，老师从 0.04 升到 0.07（[DINO, p. 4](https://www.alphaxiv.org/pdf/2104.14294?page=4)）。也就是说，**老师给出的答案更果断**，学生要去追这个果断的答案。这一步叫 **sharpening（锐化）**。DINOv2 论文正文没有单独列出温度值；官方代码默认配置中老师温度同样是前 30 个 epoch 从 0.04 升到 0.07（`warmup_teacher_temp: 0.04`、`teacher_temp: 0.07`）。

### 3.3 交叉熵：衡量学生猜得有多准

损失函数 $L = -\sum p_{\text{老师}} \log p_{\text{学生}}$ 看起来吓人，含义其实很简单：**老师认为可能性大的那几类，学生给出的概率越高，损失越小。**

**数字例子**：老师的答案是 `[0.9, 0.1, 0.0]`。

| 学生的猜测 | 损失 | 说明 |
|---|---|---|
| [0.8, 0.15, 0.05] | **0.39** | 和老师接近，损失小 |
| [0.2, 0.3, 0.5] | **1.57** | 押错了类，损失大 |

计算过程（以第一行为例）：$-(0.9 \times \ln 0.8 + 0.1 \times \ln 0.15) = 0.20 + 0.19 = 0.39$。老师给 0 的那一项乘出来是 0，直接忽略。

---

## 4. 最大的坑："坍塌"（collapse），以及怎么防

### 4.1 什么是坍塌

想一想：如果学生和老师**不管输入什么图片，都输出同一个答案**，比如永远是 `[1, 0, 0]`，学生和老师完全一致，损失就是最小值。

但这样的模型什么也没学到。这就是坍塌，它是自监督学习面临的头号问题。坍塌有两种形式：

```
 坍塌 A："一类独大"                坍塌 B："全部一样平"
 所有图 → [1.0, 0.0, 0.0]         所有图 → [0.33, 0.33, 0.33]
 (所有图都被分到同一个伪类别)        (模型对所有类别都没有倾向)
```

### 4.2 DINO 的解法：centering 和 sharpening 互相制衡

> "As shown experimentally in Section 5.3, centering prevents one dimension to dominate but encourages collapse to the uniform distribution, while the sharpening has the opposite effect. Applying both operations balances their effects which is sufficient to avoid collapse in presence of a momentum teacher." — [DINO, p. 4](https://www.alphaxiv.org/pdf/2104.14294?page=4)

**centering（中心化）**：从老师的分数中减去"最近一段时间所有图片的平均分数"。

**数字例子**：一个 batch 里有 3 张图，老师的原始分数如下，第 1 类明显"独大"。

```
           原始分数        平均值 [5.33, 1.33, 1.33]     减去平均后
图1:     [5, 1, 1]   ─────────────────────────▶  [-0.33, -0.33, -0.33]
图2:     [6, 2, 1]   ─────────────────────────▶  [ 0.67,  0.67, -0.33]
图3:     [5, 1, 2]   ─────────────────────────▶  [-0.33, -0.33,  0.67]
```

减完之后，"所有图第 1 类都高"这个共性被消掉，**只留下每张图的独特之处**，坍塌 A 就被压住了。但副作用是数值都变小、更平，容易滑向坍塌 B。

**sharpening（低温度）** 正好相反：它把小差异放大成果断的答案，可以对抗坍塌 B。

下面这张图验证了这一点：

![坍塌实验](figures/dino_fig7_collapse.png)

*DINO 的坍塌实验。左图：老师输出分布的熵（越高越平，越低越尖）。只用 sharpening（蓝）时熵迅速掉到 0，即坍塌 A；只用 centering（红虚线）时熵一直保持在最大值，即坍塌 B。右图：老师与学生之间的 KL 散度，只用任意一种时 KL 都降到 0，说明输出变成了与输入无关的常数。两者同时使用（橙）时，两条曲线都维持在中间值。[DINO, p. 9](https://www.alphaxiv.org/pdf/2104.14294?page=9)*

读图要点：**只看损失降没降是不够的。** 坍塌时损失也会降得很低，但右图的 KL 变成 0，意味着老师和学生"完全一致却毫无信息"。

> "A KL equal to zero indicates a constant output, and hence a collapse." — [DINO, p. 9](https://www.alphaxiv.org/pdf/2104.14294?page=9)

### 4.3 DINOv2 的升级：Sinkhorn-Knopp

DINOv2 把老师端的 centering 换成了 SwAV 中的 **Sinkhorn-Knopp（SK）**，迭代 3 次（[DINOv2, p. 6](https://www.alphaxiv.org/pdf/2304.07193?page=6)）。不用管名字，它的作用可以用"分座位"来理解：

```
把 batch 的打分排成一张表：行 = 图片，列 = 伪类别

 ┌──────────────────────┐
 │ 第1步：按列调整      │  让每个伪类别在这批图里"被分到的总量"差不多
 └──────────┬───────────┘  （没有哪个类别独占所有图）
            ▼
 ┌──────────────────────┐
 │ 第2步：按行调整      │  让每张图的概率加起来仍然等于 1
 └──────────┬───────────┘
            ▼
       重复 3 次 → 老师的答案
```

centering 只是"减去平均值"，而 SK 是**强制要求一个 batch 内的图片均匀分摊到各个伪类别上**，约束更强。

---

## 5. 像素级目标：iBOT 的"完形填空"

DINO 的损失只作用在 CLS token（代表整张图）上，所以 patch（每个小方块）学得不够好。iBOT 补上了这一块：

![iBOT 框架图](figures/ibot_fig3.png)

*iBOT 框架。同一张图的两个视角 u、v 被切成 patch，学生输入中部分 patch 被替换为 [MASK]（斜线方块），老师看到的是完整的 patch。右侧 L_MIM 要求学生在被遮住的位置上，预测老师在同一位置给出的分布；左侧灰色虚线 L_[CLS] 就是 DINO 的跨视角 CLS 损失。[iBOT, p. 4](https://www.alphaxiv.org/pdf/2111.07832?page=4)*

按步骤看：

```
同一张全局 crop
   │
   ├──▶ 老师：看到全部 patch ───────────────▶ 每个 patch 的"答案分布"
   │                                                │
   └──▶ 学生：随机遮住一部分 patch（变成 [MASK]）       │
             │                                       │
             ▼                                       ▼
        在被遮住的位置输出"猜测分布"  ◀── 交叉熵 ──  只比较被遮住的那些位置
```

这和 BERT 的"完形填空"思路一样。区别在于，**要补的不是像素颜色，而是老师在该位置给出的语义分布**。所以学生学到的是"这一块应该是翅膀的一部分"，而不是"这一块应该是棕色"。

iBOT 原文的遮挡比例：一半的图不遮，另一半的图随机遮掉 10%~50% 的 patch（[iBOT, p. 4](https://www.alphaxiv.org/pdf/2111.07832?page=4)）。DINOv2 论文正文没写具体比例；官方代码默认配置与此一致（`mask_sample_probability: 0.5`、`mask_ratio_min_max: [0.1, 0.5]`）。

**DINOv2 的改动：头不共享（untying heads）。** iBOT 中 CLS 和 patch 共用一个投影头，DINOv2 发现规模变大后，分开用两个头效果更好（[DINOv2, p. 6](https://www.alphaxiv.org/pdf/2304.07193?page=6)）。这个损失项对分割、深度等稠密任务带来接近 3% 的提升（[DINOv2, p. 9](https://www.alphaxiv.org/pdf/2304.07193?page=9)）。

---

## 6. KoLeo 正则：让特征"散开坐"

做法是：在一个 batch 里，先找到每张图特征的**最近邻**，计算两者的距离 d，再最小化 $-\log d$ 的平均值。

**数字例子**：

| 和最近邻的距离 d | −log d | 含义 |
|---|---|---|
| 0.01（几乎重合） | 4.61 | 惩罚很大 |
| 0.5（离得较远） | 0.69 | 惩罚小 |

所以它会**把挤在一起的特征推开**，就像公交车上的乘客会尽量分散着坐。DINOv2 只把它作用在第一张全局 crop 的 CLS 特征上，权重为 0.1（[DINOv2, p. 29](https://www.alphaxiv.org/pdf/2304.07193?page=29)）。它对检索任务的帮助最大：特征分得越开，"找最像的图"越不容易混淆。

---

## 7. 把代码和上面的概念对上

DINO 给了一段非常短的伪代码。DINOv2 的核心循环和它一样，只是额外加了 iBOT、KoLeo、SK 和 multi-crop：

![DINO 伪代码](figures/dino_alg1.png)

*DINO 的 PyTorch 伪代码（为简洁去掉了 multi-crop）。[DINO, p. 3](https://www.alphaxiv.org/pdf/2104.14294?page=3)*

逐行对照：

| 代码 | 对应概念 |
|---|---|
| `gt.params = gs.params` | 老师初始化为学生的副本（第 2 节） |
| `x1, x2 = augment(x), augment(x)` | 造两个视角（第 1 节） |
| `loss = H(t1, s2)/2 + H(t2, s1)/2` | **交叉对比**：学生看视角 2 去猜老师看视角 1 的答案，反过来也一样 |
| `update(gs)` | 只有学生走梯度下降 |
| `gt.params = l*gt.params + (1-l)*gs.params` | EMA 更新老师（第 2.3 节） |
| `C = m*C + (1-m)*cat([t1,t2]).mean(...)` | 更新 centering 用的平均值（第 4.2 节） |
| `t = t.detach()` | stop-gradient，梯度不回流老师 |
| `softmax(s / tps)` | 学生 softmax，温度较高 |
| `softmax((t - C) / tpt)` | 老师：先减中心（centering），再用低温度锐化（sharpening） |
| `-(t * log(s)).sum(...)` | 交叉熵（第 3.3 节） |

---

## 8. DINOv2 的训练配方（以 ViT-g 为例）

来自附录 [Table 16, p. 31](https://www.alphaxiv.org/pdf/2304.07193?page=31)：

| 项目 | 设置 | 白话解释 |
|---|---|---|
| 总步数 | 625k iterations | 参数更新 62.5 万次 |
| 优化器 | AdamW | 最常用的 Transformer 优化器 |
| batch size | 3072 | 每步同时看 3072 张图 |
| 学习率 | 3.5e-4，前 100k 步 warmup | 一开始小步走，避免训练崩掉 |
| weight decay | 余弦从 0.04 升到 0.2 | 越到后期越约束参数不要太大 |
| 老师动量 λ | 余弦从 0.994 升到 1.0 | 老师越来越稳 |
| stochastic depth | 0.4 | 每层有 40% 概率被跳过，起正则作用，同时省算力 |
| 精度 | float16（DINO head 的梯度用 float32） | 省显存，关键部分保精度 |
| 收尾 | 再用 518×518 分辨率训练 10k 步 | 低成本提升分割、深度效果 |

小模型（S/B/L）则由训练好的 ViT-g 当冻结老师蒸馏得到，流程和上面基本相同（见 [01](/posts/dinov2-01/) 第 5 节）。

`★ Insight ─────────────────────────────────────`
- DINOv2 在**算法上几乎没有新发明**。Table 1 的消融显示，它的提升来自十几个已有技巧的累积，加上 SK、KoLeo、头不共享这几处小改动，再叠加精选数据和大规模训练。读论文时值得留意这种"工程即贡献"的类型。
- 很多设置（LayerScale、stochastic depth、调整 warmup）是为了**训练不崩（不出现 NaN）**，而不是为了提分。Table 1 中 LayerScale 甚至让 linear probe 下降了 1.2，作者仍然保留了它。
`─────────────────────────────────────────────────`

---

## 一张图回顾全部

```
 ┌─────────┐   ┌──────────┐   ┌──────────────────────────────────┐
 │ 图片 x  │──▶│ multi-   │──▶│ 学生(全部crop, 部分patch遮挡)    │──┐
 └─────────┘   │ crop     │   └──────────────────────────────────┘  │
               │ +增强    │   ┌──────────────────────────────────┐  │
               │          │──▶│ 老师(仅全局crop, 无遮挡, 无梯度) │─────┤
               └──────────┘   └──────────────▲───────────────────┘  │
                                             │ EMA (λ:0.994→1)      │
                                             └─────── 学生参数    ◀──┤
                                                                     ▼
             ┌─────────────────────────────────────────────────────────────────┐
             │ 老师端：分数 → Sinkhorn-Knopp(防坍塌) → 低温 softmax(锐化)      │
             │ 学生端：分数 → softmax                                          │
             ├─────────────────────────────────────────────────────────────────┤
             │ L_DINO  (CLS, 跨视角)                                           │
             │ L_iBOT  (被遮 patch, 同视角)    → 相加 → 反向传播    → 更新学生 │
             │ 0.1 × L_KoLeo (特征散开)                                        │
             └─────────────────────────────────────────────────────────────────┘
```

---

## 可以动手试的实验

写一个能在 CPU 上跑的极简 DINO（几十行 PyTorch，用 CIFAR-10 这样的小数据集），亲手试三件事：只开 centering、只开 sharpening、两者都开，然后看熵和 KL 曲线是否出现上面坍塌图那样的现象。
