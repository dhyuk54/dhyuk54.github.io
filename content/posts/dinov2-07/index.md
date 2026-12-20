---
title: "DINOv2 是如何做深度估计的？"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv2"]
topics: ["视觉任务"]
weight: 7
tags: ["DINOv2", "自监督", "ViT"]
summary: "DINOv2 训练时从来没见过深度数据。 做深度估计时，backbone 完全冻结，只在上面训练一个\"深度头\"，用来把特征翻译成每个像素离相机多远（单位：米）。"
hiddenInHomeList: true
paper:
  title: "DINOv2: Learning Robust Visual Features without Supervision"
  arxiv: "2304.07193"
  code: "https://github.com/facebookresearch/dinov2"
  venue: "TMLR 2024"
---

## 先说结论

**DINOv2 训练时从来没见过深度数据。** 做深度估计时，backbone 完全**冻结**，只在上面训练一个"深度头"，用来把特征翻译成每个像素离相机多远（单位：米）。

论文对此的总结是：

> "These results highlight that our features, as well as the features extracted from OpenCLIP, are able to linearly separate complex information such as depth, even though neither was trained with this type of information." — [p. 16](https://www.alphaxiv.org/pdf/2304.07193?page=16)

这里的任务叫**单目深度估计（monocular depth estimation）**：只给一张普通 RGB 照片，没有双目相机，也没有激光雷达，要估计出每个像素的深度。

---

## 1. 整体流程

```
┌──────────┐    ┌─────────────────┐    ┌────────────────────┐    ┌─────────────────┐
│ 一张 RGB │───▶│ DINOv2 backbone │───▶│ patch 特征 + CLS   │───▶│ 深度头 (要训练) │───▶ 深度图
│ 照片     │    │ (冻结，不训练)  │    │ (可取 1 层或 4 层) │    │ 线性 或 DPT     │     每个像素 = 几米
└──────────┘    └─────────────────┘    └────────────────────┘    └───────┬─────────┘
                                                                         │
                                                       训练时：和真实深度比较
                                                       (NYU   用 Kinect 深度相机，
                                                        KITTI   用激光雷达)
```

论文设计了 **3 种深度头**，从简单到复杂（[p. 15–16](https://www.alphaxiv.org/pdf/2304.07193?page=15)）：

| 名称 | 用哪些特征 | 头的结构 | 输出方式 |
|---|---|---|---|
| **lin. 1** | 最后 1 层 | 一个线性层 | 256 个区间加权平均 |
| **lin. 4** | 4 个中间层拼接 | 一个线性层 | 256 个区间加权平均 |
| **DPT** | 4 个中间层 | DPT 卷积解码器 | 直接回归深度值 |

lin. 4 取的层（[p. 16](https://www.alphaxiv.org/pdf/2304.07193?page=16)）：ViT-S/B 取第 3、6、9、12 层，ViT-L 取第 5、12、18、24 层，ViT-g 取第 10、20、30、40 层。大致是在网络深度上**均匀取 4 个点**，浅层的细节和深层的语义都能用上。

---

## 2. 线性深度头：把深度切成 256 格

> "lin. 1: we extract the last layer of the frozen transformer and concatenate the [CLS] token to each patch token. Then we bi-linearly upsample the tokens by a factor of 4 to increase the resolution. Finally we train a simple linear layer using a classification loss by dividing the depth prediction range in 256 uniformly distributed bins and use a linear normalization following Bhat et al. (2021)." — [p. 15–16](https://www.alphaxiv.org/pdf/2304.07193?page=15)

逐步拆开（对照官方代码 [`decode_heads.py`](https://github.com/facebookresearch/dinov2/blob/main/dinov2/hub/depth/decode_heads.py) 的 `BNHead` 和 `depth_pred`）：

```
① 每个 patch 特征后面拼上 CLS 特征        [patch 384维 | CLS 384维] = 768维
   (patch 知道"我这块长什么样"，CLS 知道"整张图是什么场景")
                    │
                    ▼
② 双线性上采样 4 倍                       37×37 个 patch → 148×148 的特征图
                    │
                    ▼
③ 1×1 卷积（就是对每个位置做同一个 Linear）  每个位置 → 256 个分数
                    │
                    ▼
④ 线性归一化：ReLU → 加 0.1 → 除以总和      256 个分数 → 256 个加起来为 1 的权重
                    │
                    ▼
⑤ 加权平均：Σ 权重_k × 区间中心_k          → 这个位置的深度（米）
```

### 数字例子：第 ⑤ 步

为了简单，把 256 格缩成 5 格，深度范围 0~5 米：

```
区间中心(米):  1.0    2.0    3.0    4.0    5.0
权重:          0.0    0.1    0.6    0.3    0.0

深度 = 0.1×2 + 0.6×3 + 0.3×4 = 0.2 + 1.8 + 1.2 = 3.2 米
```

注意，结果是 **3.2 米**，不是"权重最大的那格" 3.0 米。因为取的是加权平均，输出是**连续值**，精度不会被区间宽度限制住。这种做法来自 AdaBins（论文中的 Bhat et al. 2021，代码注释写的是 "following Adabins"）。

`★ Insight ─────────────────────────────────────`
- 第 ① 步拼上 CLS 很关键。单看一个 14×14 的小块，很难判断它离相机多远，一块白墙在 1 米和 5 米处看起来差不多。CLS 提供了"这是一个客厅 / 一条街道"的全局信息，帮助确定尺度。
- 第 ③ 步的"线性层"作用于每个位置，所以整个头的参数量非常小。深度估计能做好，说明深度信息**已经编码在特征里**，头只是把它读出来。
`─────────────────────────────────────────────────`

---

## 3. DPT 解码器：更精细的版本

DPT（Dense Prediction Transformer，Ranftl et al. 2021）是专门为 ViT 设计的稠密预测解码器。论文中它被设置为**直接回归**深度值（[p. 16](https://www.alphaxiv.org/pdf/2304.07193?page=16)）。按照官方代码，它分三步：

```
取 4 个中间层的 token
        │
        ▼
┌───────────────────────────────────────────────────────────────┐
│ ① Reassemble：把 token 排回成 2D 特征图，并做成"金字塔"       │
│   CLS 信息拼进每个 patch（readout = project）                 │
│   第1层 → 放大 4 倍   第2层 → 放大 2 倍                       │
│   第3层 → 不变        第4层 → 缩小 2 倍                       │
│   （浅层负责细节、用高分辨率；深层负责语义、用低分辨率）      │
└──────────────────────────┬────────────────────────────────────┘
                           ▼
┌───────────────────────────────────────────────────────────────┐
│ ② Fusion：从最粗的一层开始，逐级放大，并和更细的一层融合      │
│   粗 ──▶ 融合 ──▶ 融合 ──▶ 融合 ──▶ 细                        │
└──────────────────────────┬────────────────────────────────────┘
                           ▼
┌───────────────────────────────────────────────────────────────┐
│ ③ HeadDepth：卷积 → 放大 2 倍 → 卷积 → ReLU → 卷积到 1 个通道 │
│   输出 = ReLU(...) + 最小深度  （每个像素一个深度值）         │
└───────────────────────────────────────────────────────────────┘
```

和线性头相比，DPT 多了**逐级上采样和多尺度融合**，所以物体边缘更锐利、细节更多。代价是参数更多、训练更慢。

---

## 4. 效果怎么样

### 定量结果

![Table 11 深度估计](figures/dinov2_table11_depth.png)

*Table 11。数值是 RMSE（越低越好），表头括号里是当时的 SOTA。NYUd 是室内场景，KITTI 是驾驶场景，NYUd → SUN RGB-D 表示在 NYUd 上训练、直接到 SUN RGB-D 上测试（没有在后者上训练）。[p. 16](https://www.alphaxiv.org/pdf/2304.07193?page=16)*

**RMSE 是什么**：预测深度和真实深度之差，先平方、再平均、最后开根号，单位是米。

```
3 个像素的误差：0.1 米、0.2 米、0.5 米
RMSE = √((0.01 + 0.04 + 0.25) / 3) = √0.1 ≈ 0.32 米
（大误差会被平方放大，所以 RMSE 对"错得离谱"的像素很敏感）
```

阅读要点：

1. **头越复杂越好**：每一行都是 lin. 1 > lin. 4 > DPT（误差越来越小）。
2. **模型越大越好**：DINOv2 从 ViT-S 到 ViT-g，误差持续下降。
3. **冻结 backbone 也能达到 SOTA**：ViT-g + DPT 在 KITTI 上是 2.11，SOTA 是 2.10；在 NYUd 上是 0.279，比 SOTA 的 0.330 还低。作者原话："our model, with the DPT decoder and frozen backbone, matches or exceeds the performance of the recent work of Li et al. (2022b)"（[p. 16](https://www.alphaxiv.org/pdf/2304.07193?page=16)）。
4. **文本监督学不到深度这种细节**：iBOT ViT-L 的误差比 OpenCLIP ViT-G 还低。作者认为："caption-based feature learning fails to learn subtle patterns like this one"（[p. 16](https://www.alphaxiv.org/pdf/2304.07193?page=16)）。

### 定性结果

![深度估计效果对比](figures/dinov2_fig7_depth.png)

*Figure 7 中的深度部分：两者都只用线性头，比较 OpenCLIP-G 和 DINOv2-g。颜色越亮表示越近，越暗表示越远。OpenCLIP 的结果噪点多、边界模糊；DINOv2 的家具轮廓清晰，远近过渡平滑。[p. 17](https://www.alphaxiv.org/pdf/2304.07193?page=17)*

看第二行右边的 SUN RGB-D 例子：DINOv2 的结果里能清楚看到摇椅的形状，OpenCLIP 几乎完全没识别出来。论文也提到："Some objects such as the chair on the SUN RGB-D image are completely ignored by OpenCLIP and correctly positioned using our features."（[p. 16](https://www.alphaxiv.org/pdf/2304.07193?page=16)）

### 换到完全不同的画风

![分布外样本](figures/dinov2_fig8_ood.png)

*Figure 8：在完全不同的领域（版画、油画、手绘草图、宠物照片）上直接使用在真实照片上训练的线性深度头（中间列）和分割头（右列），backbone 冻结。[p. 17](https://www.alphaxiv.org/pdf/2304.07193?page=17)*

这些画从来没有出现在深度训练数据里，但房间的远近结构依然估计得很合理。这说明特征里编码的是"场景的空间结构"，而不是某种画风或相机的特性。

---

## 5. 自己怎么用

官方提供了训练好的深度头，通过 `torch.hub` 加载（已核对 [`depthers.py`](https://github.com/facebookresearch/dinov2/blob/main/dinov2/hub/depthers.py)）：

```python
import torch

# 线性头（默认 4 层、NYU 室内权重）
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_ld")

# DPT 头；把 weights 换成 "KITTI" 即可得到驾驶场景的权重
model = torch.hub.load("facebookresearch/dinov2", "dinov2_vits14_dd", weights="KITTI")
```

官方还提供了一个完整示例 notebook：[depth_estimation.ipynb](https://github.com/facebookresearch/dinov2/blob/main/notebooks/depth_estimation.ipynb)。

**几个代码细节**：

| 细节 | 说明 |
|---|---|
| 深度范围 | `_get_depth_range`：NYU 权重是 0.001~10 米，KITTI 是 0.001~80 米 |
| 输入尺寸 | 自动在图片四周补边，使宽高都是 14 的倍数（`CenterPadding`） |
| 线性头的区间范围 | `_make_dinov2_linear_depth_head` 里写死为 0.001~80 米，并没有使用上面按数据集设定的范围（代码中的现状，原因未说明） |

**使用时要注意**：
- 这些头输出的是**米制绝对深度**，而尺度是从训练数据里学来的。NYU 头默认场景在 10 米以内，KITTI 头适合道路场景。换到其他场景（比如工地）时，绝对数值不一定准，**远近的相对关系**通常更可靠。这是推断，需要在实际数据上验证。
- DINOv2 的深度头是**用来评估特征质量的**，并不是专门的深度模型。如果真要做深度估计，更好的选择是专门训练过的模型。

---

## 6. 和 Depth Anything 3 的关系

专门的深度模型，正是在 DINOv2 + DPT 这套结构上发展起来的。`Papers/` 目录里的 Depth Anything 3 写道：

> "Depth Anything 3 employs a single transformer (vanilla DINOv2 model) without any architectural modifications. ... A dual-DPT head is used to predict depth and ray..." — DA3 PDF, p. 5

两者的对比如下：

```
DINOv2 论文的深度评估            Depth Anything 3
───────────────────────          ─────────────────────────────
DINOv2 backbone (冻结)     ──▶   DINOv2 backbone (参与训练)
DPT 头                      ──▶   Dual-DPT 头 (深度 + 光线)
NYU / KITTI 单个数据集      ──▶   大规模多来源数据 + 师生训练
单张图片                    ──▶   任意多张图片 (跨视角注意力)
目的：证明特征里有深度信息    ──▶   目的：做最好的深度 / 3D 模型
```

所以，读懂这一节，就读懂了 DA3 的地基。
