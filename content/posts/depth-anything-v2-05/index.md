---
title: "模型结构与代码对照"
date: 2026-12-13T12:45:37+09:00
draft: false
categories: [论文笔记]
series: ["DepthAnythingV2"]
weight: 5
topics: ["视觉任务"]
tags: ["DepthAnythingV2", "深度估计", "自监督"]
summary: "论文只说“DPT 解码器接 DINOv2 编码器”（p. 8），具体怎么接，要看代码："
hiddenInHomeList: true
paper:
  title: "Depth Anything V2"
  arxiv: "2406.09414"
  code: "https://github.com/DepthAnything/Depth-Anything-V2"
  venue: "NeurIPS 2024"
---

> 基于官方仓库 [DepthAnything/Depth-Anything-V2](https://github.com/DepthAnything/Depth-Anything-V2) commit `a561b84`，所有代码链接都指向这个版本。上一篇：[DA-2K 评测基准与实验](/posts/depth-anything-v2-04/)。

---

## 1. 仓库里有什么、没有什么

| 论文内容 | 仓库里有没有 |
|---|---|
| 模型结构（DINOv2 + DPT） | ✅ `depth_anything_v2/dpt.py` |
| 相对深度推理 | ✅ `run.py`、`run_video.py` |
| 度量深度微调（Hypersim / VKITTI） | ✅ `metric_depth/train.py` |
| **相对深度训练**：教师、打伪标签、学生、$\mathcal{L}_{ssi}$ / $\mathcal{L}_{gm}$、忽略 top-10%、特征对齐 | ❌ **没有公开** |

> [!warning] 论文与代码不一致 ①：核心训练配方无法从代码核对
> 论文最重要的部分，也就是 [三步训练流程与损失函数](/posts/depth-anything-v2-03/) 里的整个训练流程，在仓库里**没有代码**。$\mathcal{L}_{gm}$ 权重 2.0、忽略 10% 最大损失区域等细节只能相信论文的描述。

---

## 2. 一张图的前向过程（ViT-L，输入 518×518）

论文只说“DPT 解码器接 DINOv2 编码器”（[p. 8](https://www.alphaxiv.org/pdf/2406.09414?page=8)），具体怎么接，要看代码：

```
图片 [1, 3, 518, 518]
   │  patch size 14 → 518/14 = 37
   ▼
DINOv2-L 编码器（24 层）
   │  取第 4、11、17、23 层的输出（共 4 层）
   ▼
4 份 patch token [1, 1369, 1024]   （37×37 = 1369 个 token）
   │  reshape 成特征图 [1, 1024, 37, 37]
   │  1×1 卷积分别投影到 256 / 512 / 1024 / 1024 通道
   ▼
调整到 4 种分辨率（resize_layers）
   ├─ 第 1 层：反卷积 ×4 → 148×148   （浅层，管细节）
   ├─ 第 2 层：反卷积 ×2 →  74×74
   ├─ 第 3 层：不变      →  37×37
   └─ 第 4 层：卷积 ÷2   →  19×19   （深层，管全局）
   ▼
RefineNet 自底向上融合：19 → 37 → 74 → 148 → 296
   ▼
卷积 → 双线性插值到 518×518 → 卷积到 1 通道 → ReLU
   ▼
逆深度图 [1, 518, 518]（非负，越大越近）
```

对应代码：

- 取哪几层：[`dpt.py` L164–L169](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/depth_anything_v2/dpt.py#L164-L169)
  - ViT-S / ViT-B（12 层）：第 2、5、8、11 层
  - ViT-L（24 层）：第 4、11、17、23 层
  - ViT-G（40 层）：第 9、19、29、39 层
- 4 种分辨率的上下采样：[`dpt.py` L61–L81](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/depth_anything_v2/dpt.py#L61-L81)
- 解码器前向（reshape → 投影 → 融合 → 插值）：[`dpt.py` L117–L150](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/depth_anything_v2/dpt.py#L117-L150)
- 整体前向和最后的 ReLU：[`dpt.py` L176–L185](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/depth_anything_v2/dpt.py#L176-L185)

> [!tip] Insight
> 取的 4 层大致在编码器深度的 1/4、1/2、3/4 和最后一层。浅层特征被放大 4 倍，负责边缘细节；最深层被缩小一半，负责全局布局。这就是 DPT 能同时兼顾“细”和“稳”的原因：**细节来自浅层，鲁棒来自深层**。

---

## 3. 相对深度 vs 度量深度：只差一个输出头

| | 相对深度（`depth_anything_v2/`） | 度量深度（`metric_depth/`） |
|---|---|---|
| 输出含义 | 仿射不变逆深度，没有单位 | 以**米**为单位的深度 |
| 输出头最后一层 | `ReLU`（[L113](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/depth_anything_v2/dpt.py#L109-L115)） | `Sigmoid`（[L113](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/depth_anything_v2/dpt.py#L109-L114)） |
| 前向最后一步 | `F.relu(depth)` | `depth × max_depth`（[L183](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/depth_anything_v2/dpt.py#L183)） |
| 输出范围 | $[0, +\infty)$ | $(0,\ \text{max\_depth})$，默认 20 米（[train.py L33](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/train.py#L33)） |
| 损失 | （未公开） | SiLog（[loss.py L5–L16](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/util/loss.py#L5-L16)） |

**数字例子**：Sigmoid 输出 0.25，`max_depth = 20`，那么预测深度就是 0.25 × 20 = **5 米**。Sigmoid 永远不会输出 0 或 1，所以预测值永远在 0 到 20 米之间，不会超出范围。官方的设置是室内模型 20 米、室外模型（VKITTI）80 米（[metric_depth/README.md L47](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/README.md?plain=1#L47)）。

度量深度训练用的 SiLog 损失：

$$
\mathcal{L}_{silog} = \sqrt{\frac{1}{n}\sum_i g_i^2 - \lambda\left(\frac{1}{n}\sum_i g_i\right)^2}, \qquad g_i = \log d^*_i - \log d_i,\quad \lambda = 0.5
$$

第二项减去了“整体对数偏差”的一部分。**数字例子**：如果预测整体都偏小同一个比例，每个像素的 $g_i$ 都等于同一个 $c$，那么损失为 $\sqrt{c^2 - 0.5c^2} = c/\sqrt{2} \approx 0.71c$，比不做扣除时的 $c$ 小约 29%。$\lambda=1$ 时完全不惩罚整体缩放（损失为 0），$\lambda=0$ 时就退化为普通的对数均方根误差。度量深度需要预测出绝对尺度，所以不能完全忽略整体缩放，取 0.5 是一种折中。

度量深度微调的其他细节（[train.py](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/train.py)）：

- **只加载编码器权重，DPT 头从零开始训练**：`if 'pretrained' in k` 只保留编码器参数（[L88–L91](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/train.py#L88-L91)）。
- AdamW 优化器，编码器学习率 5e-6，解码器 ×10，weight decay 0.01（[L98–L102](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/train.py#L98-L102)）。
- 学习率按 $(1 - \text{iter}/\text{total})^{0.9}$ 衰减（[L142–L145](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/train.py#L142-L145)）。
- 只在 `min_depth ≤ 深度 ≤ max_depth` 的有效像素上计算损失（[L133](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/metric_depth/train.py#L133)）。

> [!warning] 论文与代码不一致 ②：度量深度不是同一套方案
> - **论文 Table 4** 的度量深度结果（NYU-D、KITTI）用的是 **ZoeDepth 流程**，只把编码器换成了 V2 的（[p. 9](https://www.alphaxiv.org/pdf/2406.09414?page=9)）。
> - **仓库发布的度量深度代码**并不是 ZoeDepth，而是直接把相对深度的输出头改成 `Sigmoid × max_depth`，损失用 SiLog，数据换成 Hypersim / VKITTI 合成数据。
> - 所以**用这份代码复现不出 Table 4**。论文 7.3 节其实也提到，发布的模型是另外在合成数据上微调的（[p. 9](https://www.alphaxiv.org/pdf/2406.09414?page=9)），但没有说明连模型结构和损失也换了。

---

## 4. 推理：输入分辨率怎么控制

推理时，短边缩放到 `input_size`（默认 518，[run.py L16](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/run.py#L16)），长宽都调整为 14 的倍数，预测完再插值回原图大小（[`infer_image` L187–L194](https://github.com/DepthAnything/Depth-Anything-V2/blob/a561b849ebae10a6f5ef49e26c83cbbcd36c71bf/depth_anything_v2/dpt.py#L187-L194)）。

附录 B.8 的“推理时提高分辨率可以让结果更锐利”（[p. 14](https://www.alphaxiv.org/pdf/2406.09414?page=14)），在代码里就是把 `--input-size` 调大：

```bash
python run.py --encoder vitl --img-path photo.jpg --input-size 1036   # 2 倍：37×37 → 74×74 个 patch
```

代价是 token 数变为 4 倍，自注意力的计算量约为 16 倍（token 数的平方）。

> [!tip] Insight
> 论文里的“仿射不变逆深度”在代码里就体现为最后那个 `ReLU`：输出非负、没有单位、越大越近。拿到这张图后，如果要用作米制深度，必须先用其他信息（比如几个已知距离的点）估计出缩放和平移，或者直接改用 `metric_depth/` 里的模型。
