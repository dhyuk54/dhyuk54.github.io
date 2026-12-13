---
title: "真实标注的问题与合成数据"
date: 2026-12-13T12:45:37+09:00
draft: false
categories: [论文笔记]
series: ["DepthAnythingV2"]
weight: 2
topics: ["视觉任务"]
tags: ["DepthAnythingV2", "深度估计", "自监督"]
summary: "近几年的趋势是堆更多真实标注图：V1 用了 150 万，Metric3D V2 用了 1600 万。作者反问：这么多真实标注真的有用吗？（p. 3）"
hiddenInHomeList: true
paper:
  title: "Depth Anything V2"
  arxiv: "2406.09414"
  code: "https://github.com/DepthAnything/Depth-Anything-V2"
  venue: "NeurIPS 2024"
---

> 对应论文第 2、3 节与附录 B.2、B.6、B.9。上一篇：[Depth Anything V2 概览：用合成数据换掉真实标注](/posts/depth-anything-v2-01/)。

---

## 1. 真实标注的两个缺陷

近几年的趋势是堆更多真实标注图：V1 用了 150 万，Metric3D V2 用了 1600 万。作者反问：**这么多真实标注真的有用吗？**（[p. 3](https://www.alphaxiv.org/pdf/2406.09414?page=3)）

真实深度标签来自传感器、双目匹配或 SfM 重建，每种方式都有固有缺陷：

| 采集方式 | 典型错误 | 论文例子（Figure 3） |
|---|---|---|
| 深度传感器 | 透明物体测不到真实深度 | NYU-D 里的玻璃 |
| 双目匹配 | 无纹理、重复纹理区域匹配错 | HRWSI 里的重复图案 |
| SfM 多视图重建 | 动态物体、离群点 | MegaDepth 里移动的人 |

所以缺陷有两类：

1. **标签噪声**：上面这些错误直接写进了“真值”。
2. **细节缺失**：树叶、椅子腿、细孔这类结构，标签本身就是糊的。

模型会**忠实地学会这些错误**。例如在透明表面挑战赛上，MiDaS 只有 25.9%，V1 只有 53.5%（[p. 4](https://www.alphaxiv.org/pdf/2406.09414?page=4)）。

![Figure 4：真实标注 vs 合成标注](figures/dav2_figure4.png)

*Figure 4. (a) 真实数据的深度标签（HRWSI、DIML）：树和椅子都很粗糙，黑色是无效区域。(b) 合成数据（Hypersim、vKITTI）：连金属网格和每片树叶都有准确深度。(c) 同一张图，用真实标注训练的模型（中）把树冠糊成一团，用合成数据训练的模型（右）画出了每根树枝。[p. 4](https://www.alphaxiv.org/pdf/2406.09414?page=4)*

---

## 2. 合成数据的优点

合成图的深度由渲染引擎直接算出，是**真正的真值**（[p. 4](https://www.alphaxiv.org/pdf/2406.09414?page=4)）：

- 所有细节（边界、细孔、小物体）都标得对；
- 透明物体和反光表面也有正确深度，比如 Figure 4b 里桌上的花瓶；
- 可以从图形引擎批量生成，没有隐私和伦理问题。

V2 用了 5 个合成数据集，共 59.5 万张（Table 7，[p. 12](https://www.alphaxiv.org/pdf/2406.09414?page=12)）：

| 数据集 | 室内 | 室外 | 张数 | 附录 B.2 发现的作用 |
|---|---|---|---|---|
| BlendedMVS | ✓ | ✓ | 115K | 对**俯视视角**很关键 |
| Hypersim | ✓ | | 60K | 泛化贡献最大之一 |
| IRS | ✓ | | 103K | 泛化贡献最大之一 |
| TartanAir | ✓ | ✓ | 306K | — |
| VKITTI 2 | | ✓ | 20K | 指标差，但树叶多，**对锐利度帮助大** |

> [!tip] Insight
> 两个纯室内数据集（Hypersim、IRS）对整体泛化贡献最大，而指标最差的 VKITTI 2 反而提升了边缘锐利度（[p. 12](https://www.alphaxiv.org/pdf/2406.09414?page=12)）。**单个数据集的分数不能代表它在混合训练里的价值。**

---

## 3. 合成数据的两个局限

既然合成数据这么好，为什么大家还在用真实图？（[p. 4](https://www.alphaxiv.org/pdf/2406.09414?page=4)）

```
合成图的问题
├── 局限 1：分布偏移
│     颜色太“干净”、布局太“规整”，一眼就能看出是渲染的
│     → 模型从合成图迁移到真实图很难
└── 局限 2：场景覆盖窄
      只能从预设场景（客厅、街道）里反复采样
      → 没见过“拥挤人群”“天空云朵”这类场景
```

---

## 4. 预实验：只有最大的 DINOv2 能扛住

作者只用合成图训练，比较了不同编码器从合成图迁移到真实图的效果（Figure 5，[p. 5](https://www.alphaxiv.org/pdf/2406.09414?page=5)；定量见 Table 13，[p. 14](https://www.alphaxiv.org/pdf/2406.09414?page=14)）：

| 编码器（只用合成图训练） | KITTI AbsRel ↓ | NYU-D AbsRel ↓ |
|---|---|---|
| SynCLR-L | 0.278 | 0.344 |
| BEiT-L | 0.149 | 0.068 |
| SAM-L | 0.104 | 0.186 |
| DINOv2-L | 0.081 | 0.048 |
| **DINOv2-G** | **0.075** | **0.044** |
| DINOv2-G + registers | 0.084 | 0.061 |

两个发现：

1. **只有 DINOv2-G 的结果令人满意**，其他编码器和更小的 DINOv2 都泛化得很差。
2. **带 registers 的 DINOv2-G 反而更差**（[p. 14](https://www.alphaxiv.org/pdf/2406.09414?page=14)），所以 V2 用的是原版 DINOv2。（registers 的背景见 [DINOv2 概览](/posts/dinov2-01/)）

但只用 DINOv2-G 还不够（Figure 6，[p. 5](https://www.alphaxiv.org/pdf/2406.09414?page=5)）：

- 合成数据里没见过的东西仍然会错：天空被判成近处，人头和身体的深度不一致；
- 1.3B 参数的模型太大，大多数应用跑不动。V1 用得最多的反而是最小的模型，因为它能实时运行。

---

## 5. 为什么不把真实图和合成图混在一起训练？

这是最直接的想法，作者也试了（附录 B.9，[p. 15](https://www.alphaxiv.org/pdf/2406.09414?page=15)）：把 V1 中效果最好的真实数据集 HRWSI 加进合成数据，**哪怕只占 5%，粗糙的标签也会严重破坏细节预测**（Figure 12）。

所以教师模型必须**只用合成图**训练。那泛化问题怎么办？答案在下一篇：[三步训练流程与损失函数](/posts/depth-anything-v2-03/)。

> [!tip] Insight
> “5% 的坏数据就能毁掉细节”这个结果很反直觉。我的推测（论文没有解释）：细节本身只占图像很小一部分像素，模型对细节的学习信号本来就弱，粗糙标签会直接把边缘往“平滑”方向拉。
> 另一个相关结果：V2 的学生阶段**连合成图也不用了**，只用伪标签图。论文给出的依据是 Table 5，去掉合成图后 ViT-S/B 反而略好（[p. 9](https://www.alphaxiv.org/pdf/2406.09414?page=9)）。
