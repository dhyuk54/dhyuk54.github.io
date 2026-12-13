---
title: "DINOv3 论文与代码 / 配置逐项对照"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv3"]
topics: ["视觉任务"]
weight: 2
tags: ["DINOv3", "自监督", "ViT"]
summary: "三张图连起来就是论文的逻辑： 1. Fig 5：训练越久，全局指标越好，dense 指标却在变差。 2. Fig 8：从 1M 步接着训，加入 Gram 约束后，dense 指标很快回升。 3. Fig 9：Gram teacher 要用…"
hiddenInHomeList: true
paper:
  title: "DINOv3"
  arxiv: "2508.10104"
  code: "https://github.com/facebookresearch/dinov3"
  venue: "2025"
---

> 读的是论文原文（arXiv 2508.10104）的 §3.2 训练目标与优化、§4 Gram Anchoring 全节、§5.1 高分辨率适配、附录 C 实现细节，然后与 [DINOv3 一次训练迭代的数据流（代码解读）](/posts/dinov3-01/) 中读过的代码和配置逐项核对。英文引用均为原文。

---

## 1. 论文怎么讲这件事（三张图）

![Figure 5](figures/dinov3_fig5.png)
*Figure 5：问题本身。(a) 训练到 1M 步时，CLS 与 patch 的余弦相似度普遍升高，patch 特征失去局部性；(b)(c) ImageNet 线性分类（粉）一直在涨，VOC 分割（紫）在约 200k 步后开始下降，7B 模型最后跌到了早期水平以下。[p. 10](https://www.alphaxiv.org/pdf/2508.10104?page=10)*

![Figure 8](figures/dinov3_fig8.png)
*Figure 8：Gram anchoring 的效果。阴影区是 1M 步之后加入 Gram 的续训。绿线 L_Ref 用普通分辨率的 Gram teacher，橙线 L_HRef 用 2× 分辨率。VOC、ADE20k 几乎立刻回升，ObjectNet 基本不受影响。[p. 13](https://www.alphaxiv.org/pdf/2508.10104?page=13)*

![Figure 9](figures/dinov3_fig9.png)
*Figure 9：(a) 512 输入下采样后的相似度图比直接用 256 输入更干净；(b) 消融：Gram teacher 取 100k/200k 步效果都好，取 1M 步明显变差；2× 分辨率比 1× 在 ADE 上多约 2 mIoU。[p. 14](https://www.alphaxiv.org/pdf/2508.10104?page=14)*

三张图连起来就是论文的逻辑：
1. **Fig 5**：训练越久，全局指标越好，dense 指标却在变差。
2. **Fig 8**：从 1M 步接着训，加入 Gram 约束后，dense 指标很快回升。
3. **Fig 9**：Gram teacher 要用早期的，而且要喂高分辨率输入。

作者对 Gram loss 设计意图的原话：

> "By operating on the Gram matrix rather than the feature themselves, the local features are free to move, provided the structure of similarities remains the same." — [p. 12](https://www.alphaxiv.org/pdf/2508.10104?page=12)

关于启用时机和 teacher 更新：

> "We only compute this loss on the global crops. Even though it can be applied early on during the training, for efficiency, we start only after 1M iterations. Interestingly, we observe that the late application of L_Gram still manages to "repair" very degraded local features. In order to further improve performance, we update the Gram teacher every 10k iterations at which the Gram teacher becomes identical to the main EMA teacher." — [p. 12](https://www.alphaxiv.org/pdf/2508.10104?page=12)

---

## 2. 三阶段时间线：论文与配置对照

```
 迭代 0 ──── 100k ──────────────────────── 1.0M ─ 1.01M ─ 1.02M ─ 1.03M ────────── 1.2M      新 run
      │warmup│     阶段1  L_Pre（常数超参）    │  阶段2  L_HRef（Gram refinement）    │  阶段3 高分辨率适配
      │      │  pretrain.yaml                │  gram_anchor.yaml                   │  high_res_adapt.yaml
      │      │                               │   ▲       ▲       ▲                 │  Gram teacher = 阶段2 的 7B teacher
      │      │                               │   └─ Gram teacher ← EMA teacher 硬拷贝 3 次      │  不再刷新
      │      │                               │  w_Gram: 0 → 2（1k 步升满）          │  论文 10k 步 / 配置 30k 步 ⚠
```

---

## 3. 逐项核对

### ✅ 一致的部分

| 论文描述 | 代码 / 配置 |
|---|---|
| $\mathcal{L}_{Pre}=\mathcal{L}_{DINO}+\mathcal{L}_{iBOT}+0.1\,\mathcal{L}_{DKoleo}$，两个目标都用 Sinkhorn-Knopp，各有独立 head（[p. 9–10](https://www.alphaxiv.org/pdf/2508.10104?page=9)） | `ssl_meta_arch.py` L40-41 的两个 assert，以及 `koleo_loss_weight: 0.1` |
| 「dedicated layer normalization applied to the backbone outputs of the local and global crops」（[p. 9](https://www.alphaxiv.org/pdf/2508.10104?page=9)） | `untie_global_and_local_cls_norm: true` → `local_cls_norm`（[vision_transformer.py L238-242](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/models/vision_transformer.py#L238-L242)） |
| 2×256 + 8×112 multi-crop，256 GPU 总 batch 4096（[p. 10](https://www.alphaxiv.org/pdf/2508.10104?page=10)） | 每 GPU 16 张 × 256 GPU；crop 尺寸一致 |
| lr 常数 0.0004、warmup 100k、wd 0.04、逐层衰减 0.98、drop path 0.4（[p. 58](https://www.alphaxiv.org/pdf/2508.10104?page=58)） | 配置写 5e-5，经 `sqrt_wrt_1024` 放大 ×8 正好是 4e-4（[train.py L169-173](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/train.py#L169-L173)）；其余一致 |
| 50% 的 global crop 被 mask，比例在 [0.1, 0.5]（[p. 58](https://www.alphaxiv.org/pdf/2508.10104?page=58)） | `mask_sample_probability: 0.5`、`mask_ratio_min_max: [0.1, 0.5]` |
| Gram 只用 global crop，1M 步后开始，$w_{Gram}=2$，每 10k 步刷新、最多 3 次（[p. 12](https://www.alphaxiv.org/pdf/2508.10104?page=12)、[p. 58](https://www.alphaxiv.org/pdf/2508.10104?page=58)） | gram_anchor.yaml 的 0→2 调度、`update_frequency: 10000`、`max_updates: 3` |
| Gram teacher 输入 2× 分辨率，再 bicubic 下采样（[p. 13](https://www.alphaxiv.org/pdf/2508.10104?page=13)） | `gram_teacher_crops_size: 512` + [ssl_meta_arch.py L493-510](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L493-L510) |
| 高分辨率阶段 5 组 (global, local, Gram) 尺寸与采样概率（[p. 58](https://www.alphaxiv.org/pdf/2508.10104?page=58)） | high_res_adapt.yaml 的 5 组列表与 `global_local_crop_pairs_ratios` **完全相同** |
| 高分辨率阶段「using the 7B teacher as Gram teacher」（[p. 15](https://www.alphaxiv.org/pdf/2508.10104?page=15)） | `rep_update: false`，`gram.ckpt` 指向阶段 2 的 teacher（README） |

### ⚠️ 对不上或论文没写的部分

1. **EMA 动量**：附录 C 写「an EMA factor of 0.999 for the teacher」（[p. 58](https://www.alphaxiv.org/pdf/2508.10104?page=58)），但 `pretrain.yaml` 是 **0.994**，只有 gram_anchor 和 high_res 是 0.999。0.994 正是 DINOv2 的取值（见 [DINOv3 与 DINOv2 的区别](/posts/dinov3-03/)），推断是沿用了 v2 的设置。
2. **KoLeo 的作用范围**：附录原文「We apply the L_DKoleo loss to small batches of 16 class tokens of the first global crop seen by the student」。代码对**两个** global crop 各算一次再平均，然后乘 `koleo_scale = 2`（[ssl_meta_arch.py L636-638](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L636-L638)）。
   - 推断：实际贡献等于 $0.1 \times$（两个 crop 的 KoLeo 之和），约为 Eq.1 字面写法的 2 倍。
   - 「16 个一组」：前两阶段靠每 GPU batch 恰好为 16（非分布式实现）；高分辨率阶段改为分布式实现，`group_size: 16`。
3. **初始 Gram teacher 该取哪个 checkpoint**：按 Fig 9b，应取预训练约 100k–200k 步的 teacher，而不是 1M 步的最终 teacher。README 只写了 `<PATH/TO/GRAM_TEACHER_FROM_PREVIOUS_STEP>`，容易用错。
4. **高分辨率阶段时长**：论文「train the model for 10k additional iterations」（[p. 15](https://www.alphaxiv.org/pdf/2508.10104?page=15)），配置 `epochs: 30` × 1000 = **30k 步**，只有 lr 的 cosine 段是 10k。
5. **论文没给的数值**：Eq.3 的 $w_D$、$w_{DK}$；配置中阶段 2 的 DINO **local** 权重降到 0.5、lr 从 4e-4 降到 2.4e-4；高分辨率阶段 $w_{Gram}=1.5$；Gram crop 不做颜色扰动。这些论文中都没找到。
6. **Gram loss 的尺度**：Eq.2 是 Frobenius 范数平方，代码用 `MSELoss`（对 $P^2$ 个元素和所有图取平均，[gram_loss.py L84](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/loss/gram_loss.py#L84)）。只差常数因子，但 $w_{Gram}=2$ 是相对于「取平均」版本而言的。

---

## 4. 读论文前的推断，哪些被证实了

| 读论文前的说法 | 读完后 |
|---|---|
| gram_anchor 是从约 1M 步续训 | **已证实**：「we start only after 1M iterations」，Fig 8 也明确是 continuing the original training |
| 高分辨率 Gram 目标、dense 特征随训练退化 | **已证实**（§4.3、§4.1 / Fig 5） |
| DINO local 权重减半是为了减弱全局目标对 patch 的影响 | **仍是推断**。论文只说「the balance is unstable, with global representation dominating as training progresses」（[p. 12](https://www.alphaxiv.org/pdf/2508.10104?page=12)） |

> [!tip] Insight
> - 加入 Gram 后，**iBOT loss 下降明显变快，DINO loss 几乎不变**（§4.2 / Fig 7）。作者认为「the Gram and iBOT objectives impact the features in a similar way」：Gram 是在帮 patch 级目标稳住，而不是和全局目标抢梯度。
> - Gram teacher 只在开头取早期快照，之后 3 次刷新取的都是**当前** EMA teacher。真正起「早期锚」作用的只有前 10k 步，之后的锚点是已经被 Gram 修复过的 teacher。论文对这个设计的直接证据只有 Fig 8 中 ADE20k 在刷新后的上升。
