---
title: "DINOv3 一次训练迭代的数据流（代码解读）"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv3"]
topics: ["视觉任务"]
weight: 1
tags: ["DINOv3", "自监督", "ViT"]
summary: "代码：augmentations.py L166-227 · collate.py L11-78"
hiddenInHomeList: true
paper:
  title: "DINOv3"
  arxiv: "2508.10104"
  code: "https://github.com/facebookresearch/dinov3"
  venue: "2025"
---

> 基于官方仓库 [facebookresearch/dinov3](https://github.com/facebookresearch/dinov3) commit `6876159`。所有代码链接都指向这个版本。
> 主要文件：`dinov3/train/train.py`、`dinov3/train/ssl_meta_arch.py`、`dinov3/loss/gram_loss.py`，以及 `dinov3/configs/train/` 下两份 ViT-7B 配置。

> [!tip] Insight
> - 一次迭代里有**三个**网络：student（被梯度训练）、EMA teacher（student 的指数滑动平均）、Gram teacher（冻结快照，只在 Gram 阶段出现）。只有 student 走 `backward()`。
> - DINO、iBOT、KoLeo、Gram 四个损失共用 student 的**同一次**前向。global crop 和 local crop 以 list 形式一起送进 backbone，没有为每个损失单独跑一遍。

---

## 1. 多裁剪增强与 collate（在 DataLoader 的 worker 里完成）

代码：[augmentations.py L166-227](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/data/augmentations.py#L166-L227) · [collate.py L11-78](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/data/collate.py#L11-L78)

```
                          ┌───────────────┐
                          │  原始图像     │
                          └──────┬────────┘
           ┌─────────────────────┼────────────────────────────┐
           ▼                     ▼                            ▼
 ┌──────────────────┐   ┌──────────────────┐        ┌───────────────────┐
 │ 几何裁剪  #1     │   │ 几何裁剪  #2     │        │ 8 × 局部几何裁剪  │
 │ scale 0.32~1.0   │   │ scale 0.32~1.0   │        │ scale 0.05~0.32   │
 │ (im1_base)       │   │ (im2_base)       │        │                   │
 └──┬───────────┬───┘   └──┬───────────┬───┘        └─────────┬─────────┘
    │           │          │           │                      │
    ▼           ▼          ▼           ▼                      ▼
 ┌─────────┐ ┌──────────┐ ┌─────────┐ ┌──────────┐    ┌──────────────────┐
 │颜色抖动 │ │resize 512│ │颜色抖动 │ │resize 512│    │颜色抖动+模糊等   │
 │模糊/曝光│ │不加扰动  │ │模糊/曝光│ │不加扰动  │    │→ 112×112         │
 │→256×256 │ │(仅Gram)  │ │→256×256 │ │(仅Gram)  │    └────────┬─────────┘
 └───┬─────┘ └────┬─────┘ └───┬─────┘ └────┬─────┘             │
     └──────┬─────┼───────────┘            │                   │
            ▼     └──────────┬─────────────┘                   ▼
 collated_global_crops       ▼                       collated_local_crops
 [2·B,3,256,256]    collated_gram_teacher_crops      [8·B,3,112,112]
            │       [2·B,3,512,512]
            ▼
 ┌─────────────────────────────────────────────────┐
 │ collate:  在 2·B 张 global crop  中随机挑一半   │
 │ (mask_sample_probability=0.5)，每张按           │
 │ 0.1~0.5  的比例做 block mask                    │
 │ → collated_masks  [2B,256] / mask_indices_list  │
 │   / masks_weight  (=1/该图被 mask  的 patch 数) │
 └─────────────────────────────────────────────────┘
```

- Gram crop 只在 `gram_teacher_crops_size` 不为空时才生成。它和 global crop 共用**同一个几何裁剪**（`im1_base`/`im2_base`），只是分辨率是 512，且 `gram_teacher_no_distortions=true` 时不做颜色扰动（[augmentations.py L193-201](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/data/augmentations.py#L193-L201)）。
- 增强代码另外产出了 `global_crops_teacher`，但 collate 没有用它。teacher 和 student 看到的 global crop 是同一个张量。

---

## 2. 单次迭代前向：三个网络 → 四个损失

入口：[`SSLMetaArch.forward_backward`（ssl_meta_arch.py L355-429）](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L355-L429)。B = 每 GPU 的 batch（配置里是 16），P = 256（256px / patch16 = 16×16）。

```
 global_crops [2,B,3,256²]       local_crops [8,B,3,112²]     gram_crops [2,B,3,512²]
   │            │                       │                            │
   │            └───────────┬───────────┘                            │
   ▼                        ▼                                        ▼
┌───────────────────┐ ┌──────────────────────────────┐ ┌──────────────────────────────┐
│ EMA Teacher       │ │ Student（唯一参与 backward） │ │ Gram Teacher (冻结)          │
│ @torch.no_grad    │ │ backbone([global, local],    │ │ no_grad, 仅 backbone         │
│ 输入不加 mask     │ │   masks=[masks, None])       │ │ 输出 1024 个 patch (32×32)   │
│ L431-474          │ │ global 的被 mask 位置        │ │ → bicubic 下采样到 16×16     │
│                   │ │ 换成 mask_token  L530-582    │ │ L476-528                     │
└──┬──────┬──────┬──┘ └──┬────────┬─────────┬────────┘ └────────────┬─────────────────┘
   │      │      │        │        │         │                       │
   │      │      │   g/l CLS   被mask的    global patch               │
   │      │      │   (pre-head) global      pre-head [2B,256,D]       │
   │      │      │        │     patch           │                     │
   │      │      │        ▼        ▼            │                     │
   │      │      │   dino_head  ibot_head       │                     │
   │      │      │   [10B,K]    [n_mask,K']     │                     │
   ▼      ▼      ▼        │        │            │                     │
 dino_  ibot_  patch      │        │            │                     │
 head   head   pre-head   │        │            │                     │
 (CLS)  (仅学生   │        │        │            │                     │
   │   被mask的   │        │        │            │                     │
   │   位置)     │        │        │            │                     │
   ▼      ▼     │        │        │            │                     │
 Sinkhorn-Knopp │        │        │            │                     │
 (teacher_temp) │        │        │            │                     │
   │      │     │        │        │            │                     │
   ▼      ▼     ▼        ▼        ▼            ▼                     ▼
┌──────────────────────────────────────────────────────────────────────────────┐
│ compute_losses  L584-684                                                     │
│                                                                              │
│ ① DINO-local : CE( student 8 个 local CLS , teacher 2 个 global CLS )  16 对 │
│ ② DINO-global: CE( student 2 个 global CLS, teacher 2 个 global CLS )        │
│                 ignore_diagonal → 只保留交叉的 2 对                          │
│ ③ KoLeo      : student global CLS(pre-head) 在 batch 内的最近邻熵            │
│ ④ iBOT       : CE( student 被mask patch , teacher 同位置 patch )             │
│                 每张图按 1/n_masked 加权                                     │
│ ⑤ Gram       : MSE( Gram(student patch) , Gram(gram-teacher patch) )         │
│                                                                              │
│ total = w_dino·(2/18)·②  + w_dino·(16/18)·local_w(it)·①                      │
│       + 0.1·2·③  + w_ibot·④  + gram_w(it)·⑤                                  │
└──────────────────────────────────┬───────────────────────────────────────────┘
                                   ▼
                        loss.backward()（只有 student 有梯度）
```

| 损失 | 计算位置 | 输入 | 实现 |
|---|---|---|---|
| DINO local | [L610-624](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L610-L624) | student local CLS logits ↔ teacher global CLS 的 SK 分布 | `dino_clstoken_loss.py` 的 `forward`，einsum 对所有 (s,t) 对求交叉熵，student_temp=0.1 |
| DINO global | [L626-633](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L626-L633) | student global ↔ teacher global，去掉 s==t 的对角项 | 同上，`diagonal_scatter` 把对角置零 |
| KoLeo | [L635-638](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L635-L638) | student global CLS（**过 head 之前**），两个 crop 各算一次再取平均 | `koleo_loss.py`：L2 归一化 → 最近邻 → $-\log d_{nn}$ |
| iBOT | [L640-649](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L640-L649) | 只取被 mask 的 patch：student 侧是 mask_token 位置的输出，teacher 侧是未 mask 时同一位置的输出 | `ibot_patch_loss.py` 的 `forward_masked` |
| Gram | [L651-666](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L651-L666) | student global patch（pre-head）↔ Gram teacher patch | [gram_loss.py L34-84](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/loss/gram_loss.py#L34-L84) |

Gram loss 在配置为 `normalized=true, img_level=true` 时，按每张图计算：

$$\mathcal{L}_{\text{Gram}} = \big\| \hat X_S \hat X_S^\top - \hat X_G \hat X_G^\top \big\|_F^2 \,/\, (P^2 \cdot 2B)$$

$\hat X$ 是 L2 归一化后的 patch 特征 $[P, D]$，所以 Gram 矩阵就是 $256\times256$ 的 patch 两两余弦相似度。它约束的是 patch 之间的**相对相似结构**，不要求特征值本身与 Gram teacher 相同。（Gram 的通俗解释和数字例子见 [DINOv3 论文详解（按章节，面向初学者）](/posts/dinov3-06/) 第 4 节。）

> [!tip] Insight
> - **Gram 的 student 特征来自带 mask 的前向**：`tokens_used: all` 时，被 mask 的 patch（输入已换成 mask_token）也参与 Gram 匹配（[L512-520](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L512-L520)）。这条损失没有单独再跑一次干净的前向。
> - **用高分辨率换取更干净的目标**：Gram teacher 看 512px 输入（1024 个 patch），再 bicubic 下采样到 16×16 与 student 对齐（[L493-510](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L493-L510)）。
> - teacher 侧的居中用的是 Sinkhorn-Knopp（构造函数里 `assert cfg.train.centering == "sinkhorn_knopp"`），`DINOLoss.center` 这个 buffer 在这条路径上实际没有用到。

---

## 3. 教师和学生如何更新（train.py 主循环）

代码：[train.py L454-577](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/train.py#L454-L577)

```
            ┌──────────────────────────────┐
            │ 取 batch, it = iteration     │
            └─────────────┬────────────────┘
                          ▼
            ┌──────────────────────────────┐   是   ┌───────────────────────────┐
            │ it == gram_it_load_ema_      │───────▶│ gram_load_ema_teacher()   │
            │ teacher ?  (L471)            │        │ EMA teacher → Gram teacher│
            └─────────────┬────────────────┘        └────────────┬──────────────┘
                       否 │◀────────────────────────────────────┘
                          ▼
            ┌──────────────────────────────┐
            │ 查表: lr / wd / mom /        │
            │ teacher_temp / last_layer_lr │
            │ apply_optim_scheduler        │
            └─────────────┬────────────────┘
                          ▼
            ┌──────────────────────────────┐
            │ zero_grad → forward_backward │    (上一节整张图)
            └─────────────┬────────────────┘
                          ▼
            ┌──────────────────────────────┐
            │ 按子模块 clip_grad_norm (30) │    backbone / dino_head / ibot_head  分别裁剪
            └─────────────┬────────────────┘
                          ▼
            ┌──────────────────────────────┐
            │ all_gather loss, 查 NaN      │──连续 >2 次 NaN──▶ RuntimeError
            └─────────────┬────────────────┘
                          ▼
            ┌──────────────────────────────┐
            │ optimizer.step()  ← Student  │    AdamW，逐层 lr 衰减 0.98
            └─────────────┬────────────────┘
                          ▼
            ┌──────────────────────────────┐
            │ update_ema(mom)  ← Teacher   │  θ_t ← mom·θ_t + (1-mom)·θ_s
            │ (backbone+dino_head+ibot)    │  用 _foreach 批量算子
            └─────────────┬────────────────┘
                          ▼
            ┌──────────────────────────────┐   是   ┌───────────────────────────┐
            │ rep_update 且 (it+1)≥first   │───────▶│ update_gram(m=0)          │
            │ 且 (it+1)%freq==0            │        │ Gram ← EMA teacher 硬拷贝 │
            │ 且 次数 < max_updates ?      │        │ num_gram_updates += 1     │
            └─────────────┬────────────────┘        └────────────┬──────────────┘
                       否 │◀────────────────────────────────────┘
                          ▼
            ┌──────────────────────────────┐
            │ 记录指标 / eval / checkpoint │
            └──────────────────────────────┘
```

- **Student**：唯一被梯度更新的网络，由 `optimizer.step()` 更新。参数组只从 `self.student` 收集（[L781-786](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L781-L786)）。
- **EMA teacher**：step 之后紧接着做 EMA 更新（[L713-726](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L713-L726)）。它从构造起就 `requires_grad_(False)`，并固定处于 `eval()` 模式。
- **Gram teacher**：在 `init_weights` 中从 `gram.ckpt` 加载，跳过两个 head（[L308-327](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L308-L327)）。之后只会被整体覆盖，有两种方式：(a) 在 `it_load_ema_teacher` 那一步从 EMA teacher 加载；(b) `rep_update` 打开时每 `update_frequency` 步用 `update_gram(m=0)` 硬拷贝（[L728-745](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/ssl_meta_arch.py#L728-L745)）。它从不做 EMA，也从不接收梯度。

---

## 4. `pretrain.yaml` 与 `gram_anchor.yaml` 的关键差异

两份配置的 diff 只有下面这些项，其余（模型结构、head 维度、iBOT 比例、teacher_temp、crop 尺寸等）完全一致。

| 配置项 | pretrain | gram_anchor | 作用 |
|---|---|---|---|
| `gram.use_loss` | false | **true** | 打开 Gram teacher 和 Gram loss |
| `gram.ckpt` | – | `ignore`（占位） | 必须在命令行覆盖为上一阶段的 teacher 路径（README：`gram.ckpt=<PATH/TO/GRAM_TEACHER_FROM_PREVIOUS_STEP>`） |
| `gram.loss_weight_schedule` | – | 0 → 0（1000 ep）→ cosine 1 ep → **2.0** 常数 | 前 100 万步 Gram 权重为 0，之后 1000 步内升到 2.0 |
| `gram.rep_update / update_frequency / it_first_update / max_updates` | – | true / 10000 / 1,010,000 / 3 | Gram teacher 在 (it+1) = 1.01M、1.02M、1.03M 时从 EMA teacher 刷新，共 3 次，之后不变 |
| `gram.normalized / img_level / tokens_used` | – | true / true / all | 逐图余弦 Gram，所有 patch（含被 mask 的）都参与 |
| `crops.gram_teacher_crops_size` | – | **512** | Gram teacher 用 2× 分辨率输入 |
| `crops.gram_teacher_no_distortions` | – | true | Gram crop 不做颜色扰动 |
| `dino.reweight_dino_local_loss` + schedule | 关 | 开：1 → 1（1000 ep）→ **0.5** | Gram 阶段 DINO local loss 权重减半 |
| `optim.epochs` | 1000 | **1200** | 总步数 1.0M → 1.2M（OFFICIAL_EPOCH_LENGTH=1000） |
| `schedules.lr.peak/end` | 5e-5 | **3e-5** | 按 `sqrt_wrt_1024` 缩放后，256 GPU×16 时实际为 4e-4 → 2.4e-4 |
| `schedules.momentum` | 0.994 | **0.999** | EMA teacher 变化更慢、更稳定 |
| `train.checkpointing_full` | false | **true** | 全量激活检查点，为多出的 512px Gram teacher 前向省显存 |
| `dino.koleo_distributed_loss_group_data` | – | true | `koleo_loss_distributed=false`，此项实际不起作用 |

> [!tip] Insight
> - **gram_anchor 是「续训」配置**：所有新增调度都把前 1000 epoch 设成「无变化」，Gram teacher 首次刷新定在 1.01M 步。它设计为从预训练约 100 万步的 checkpoint 接着跑，在 1.0M → 1.2M 的 20 万步里做 Gram anchoring。（读论文后已证实，见 [DINOv3 论文与代码 / 配置逐项对照](/posts/dinov3-02/)。）
> - `init_weights` 在 resume 之前就会执行并加载 `gram.ckpt`（[train.py L402-415](https://github.com/facebookresearch/dinov3/blob/6876159a11b4df116f30f667f8c9888617df0751/dinov3/train/train.py#L402-L415)）。`ignore` 这个占位值不会被跳过，`torch.load("ignore")` 会直接报错，所以 `gram.ckpt` **必须**在命令行覆盖。
> - 三个变化共同指向「保住 patch 的局部结构」：Gram 拉住 patch 相似度结构；DINO local 权重减半（为什么取 0.5，论文没有解释，属于推断）；EMA 动量升到 0.999 让 teacher 更平滑。
