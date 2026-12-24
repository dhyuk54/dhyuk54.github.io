---
title: "第 5、6 名方案精读：密度头、实验日志和没选中的提交"
date: 2026-12-24T09:00:00+09:00
draft: false
categories: [概念笔记]
series: ["CSIRO Image2Biomass"]
weight: 8
topics: ["Kaggle"]
tags: ["Kaggle", "DINOv3", "密度估计", "LoRA", "实验管理"]
summary: "第 5 名用一层 1×1 卷积给每个小块估重量，再全部相加；从公开的实验记录里，能查到 public 从 0.63 到 0.75 的每一步。第 6 名最后一天换成 ViT-7B，private 是 0.658；没选的那份简单模型有 0.69。"
hiddenInHomeList: true
---

两位作者都是一个人参赛，代码几乎都由编程智能体写成，仓库也都公开了。

| 名次 | 作者 | public | private | 提交次数 | 公开了什么 |
|---|---|---|---|---|---|
| 第 5 | chiman3se | 0.75859（第 35） | 0.66172 | 220 | [帖子](https://www.kaggle.com/competitions/csiro-biomass/writeups/5th-place-solution)、[代码和实验日志](https://github.com/Chihiro-n/csiro-biomass-agentic-solution)、[日文文章](https://zenn.dev/chiman/articles/b233cc808d6af3)、[演讲稿](https://speakerdeck.com/chihironakayama/cao-konhezhen-rifan-ri) |
| 第 6 | linkinpony | 0.78071（第 8） | 0.65807 | 386 | [帖子](https://www.kaggle.com/competitions/csiro-biomass/discussion/671654)、[代码和长文](https://github.com/LinkinPony/CSIRO)、[推理 notebook](https://www.kaggle.com/code/linkinpony/dinov3-regressor) |

难得的是他们把过程也公开了。第 5 名留下了整本实验日志，失败的也在里面；第 6 名写了一段赛后反思，讲自己怎么选错了提交。所以这篇除了讲模型，还会讲这些决定是怎么做出来的。

## TL;DR

- **第 5 名的模型**：半张图进 DINOv3，每个 patch 过一层 1×1 卷积，变成 5 个非负的克数，全部加起来就是预测。头只有 6,405 个参数。
- **第 5 名的训练**：标签跟着图片一起对半分。先冻住主干训 5 轮，再从靠近输出的一端逐层放开，最多放开一半。
- **第 5 名的记录**：把日志、分析报告和配置注释连起来，public 从 0.63 到 0.75 的每一步都查得到。还有一批「CV 涨、public 跌」的实验，和几条后来被作者自己推翻的结论。
- **第 6 名的模型**：冻住 ViT-7B，只加 LoRA，把 patch 特征拼回一张图，做成特征金字塔，六个损失一起训。
- **第 6 名的教训**：没选的两份提交，private 是 0.67 和 0.69，都比选中的 0.658 高。

## 1. 第 5 名：每个小块估一份重量，全部加起来

### 1.1 想法

**一句话直觉**：想知道一片草有多重，把它剪成小方格，每格称一下，再加起来。

作者一直假设草的重量由面积、高度和密度决定，但是没想好怎么放进模型。转机是把 DINOv3 的 patch 特征用 PCA 画出来看了一眼：没有微调过的模型，已经能把绿草、三叶草、泥土和一部分枯草分开。（作者注明，图是特意挑的，不是每张都分得这么清楚。）既然每个 patch 都知道自己是什么，只拿 CLS 去回归就太浪费了。

**数字例子**（数字是假设的）：半张图分成 4 块，每块的数是「这一块里有几克三叶草」：

```
┌──────┬──────┐
│  0   │  8   │
├──────┼──────┤      半张图 = 0 + 8 + 4 + 0 = 12 g
│  4   │  0   │
└──────┴──────┘
```

[第 2 名](/posts/csiro-biomass-07/)也这么想，只是每块的数代表「整张输入都长成这样会有多重」，所以最后取平均。两种写法只差一个常数，也就是块数。

### 1.2 结构

```
┌───────────────────┐     ┌───────────────┐     ┌───────────────────────┐
│ 半张图 1000×1000  │────▶│ DINOv3        │────▶│ 42×42 个 patch 特征   │
│ 缩到 672×672      │     │ ViT-H+ 或 L   │     │ 每个 1280 维          │
└───────────────────┘     └───────────────┘     └───────────┬───────────┘
                                                            ▼
┌───────────────────┐     ┌───────────────┐     ┌───────────────────────┐
│ 半张图的 5 个克数 │◀────│ 1,764 块      │◀────│ 1×1 卷积 1280 → 5     │
│ 左右两半再相加    │     │ 全部加起来    │     │ Softplus 保证不为负   │
└───────────────────┘     └───────────────┘     └───────────────────────┘
```

全部可训练的头就是那一层 1×1 卷积，作者叫它密度头：1280 × 5 + 5 = 6,405 个参数。换成 ViT-L，特征是 1024 维，只剩 5,125 个。

这个头不好训。作者试过 3×3 卷积，想让相邻的 patch 互相参考，损失变成 NaN，调学习率也救不回来。换成 1×1 以后，前 5–8 轮还得盯着验证分，不收敛就手动停掉重来。

原因可能就在初始输出太大（推断）。Softplus(0) 约等于 0.69，1,764 块加起来约 1,220 g，而半张图的 Total 平均只有 23 g，另外四项更小，一开始至少差了 50 倍。作者其实知道这件事：[说明文件](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP113/README.md?plain=1#L128-L143)把它列为已知问题，建议把偏置设成 −5；[代码](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP113/train.py#L1046-L1061)里另外两种头也改成了 −4。最终用的 [1×1 头](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP113/train.py#L1062-L1068)却还是 0，训不起来的 [3×3 头](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP113/train.py#L1015-L1022)也是 0。所以 3×3 失败更像是没训起来，不能说明相邻的块没有用（推断）。分辨率越高，块数越多，这个问题越严重。

### 1.3 标签也对半分

很多公开 notebook 把图切成左右两半，两份特征拼起来，再过一个头。第 5 名直接把半张图当成独立的样本，标签除以 2，357 张图就变成了 714 个样本。作者说在 DINOv3、EVA02-CLIP、SigLIP 上都稳定好过拼接。日志里查得到的对照只有 SigLIP 上的一次，结论没有这么整齐：拼接的 CV 是 0.741，半图半标签是 0.772；public 都显示 0.66，不过都加 TTA 时，拼接在作者自己的提交里排第 2，同样设置的半图半标签排第 4（排第 1 的也是半图半标签，主干放开到 70%，日志没写这一次加没加 TTA，见 [L453](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L453-L467)），日志当时写的是拼接泛化更好（[EXP024](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L893-L930)）。

这样做等于假设草在左右两边一样多，显然不总是对的。作者也想修正：用上一版模型的预测去估计左右各占几成，再按这个比例分标签。结果 CV 从 0.759 涨到 0.77，public 从 0.69 掉到 0.63（[EXP077](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3463-L3482)）。最后还是老老实实除以 2。

### 1.4 训练：从靠近输出的一端逐层放开

作者的理由是，DINOv3 的预训练权重太好，一上来就全部微调会把它毁掉。以 24 层的 ViT-L 为例：

```
                 第 1–5 轮    第 6 轮    每隔 3–4 轮    第 40 轮
               ┌───────────┬───────────┬─────────────┬───────────┐
第 23–24 层    │   冻结    │   放开    │    放开     │   放开    │  ← 靠近输出
第 13–22 层    │   冻结    │   冻结    │ 多放开一层  │   放开    │
第  1–12 层    │   冻结    │   冻结    │    冻结     │   冻结    │  ← 靠近输入
               ├───────────┼───────────┼─────────────┼───────────┤
主干的学习率   │     0     │   1e-5    │  慢慢升高   │   3e-5    │
头的学习率     │   0.003   │   0.003   │    0.003    │   0.003   │
               └───────────┴───────────┴─────────────┴───────────┘
```

- **为什么学习率往上走。** 常见的调度器是先预热再下降。后放开的层刚能动，学习率已经很小了，学不到东西，所以作者反过来，让它从 1e-5 升到 3e-5。升和不升有一次对照，在第 2.1 节的表里。
- **每放开一层，优化器就重建一次。** 方案帖没提，[代码](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP113/train.py#L2283-L2314)里是这样：Adam 攒下的动量会清零，主干的学习率也只在这时更新，实际是一级一级跳上去的。
- **五个目标都预测，再加一致性损失。** 主损失是按比赛权重加权的 SmoothL1，另外加 0.1 倍的惩罚，要求 GDM ≈ Green + Clover、Total ≈ Dead + GDM。作者本来以为只预测三个更省事，后来觉得绿草和三叶草之间有标注噪声，五个都预测反而能起到正则的作用。

增强的做法和几个关键幅度放在[第 3 篇](/posts/csiro-biomass-03/)，完整参数见[方案帖](https://www.kaggle.com/competitions/csiro-biomass/writeups/5th-place-solution)。

### 1.5 从 0.63 到 0.75

把[实验日志](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md)、[分析报告](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/outputs/CV_LB/STATE_SEASON/STATE_SEASON_ANALYSIS_REPORT.md?plain=1#L186-L217)和[配置里的注释](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP113/config/child-exp012.yaml#L1-L11)连起来，能看到作者是怎么一步一步涨上来的。每一步基本只改一处，也基本只训了一次：

| 这一步改了什么 | CV | public |
|---|---|---|
| 冻结的 SigLIP，只训三个头（更早的基线是 0.70 / 0.61） | 0.72 | 0.63 |
| 主干逐层解冻一半 | 0.76 | 0.64 |
| 三个头换成五个头，加一致性损失 | 0.772 | 0.66 |
| 主干换成 EVA02-CLIP | 0.773 | 0.69 |
| 主干换成 DINOv3 ViT-H+ | 0.776 | 0.71 |
| 输入改成 512（CV 0.773，public 不变），再换交叉验证的切法 | 0.792 | 0.73 |
| 全局特征换成逐块求和 | **0.809** | 0.73 |
| 主干学习率的终点从 5e-5 降到 3e-5 | 0.810 | 0.74 |
| 输入从 512 加到 672 | 0.809 | **0.75** |

从「换切法」那一行起，验证集变了，CV 不能和上面的直接比。

有两处值得细看。逐块求和让 CV 涨了 0.017，public 没有动，最后的 0.02 来自学习率和输入尺寸。单看榜单，说不清这个头值多少（推断）。换主干正好相反：SigLIP 换成 EVA02-CLIP，CV 只差 0.001，public 却涨了 0.03，只看 CV 会以为两个主干没有差别。

方案帖里还有一张带 private 的表：

| 主干和读出 | CV | public | private |
|---|---|---|---|
| SigLIP | 0.75 | 0.66 | 0.55 |
| EVA02-CLIP | 0.75 | 0.69 | 0.584 |
| DINOv3，全局特征 | 0.79 | 0.73 | 0.64 |
| DINOv3，逐块求和 | **0.81** | **0.75** | **0.66** |

作者说这四行的训练流程一样。和上面的步骤对一下，第三行同时换了切法，第四行同时改了学习率和输入尺寸，不能全算在主干和读出头上。还有两处数字对不上，帖子没有解释：SigLIP 和 EVA02-CLIP 的 CV 上面是 0.772 和 0.773，这里都是 0.75；第四行的 private 是 0.66，可是下面六个单模型里，public 是 0.75 的四个 private 都是 0.65。

再看最后融合的六个模型，每个用两个随机种子各训一遍：

| 主干 | 输入 | CV | public | private |
|---|---|---|---|---|
| ViT-H+ | 672 | 0.809 | 0.75 | 0.65 |
| ViT-H+，训练时随机丢掉 10% 的小块 | 672 | 0.811 | 0.75 | 0.65 |
| ViT-H+ | 768 | 0.816 | 0.75 | 0.65 |
| ViT-H+ | 864 | 0.814 | 0.75 | 0.65 |
| ViT-L | 864 | 0.818 | 0.73 | **0.66** |
| ViT-L | 960 | 0.819 | 0.74 | 0.65 |

public 最低的那个，private 反而最高。只换种子，CV 最多能差 0.012，public 最多差 0.01（[演讲稿](https://speakerdeck.com/chihironakayama/cao-konhezhen-rifan-ri)里的统计），表里的先后大多在这个范围内。作者的思路是不去猜哪个最好，把不同大小、不同分辨率、不同种子的模型都放进来，求稳。

作者说分辨率越高分数越高，但是从 672 到 864，ViT-H+ 的 public 和 private 都没有再动。代价倒是实打实的：ViT-H+ 用 864 训完 5 折要 20 小时，显存 76 GB。所以作者先用 256 试想法，再升到 512，最后三周才上 768。

两份提交，一份选了 public 最高的，一份是 12 个模型取平均。选前一份是因为猜错了测试集：训练图全是 2015 年的，数据论文写采集从 2014 年到 2017 年，作者就猜 public 是 2016 年、private 是 2017 年。赛后一看，作者说 private 最高的其实是 CV 最高的那个模型。对照[报告](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/outputs/CV_LB/STATE_SEASON/STATE_SEASON_ANALYSIS_REPORT.md?plain=1#L192-L210)，指的应该是 ViT-L 864：换种子那次 CV 有 0.821，全表最高，public 只有 0.74（推断）。

### 1.6 没用的，和方案帖没写的

作者列出的失败尝试：翻转 TTA、每次滑动 500 像素的滑窗推理、手工改掉 WA 2015-08-21 的错标签、用元数据做辅助任务、把深度图乘到密度图上、RandomGridShuffle、加太多噪声的增强。

EMA 也在失败名单里，作者怀疑是自己写错了。第一次用的时候，每一折的验证分有 0.65 到 0.84，合起来的 OOF 却是 −0.17。[日志](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L1058-L1095)猜了几种原因，比如存错了权重、0.999 的衰减太慢、训练后期崩了，没有定论，那一版代码也没有公开。

后来的[代码注释](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP060/train.py#L5461-L5476)写明了其中一个坑：EMA 的影子权重在主干还冻着的时候就建好了，解冻以后主干在动，影子按 0.999 的衰减几乎跟不上，所以每次解冻都要把当前的权重重新拷过去。逐层解冻和 EMA 一起用时，要记得这一步。再后来又试过一次，那时学习率调低了，还加了逐层衰减，CV 从 0.7665 到 0.7695，仍然不如当时的基线 0.7758（[L3066](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3066-L3072)）。

配置文件里也有一个坑。六份最终配置都写着 `density_dropout: 0.3`，模型却没有用到它，真正的开关叫 [`true_density_dropout`](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP113/train.py#L877-L891)，配置里没有写。只看配置，会以为头上有 30% 的 dropout。

方案帖还漏了一步后处理。仓库里的[提交 notebook](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/palla-csiro-inferece.ipynb)（留下来的这一版只融合 ViT-L 864 的两个种子）最后会保留 Total 和 GDM，反过来改另外三项：Dead = Total − GDM，再把 GDM 按预测的比例分给 Green 和 Clover。权重最大的两个目标不动，加法关系也成立了。反过来做就不行：拿三种成分重新加出 Total，CV 掉了约 0.04（[L2883](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L2883)）。

## 2. 第 5 名的实验日志

[`EXP_SUMMARY.md`](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md) 有 4,041 行，每个实验记一段：改了什么、CV、LB、为什么成或不成。作者说整场比赛做了约 300 个不同的实验，训练跑了 1,515 次。

日志停在 1 月 14 日，当时最好的 LB 是 0.73，之后的部分要看方案帖和分析报告。下面的 LB 都是赛中的 public，只有两位小数，每个改动基本只训了一次。真正涨分的几步已经列在第 1.5 节，这里看没成功的。

### 2.1 两边都跌的

| 改动 | 主干 | CV | public | 出处 |
|---|---|---|---|---|
| 主干学习率不往上升，固定在 1e-5 | SigLIP | 0.772 → 0.751 | 0.66 → 0.65 | [L646](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L646-L664) |
| 一致性损失的权重 0.1 → 0.2 | EVA02-CLIP | 0.773 → 0.769 | 0.69 → **0.65** | [L1888](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L1888-L1917) |
| 枯草、三叶草的损失权重调高，Total 从 0.5 降到 0.4 | EVA02-CLIP | 0.773 → 0.762 | 0.69 → **0.63** | 同上 |
| 加大增强：裁剪放宽到 0.7，色相加到 0.2，再加噪声、压缩和模糊 | EVA02-CLIP | 0.762 → 0.732 | 0.68 → 0.66 | [L1571](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L1571-L1616) |
| Mosaic + Mixup，不做随机裁剪，色相也收窄到 ±8 | EVA02-CLIP | 0.762 → 0.729 | 0.68 → **0.64** | [L1618](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L1618-L1701) |
| 拼上 10 个手工算的颜色特征，dropout 从 0.15 加到 0.3 | SigLIP | 0.772 → 0.756 | 0.66 → 0.62 | [L961](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L961-L992) |
| 加一个认草种的辅助头 | SigLIP | 0.767 → 0.752 | 0.66 → 0.62 | [L796](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L796-L838) |

第二、三行最有参考价值。五个头加一致性损失，在 SigLIP 和 EVA02-CLIP 上都涨过，但是再加重就跌。五个目标的损失权重照抄比赛指标就好，想多照顾枯草和三叶草，反而跌得最多。

### 2.2 CV 涨了，public 没涨

| 改动 | CV | public | 出处 |
|---|---|---|---|
| 按模型估的比例分左右标签 | 0.759 → 0.77 | 0.69 → **0.63** | [L3463](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3463-L3482) |
| 用深度图的 8 个统计量回归误差，修正预测 | 0.759 → 0.809（用全部训练图拟合，偏高） | 0.69 → **0.65** | [L3571](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3571-L3587) |
| 收窄增强：裁剪不低于 0.95，色相降到 0.05；同时加重阴影，加了转置和噪声 | 0.762 → 0.769 | 0.68 → **0.64** | [L1703](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L1703-L1762) |
| 512 px → 768 px（还没有密度头） | 0.792 → 0.800 | 0.73 → 0.70 | [L3161](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3161-L3184) |
| Total 和 GDM 的损失换成 MSE | 0.776 → 0.782 | 0.71 → 0.69 | [L3060](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3060-L3067) |
| 在 OOF 上搜两个主干的融合权重 | 涨 0.019 | 0.73 → 0.71 | [L38](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L38) |
| 加一个「认是哪个州」的辅助任务（日志这一段把对照误写成 0.799） | 0.792 → 0.802 | 0.73 → 0.72 | [L3899](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3899-L3944) |
| 手工改掉错标签 | 0.808 → 0.814 | 0.75 → 0.74 | [报告 L104](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/outputs/CV_LB/STATE_SEASON/STATE_SEASON_ANALYSIS_REPORT.md?plain=1#L104-L131) |
| 三个头换成五个头，加一致性损失（SigLIP2） | 0.761 → 0.775 | 0.65 → 0.63 | [L581](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L581-L618) |
| Focal Loss，多照顾难样本 | 0.76 → 0.781 | 0.64 → 0.64 | [L484](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L484-L527) |

它们多半有个共同点：让模型更贴近训练集（推断）。改标签、加辅助任务、修正预测、调融合权重，用的全是训练集自己的信息，而测试集里有训练集没见过的时间段（[主办方的说法](https://www.kaggle.com/competitions/csiro-biomass/discussion/613724)）。

增强那一行有点意外。作者本来想让增强「更符合物理」：裁剪以后克数对不上，改色相会把绿草变成枯草，所以两样都收窄了，同时加重了阴影，又加了转置和噪声，public 反而掉了 0.04。日志的解释是，测试图的拍摄高度和相机很可能本来就不一样，这些变化正好要靠增强来模拟。上一张表里放宽也跌，默认的 0.85 和 0.15 正好在中间。不过这两次都不只改了裁剪和色相，算不上干净的对照。

那 CV 还能不能信？作者让智能体统计过。把 55 个实验放在一起，CV 和 public 的相关系数是 0.85；只看密度头那一族的 17 个，变成 −0.30，不显著（[分析报告](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/outputs/CV_LB/STATE_SEASON/STATE_SEASON_ANALYSIS_REPORT.md?plain=1#L36-L100)）。我的理解是，CV 分得出好模型和差模型，分不出好模型里谁更好。

### 2.3 换切法：七次里只涨了一次

第 1.5 节那张表里，换切法一步让 public 从 0.71 涨到 0.73，作者当时把它当成突破。可是把日志里神经网络模型只换切法的对照放在一起，是另一个样子（用 SigLIP 特征训练树模型的 EXP095 也换过切法，public 从 0.60 到 0.65，再到 0.64；日志没写别的设置变没变，这里没有算进来，见 [L3761](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3761-L3774)）：

| 换成什么切法 | 主干和输入 | CV | public | 出处 |
|---|---|---|---|---|
| 按「有没有三叶草 × 有没有枯草」分层，按「日/月 + 州」分组 | DINOv3，512 | 0.773 → 0.792 | 0.71 → **0.73** | [L3132](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3132-L3157) |
| 同上 | DINOv3，768 | 0.787 → 0.800 | 0.71 → 0.70 | [L3115](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3115-L3184) |
| 同上 | EVA02-CLIP | 0.759 → 0.783 | 0.69 → 0.67 | [L3188](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3188-L3211) |
| 用脚本重新分折，把 NSW 的图摊到每一折 | EVA02-CLIP | 0.759 → 0.769 | 0.69 → 0.66 | [文档 L28](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/docs/Idea_Research/20260105_10FOLD.md?plain=1#L28-L45) |
| 5 折改 10 折 | EVA02-CLIP | 0.759 → 0.785 | 0.69 → 0.67 | [L3014](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3014-L3027) |
| LODO 10 折（日志没解释这个缩写） | DINOv3 | 0.776 → 0.785 | 0.71 → 0.68 | [L3066](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3066-L3069) |
| 只按日期和州分组，改成再按州分层 | SigLIP，冻结 | 0.72 → 0.72 | 0.64 → 0.63 | [L2342](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L2342-L2349) |

前六行原来的切法都是按州分层、按日期分组。CV 那一列不能直接比，因为考卷换了。public 用的是同一批测试图，所以能比：这七次里只涨了一次。切法确实会影响分数，它决定了每折用哪些图训练、最后留下哪一轮的权重。但是这 0.02 里有多少是切法的功劳，有多少是运气，说不清（推断）。

作者在文章里把功劳归给「改成按月分组」，[公开的代码](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP113/train.py#L2813-L2848)却是按「日/月 + 州」分组的。训练图全部拍于 2015 年，这和原来按日期分组差别很小，真正换掉的主要是分层的依据（推断）。

### 2.4 后来被推翻的结论

| 日志里当时的结论 | 当时的证据 | 后来 |
|---|---|---|
| SigLIP 比 DINOv3 好 | 前两次试的都是 DINOv3 的 ConvNeXt 版，public 都只有 0.62（[L185](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L185-L206)、[L534](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L534-L575)） | 换成 ViT-H+，第一次提交就是 0.71 |
| CLS 比 patch 特征好 | EVA02-CLIP 上，patch 取平均的 CV 是 0.793，public 只有 0.64；用 CLS 是 0.69 | 换成 DINOv3 加逐块求和，patch 成了进金牌区的关键 |
| 512 px 最合适，768 会过拟合 | public 从 0.73 掉到 0.70 | 最后六个模型全在 672 以上 |
| ViT-L 不如 ViT-H+ | public 0.67 对 0.71，不过 ViT-L 那次还把学习率翻了倍（[L3081](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3081)） | private 最高的单模型是 ViT-L |

当时的数字没有错，错在把结论写得太宽。「patch 不好」是在 EVA02-CLIP、336 px、先把所有 patch 汇总成一个向量再预测的条件下得到的（取平均、GeM、注意力汇总都试过，public 最高 0.66），主干和读出方式一换就不成立了。

### 2.5 有三条记录，我不太信

读别人的日志，除了看结论，还要看它是和谁比的。

**第一条：修正评估函数，让 CV 和 LB 的差距缩小了 17%。** 这条被写进规则文件，标着 CRITICAL。旧写法对每个目标取 `.mean()` 再乘权重，新写法把所有数摊平以后取 `.sum()`。但是照[规则文件里贴出的两段代码](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/_CLAUDE.md?plain=1#L24-L77)推一遍，它们是同一个数：

```
新写法   R² = 1 − Σ w·(y − ŷ)²  /  Σ w·(y − ȳ)²
旧写法   分子和分母都多除了一个图片数 N，约掉以后一样
ȳ        权重加起来正好是 1，所以两种写法的加权均值也一样
```

CV 从 0.773 变成 0.759，只能是别的原因，比如重新训练带来的波动（推断）。这次差了 0.014。作者后来统计过密度头模型的波动：只换种子，CV 最多差 0.012，public 差 0.01（第 1.5 节），比这次略小，但是一个量级。日志里许多「有效」和「无效」，差的还没有这么多。

**第二条：复现自己的基线，public 掉了 0.03。** 日志把 child-exp036 记成「5 折基线复现」，CV 0.769，public 0.66，对照是 0.759 和 0.69（[L2997](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L2997-L3010)）。看上去只是重跑一遍，波动却大得吓人。可是[另一份文档](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/docs/Idea_Research/20260105_10FOLD.md?plain=1#L28-L45)写着，这一次特意换了切法，把 NSW 的图摊到了每一折，连每个州涨跌多少都有。应该是日志记错了（推断），第 2.3 节的表里按后一种说法列。日志由智能体更新，public 分数是作者手工填的，难免记错，引用之前最好再找一份文件对一遍。

**第三条：换解冻的层时，一定要清空优化器的动量。** 支持它的实验（[EXP106](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/EXP/EXP_SUMMARY.md?plain=1#L3788-L3836)）保留了动量，public 0.70，对照是 0.71。可是它的 batch、学习率和解冻的轮数也都变了，看不出是哪一处起的作用。

## 3. 让智能体写代码，作者定了哪些规矩

作者用 Claude Code 和 Codex，两份规则文件也在仓库里：[`_CLAUDE.md`](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/_CLAUDE.md) 和 [`_AGENTS.md`](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/_AGENTS.md)。文件名前面的下划线是故意加的，免得别人克隆以后，自己的智能体照着执行。

| 规矩 | 防的是什么 |
|---|---|
| 流程大改就新开一个 EXP 目录；只改参数，就加一份 child-exp 配置 | 一句话就能下指令，比如「以 EXP113 为基础，建 child-exp003，把损失换成某某」 |
| 新功能默认关闭，旧配置必须照样能跑 | 加了新东西，旧实验却复现不出来 |
| 提建议之前先读实验日志 | 反复提已经失败过的做法 |
| 每个实验都要记，失败的写明为什么停 | 过几天忘了为什么放弃 |
| 预测相关系数低于 0.85，才可以提融合 | 智能体一没主意就建议融合 |
| 犯过三次的变量名错误写进文件，每次都要检查 | 复制推理脚本时重复犯同一个错 |
| 测试图看不到，不许提「分析测试图」 | 提出根本做不到的方案 |

作者的总结是：实现和分析交给智能体，想法和判断留给人。真正涨分的改动大多是人想到的，智能体提出来又有效的只有两个，逐层解冻和一致性损失，后一个还是先喂了资料才有的。让它「想办法提高分数」，得到的总是融合、TTA、加归一化这几样；让它根据误差分析给出下一步，建议全部失败。

1 月 6 日的一份[计划](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/docs/Idea_Research/20260106_INVESTIGATION_PLAN.md?plain=1#L80-L124)可以当例子。文件没有署名，看写法应该出自智能体（推断）。它把「草高当输入」排在最前面，主干候选里有 DINOv2 和 SigLIP，没有 DINOv3，[结论](https://github.com/Chihiro-n/csiro-biomass-agentic-solution/blob/ee336ea29b08b173589597eef9e815ccf7578e24/docs/Idea_Research/20260106_INVESTIGATION_PLAN.md?plain=1#L266)还写着调切分这条路已经走到头了。接下来 public 的两次 +0.02，一次来自换成 DINOv3，一次来自换切法。前一个主意是作者从公开 notebook 里看来的，后一个来自论坛的帖子。

日志也有副作用。失败记录读得太多，智能体会变得消极，说超过 0.73 极其困难，建议收手。作者后来还是做到了 0.75。第 2.5 节的第一条是另一种副作用：错误的结论一旦写进规则文件，之后每个实验都会照着它做。

## 4. 第 6 名：冻住 ViT-7B，头做得很重

### 4.1 结构

```
┌───────────────┐     ┌─────────────────────┐     ┌─────────────────────────┐
│ 整图 960×480  │────▶│ DINOv3 ViT-7B       │────▶│ 取第 23、31、39 层      │
│ 不切          │     │ 冻结，最后 16 层    │     │ 1,800 个 patch 特征     │
│               │     │ 加 LoRA             │     │ 拼回 30×60 的图         │
└───────────────┘     └─────────────────────┘     └────────────┬────────────┘
                                                               ▼ 每层各有一个头
┌───────────────┐     ┌─────────────────────┐     ┌─────────────────────────┐
│ 三层的结果    │     │ MLP 输出            │     │ 特征金字塔：放大 2 倍、 │
│ 按可学的权重  │◀────│ 总重、三种占比      │◀────│ 原尺寸、1/2、1/4，      │
│ 合并          │     │ 草高、NDVI、州      │     │ 各取平均，拼成 2048 维  │
└───────────────┘     └─────────────────────┘     └─────────────────────────┘
```

- **标签先换成密度。** 克数除以 0.21（样方是 0.7 m × 0.3 m），再做标准化，不取对数。换成密度以后，随便裁哪一块，标签都还是整图的密度。
- **预测总重和三种占比。** 占比过 softmax，乘回总重，再加出 GDM 和 Total，加法关系天生成立。
- **合并三层时不平均占比。** 先把每一层的总重和占比换回三种成分的重量，按可学的权重平均，再重新算占比。直接平均占比会忽略各层总重不同。
- **为什么要做金字塔。** [设计文档](https://github.com/LinkinPony/CSIRO/blob/02675e6718d54d0e0c794f437a539489015320a4/docs/fpn_spatial_model_plan.md?plain=1#L13-L18)里说，原来的头让每个 patch 各算各的，再取平均，表达不了覆盖率、纹理和空间结构。道理说得通，不过换掉的那版 private 更高，第 4.5 节再说。

### 4.2 六个损失怎么摆平

总重的 MSE、占比的 MSE、按比赛权重加权的五目标 MSE 是主任务，草高、NDVI、州是辅助任务。作者用了两个现成的办法：

- **权重自动调。** [Uncertainty Weighting](https://arxiv.org/abs/1705.07115) 给每个损失配一个可学的数 s，写成 ½(e^(−s)·L + s)。噪声大的任务，s 会变大，权重自动变小；后面那个 s 防止所有权重一起缩到 0。
- **辅助任务要让路。** [PCGrad](https://arxiv.org/abs/2001.06782) 原本是两两比较所有任务，哪两个的梯度方向相反，就互相减掉冲突的那部分。作者改成只约束辅助任务：它和主任务冲突时，减掉冲突的那部分再加进去，主任务的梯度不动。只作用在头上，LoRA 用普通的梯度。

作者承认 "almost no rigorous ablation studies"，多数决定看的是 public 涨没涨。辅助任务和外部数据花了很多力气，也说不清有没有用。最终配置里，外部数据全部是关的。

### 4.3 混 token，不混图片

Mixup 混的是主干输出的 patch token，λ 从 Beta(3.9, 3.9) 里抽，大多接近对半混，触发概率是 96%。不过最终配置的 batch size 是 2，随机配对有一半机会配到自己，真正和另一张图混到一起的大约只有一半。

混标签的顺序有讲究。先把两张图各成分的重量混好，再用混好的重量重新算占比。直接混占比会出错：一张 100 g 全是绿草，一张 10 g 全是三叶草，对半混以后是 50 g 绿草加 5 g 三叶草，绿草占 91%，不是 50%。

另外还有 10% 的训练图完全不做增强，让模型也见到和测试时一样干净的输入。

### 4.4 按把握大小给模型分权重

最后融合 4 个模型。每张图上，每个模型的头打开 dropout 预测 64 次，看结果散得多不多，越稳的权重越大。主干冻着，特征算一次就够，64 次只跑头，很便宜。没有和普通平均的对照。

### 4.5 最好的两份没有选

下面按作者的[赛后反思](https://github.com/LinkinPony/CSIRO/blob/02675e6718d54d0e0c794f437a539489015320a4/docs/dinov3_scalar_regression_writeup_draft.md?plain=1#L709-L713)和[论坛评论](https://www.kaggle.com/competitions/csiro-biomass/discussion/670642)整理：

```
早期                 每个 patch 过同一个 MLP 估密度，再取平均
                     第一个到 public 0.76，没有做严格的 k 折，没看出它好
   │
   ▼
中间近两个月         一直是 public 第 1，后来没有再超过自己
   │                 头换成金字塔、加辅助任务和外部数据，作者没写是哪天
   ▼
最后一个月           别人陆续追上来，掉到第 20 名左右
   │
   ▼
最后一天             临时训了几个 ViT-7B，public 冲到 0.78
                     两份提交都换成了它
```

| 提交 | public | private | 选了吗 |
|---|---|---|---|
| 早期的简单模型 | 0.76 | 0.68–0.69 | 没有 |
| 做了 k 折的融合（本地约 0.67） | 没写 | 0.67 | 没有 |
| 最后一天的 ViT-7B 和它的几个变体 | 0.78071 | 0.65807 | 选了 |

第 1 名的 private 是 0.679。作者说第一份足够拿第 1，换掉第二份让自己丢了前三。

为什么会选错，作者自己讲了两点：一是看到 public 冲回前列，忍不住就交了；二是相信主干越大越好，因为从 ViT-S+ 换到 ViT-H+ 时确实一直在涨。仓库里的[最终配置](https://github.com/LinkinPony/CSIRO/blob/02675e6718d54d0e0c794f437a539489015320a4/configs/train.yaml#L323-L324)还打开了 `train_all`，全部图都拿来训练，不留验证集。所以那几个 7B 很可能没有 CV，作者手里只有 public 这一个数（推断）。

> [!warning] 本地分数要用官方的算法
> 第 6 名的[本地指标](https://github.com/LinkinPony/CSIRO/blob/02675e6718d54d0e0c794f437a539489015320a4/src/models/regressor/steps/epoch_metrics.py#L19-L52)先取 log1p，再逐个目标算 R²，和数据集论文的写法一样，和比赛页面的不一样。它给出的 0.67 和 private 对得上，有运气的成分（推断）。

### 4.6 想复现，从哪份开始

作者后来在论坛说 "vith16+ is enough"，用一个简单的头配 LoRA 就行，一张 4090 训 20 到 90 分钟。仓库里还留着一份[配置](https://github.com/LinkinPony/CSIRO/blob/02675e6718d54d0e0c794f437a539489015320a4/configs/train_v186_align.yaml#L2)，版本名里带着 0.76（`v186-align-lb0.76-vith16plus`）：

| | public 0.76 的那份 | 最终配置 |
|---|---|---|
| 主干 | ViT-H+ | ViT-7B |
| 微调 | DoRA，r = 4，所有层都加 | LoRA，r = 8，只加最后 16 层 |
| 取哪几层 | 25、27、29、31，结果直接平均 | 23、31、39，权重可学 |
| 头 | CLS 和 patch 均值拼起来，过一个 MLP | 特征金字塔 |
| 辅助任务 | 全部关闭 | 草高、NDVI、州 |

有一处对不上：反思里说好的那版是每个 patch 各过一遍 MLP，这份配置却把对应的开关 `use_patch_reg3` 关掉了，用的是 patch 的平均。private 0.69 的到底是哪一份，仓库里没有写。

## 5. 三个人做出了几乎一样的头

把第 2 名、第 5 名和第 6 名早期的模型放在一起，会发现是同一个想法：

| | 第 2 名 | 第 5 名 | 第 6 名早期 |
|---|---|---|---|
| 每块的数代表 | 半个样方都长成这样有几克 | 这一块里有几克 | 每平方米几克 |
| 怎么合成 | 每半边取平均，左右再相加 | 求和 | 取平均 |
| 每块怎么算 | 卷积或 DPT 头 | 一层 1×1 卷积 | 同一个 MLP |
| 标签 | 克 | 克，一半 | 克 ÷ 0.21 |
| 输入 | 左右两半 | 左右两半 | 整图 |
| 单模型最好的 private | 0.667（方案帖的文字里另说有一个 0.672，模型表里没有） | 0.66 | 0.69 |

三个人的主干都是 DINOv3，头都很轻，监督都只有整图的重量。区别在单位，单位又决定了哪些增强不用改标签：用密度，裁剪以后标签不变；用克数求和，裁掉一块就该少一块，第 5 名的随机裁剪严格说改变了标签，只是小幅裁剪正好也模拟了拍摄高度的变化。

private 不能横着比：三家的训练设置和提交份数都不一样。能确定的是，这么轻的头，已经够到前六名了。

## 6. 我会带走什么

1. **用求和的头，先算一下初始输出有多大。** 块数乘以 Softplus(偏置)，应该和标签的均值在一个量级。1,764 块、Total 平均 23 g，倒推出来 Total 的偏置在 −4.3 左右；另外四项更小，要分开算。
2. **先量自己的噪声。** 同一个配置多训一遍，看 CV 和 public 会差多少，再决定 0.01 算不算涨。第 5 名只换随机种子，CV 最多就差了 0.012，public 差 0.01。
3. **记结论时把条件一起写上。** 写「EVA02-CLIP、取平均、336 px 时，patch 不如 CLS」，别写「patch 不如 CLS」。换了主干，旧结论要重新试。
4. **写进规则文件之前，先验算一遍。** 错的规则比没有规则更糟，因为之后没有人会再怀疑它。
5. **两份提交不要押在同一个方向。** 一份按 public 选，一份按 CV 选。第 6 名两份都押了最后一天的 7B。

---

*文中的示意图是照着帖子和代码画的。代码链接固定在两个仓库的当前提交上。第 5 名的文章和演讲稿是日文，本文只转述要点。*
