---
title: "CSIRO Image2Biomass 比赛笔记 · 目录"
date: 2026-12-24T09:00:00+09:00
draft: false
categories: [概念笔记]
series: ["CSIRO Image2Biomass"]
topics: ["Kaggle"]
weight: 0
tags: ["Kaggle", "DINOv3", "图像回归", "比赛复盘"]
summary: "从一张牧草俯拍照预测五个干重，训练图只有 357 张，3,802 队参赛。这个系列逐篇拆开比赛、数据、预处理、验证和前 13 名方案，最后把 24 条有对照分数的技巧收成总表。"
cover:
  image: "figures/cover.jpg"
  alt: "一张牧草样方的俯拍照片和它的五个干重标签"
  hiddenInSingle: true
---

[CSIRO - Image2Biomass Prediction](https://www.kaggle.com/competitions/csiro-biomass) 是 Kaggle 上的一个图像回归比赛，2025 年 10 月底开赛，2026 年 1 月底结束。给一张从正上方拍的牧草照片，预测这块地上的绿草、枯草、三叶草各有多重，再加上两个合计。

训练图只有 357 张，测试集里还有别的年份的图。冠军的分数是 0.679，而每列都填均值就有 0.25。题目小，数据脏，逼出了不少换个题目也能用的办法，所以值得慢慢拆。

## 1. 一份典型的方案长什么样

大多数高分方案都是下面这条线，差别在每一格里怎么做：

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│ 俯拍照片     │───▶│ 切成左右两半 │───▶│ DINOv3       │───▶│ 回归头       │
│ 2000×1000    │    │ 翻转、裁剪   │    │ ViT-L 或 H+  │    │ 3 到 5 个数  │
│ 第 1、2 篇   │    │ 第 3 篇      │    │ 第 5–10 篇   │    │ 第 5–10 篇   │
└──────────────┘    └──────────────┘    └──────────────┘    └──────┬───────┘
                                                                   ▼
                    ┌──────────────┐    ┌──────────────┐    ┌──────────────┐
                    │ 选两份提交   │◀───│ 多个模型平均 │◀───│ 后处理       │
                    │ 第 4、8 篇   │    │ 第 5–9 篇    │    │ 缩放、对齐   │
                    │              │    │              │    │ 第 5–11 篇   │
                    └──────────────┘    └──────────────┘    └──────────────┘
```

## 2. 笔记

| # | 文章 | 内容 |
|---|---|---|
| 1 | [比赛讲解](/posts/csiro-biomass-01/) | 任务、五个目标的关系、指标怎么算、规则和时间线 |
| 2 | [数据集拆解](/posts/csiro-biomass-02/) | 怎么采的、标签怎么来的、训练集和测试集差在哪、有问题的图 |
| 3 | [预处理与增强](/posts/csiro-biomass-03/) | 怎么切图、日期戳、增强时标签该不该动、外部数据 |
| 4 | [验证方案与 shake-up](/posts/csiro-biomass-04/) | 兄弟图泄漏、各队的切法、榜单怎么翻的、两份提交怎么选 |
| 5 | [第 4 名方案精读](/posts/csiro-biomass-05/) | 三流 DINOv3、MoE 头、物理约束损失，逐行对照代码 |
| 6 | [第 1 名方案精读](/posts/csiro-biomass-06/) | 从人群计数借来的分档任务，提交时现场训练两轮学生 |
| 7 | [第 2、3 名方案精读](/posts/csiro-biomass-07/) | 密度图、合成数据、按州缩放、竖条重排 |
| 8 | [第 5、6 名方案精读](/posts/csiro-biomass-08/) | 给每个小块估重量、一整本实验日志、为什么没选中最好的提交 |
| 9 | [第 7 到第 13 名方案精读](/posts/csiro-biomass-09/) | 测试时训练、特征对齐、占比头、冻结特征加岭回归 |
| 10 | [其他方案的新点子](/posts/csiro-biomass-10/) | 按技术归类：读出头、DoRA、prompt、FiLM、蒸馏、Tweedie |
| 11 | [技巧总表](/posts/csiro-biomass-11/) | 有对照的改动、主干对比、公开方案的来路、「× 0.8」 |

想先知道比赛是怎么回事，读 1 和 2。想找能用的技巧，从 11 开始，看到感兴趣的再跳回去。想学怎么读一份方案，读 5、7、8：第 2、4、5、6 名都公开了训练代码，可以对着看。

## 3. 前 13 名

### 3.1 谁公开了什么

| 名次 | 队伍 | public | private | 方案帖 | 代码和 notebook |
|---|---|---|---|---|---|
| 1 | 卷不动了 | 0.77736 | **0.67899** | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/670735) | [推理 notebook](https://www.kaggle.com/code/pingfan/lb0-77-pb-0-67-1-debug-infer-two-gpus-v1-d45a08)，里面有整套在线训练。离线训练没公开 |
| 2 | dino series | 0.77937 | 0.67558 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/670895) | [训练](https://github.com/quanvuhust/csiro)（8 个模型里的 5 个）、[最终提交](https://www.kaggle.com/code/quan0095/csiro-img2bio-final-submission-with-state)、[ViT-H+ 推理](https://www.kaggle.com/code/quan0095/csiro-2-tiles-vit-huge)、[合成图](https://www.kaggle.com/datasets/quan0095/csiro-synthetic-dataset) |
| 3 | embee | 0.75744 | 0.66942 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/670901) | [赛中的 notebook](https://www.kaggle.com/code/mayukh18/dinov3-no-tta-postprocess)，只有 2 个模型，不是最终方案 |
| 4 | yanqiangmiffy | 0.76673 | 0.66177 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/670668) | [训练和推理](https://github.com/yanqiangmiffy/2025-Kaggle-CSIRO-5th-solution)，提交用的 [V12](https://www.kaggle.com/code/quincyqiang/csiro-ensemble-models-v12) 和 [V16](https://www.kaggle.com/code/quincyqiang/csiro-ensemble-models-v16)。缺一个模型的训练脚本 |
| 5 | Kinosuke | 0.75859 | 0.66172 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/671211) | [训练、推理和实验日志](https://github.com/Chihiro-n/csiro-biomass-agentic-solution) |
| 6 | Orion | 0.78071 | 0.65807 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/671654) | [训练和推理](https://github.com/LinkinPony/CSIRO)、[推理 notebook](https://www.kaggle.com/code/linkinpony/dinov3-regressor) |
| 7 | Genius Seed is all you need | 0.77502 | 0.65668 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/670654) | [提交](https://www.kaggle.com/code/cudacoding/speedup-ttt-fold2-w-o-pp-lb-0-77-0-65)和[训练](https://www.kaggle.com/code/haokwok2002/single-1209-v4) notebook |
| 8 | PixelScale | 0.76430 | 0.65198 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/671363) | 只找到一位队员赛初的两份：[XGBoost](https://www.kaggle.com/code/paritoshtripathi5/public-img2bio-xgb-pca-on-image-feats)，和一份[标题写着 Swin、代码用的是 EfficientNet-B0](https://www.kaggle.com/code/paritoshtripathi5/img2biomass-swin-v1-train-lb-0-64) 的训练 notebook，都和最终方案无关 |
| 9 | ghatotkachh | 0.77157 | 0.65179 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/671026) | 没找到 |
| 10 | owaowata | 0.75181 | 0.65089 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/671053) | 没找到 |
| 11 | Comb | 0.74623 | 0.65022 | 没有 | [一位队员的 notebook](https://www.kaggle.com/code/jenzenhuang/siglep-dinov3-zhuangjia-film-dinov3)，没说是不是最终提交 |
| 12 | nk35jk | 0.78105 | 0.64878 | 没有 | [notebook](https://www.kaggle.com/code/nk35jk/dinov3-pe-embeddings-mlp-lb-0-78-0-65)，训练和推理的代码都在里面 |
| 13 | Forrest_xlz | 0.75696 | 0.64833 | [有](https://www.kaggle.com/competitions/csiro-biomass/discussion/671818) | [notebook](https://www.kaggle.com/code/forrestxlz/1-6-vesion2-56f3b8)，主干换成了较小的 ViT-L |

public 是赛中就能看到的榜，取一队所有提交里的最高分；private 赛后才公布，最终名次看它，取选中的两份里较好的那个。所以同一行的两个数不一定来自同一份提交。第 4 名的帖子标题写的是第 5，后来前面有一支队伍被移出了榜单。

### 3.2 每队最值得看的点子

| 名次 | 点子 | 在哪里 |
|---|---|---|
| 1 | 回归旁边加一个分档的分类头；提交时现场训练两轮学生 | [第 6 篇](/posts/csiro-biomass-06/) §2、4 |
| 2 | 先估密度再取平均；用图像编辑模型造图，重新打标签；没有草的裸土图当 0 样本；按州缩放 | [第 7 篇](/posts/csiro-biomass-07/) §1–4 |
| 3 | 竖条重排；把验证图按离训练图的远近分成两半看；「× 0.8」那三条规则 | [第 7 篇](/posts/csiro-biomass-07/) §6 |
| 4 | 左、右、整图三路；同时预测均值和方差；枯草和三叶草靠减法；先猜元数据，再喂给另一个模型 | [第 5 篇](/posts/csiro-biomass-05/) |
| 5 | 一层 1×1 卷积给每个小块估重量再相加；图和标签一起对半分；从靠近输出的一端逐层解冻 | [第 8 篇](/posts/csiro-biomass-08/) §1–3 |
| 6 | 冻住 ViT-7B 只加 LoRA；patch 拼回图做特征金字塔；混 token，不混图片；越有把握的模型权重越大 | [第 8 篇](/posts/csiro-biomass-08/) §4 |
| 7 | 提交时用伪标签再训一遍；拿指标当损失 | [第 9 篇](/posts/csiro-biomass-09/) §2 |
| 8 | 测试时把特征拉回训练集的分布；先认草种，再把概率喂进去 | [第 9 篇](/posts/csiro-biomass-09/) §3 |
| 9 | 枯草先猜占比，再乘回克数；给枯草加一个按州学的偏置 | [第 9 篇](/posts/csiro-biomass-09/) §4 |
| 10 | 三个模型的主干和输入都一样，只差多猜了什么；往训练图上贴红点和日期 | [第 9 篇](/posts/csiro-biomass-09/) §5 |
| 11 | 用整张图的概况生成一组 FiLM 系数，左右两半共用 | [第 9 篇](/posts/csiro-biomass-09/) §6 |
| 12 | 主干全冻结，增强直接做在特征上 | [第 9 篇](/posts/csiro-biomass-09/) §7 |
| 13 | 同一份特征做四种池化，岭回归叠两级 | [第 9 篇](/posts/csiro-biomass-09/) §8 |

第 13 名以后的点子按技术归类，放在[第 10 篇](/posts/csiro-biomass-10/)。

## 4. 我最想带走的五个点子

1. **回归题加一个分档的辅助分类头。** 第 1 名从人群计数的论文里借来的，两个榜都涨 0.03（[第 6 篇](/posts/csiro-biomass-06/)）。
2. **提交的时候现场训练。** 用测试图的伪标签教一批更小的学生，第 1 名教了两轮（[第 6 篇](/posts/csiro-biomass-06/)）。
3. **先估每一小块的密度，再合成整张图的重量。** 第 2 名和第 5 名都这么做，好处是能画成热力图，看得见哪里算了多少（[第 7 篇](/posts/csiro-biomass-07/)、[第 8 篇](/posts/csiro-biomass-08/)）。
4. **杂物不抹掉，当成重量为 0 的样本教给模型。** 第 2 名的裸土图（[第 7 篇](/posts/csiro-biomass-07/)）。
5. **竖条重排。** 第 3 名的增强，图全乱了，总重一克不变（[第 7 篇](/posts/csiro-biomass-07/)）。

## 5. 资料

| 资料 | 说明 |
|---|---|
| [比赛主页](https://www.kaggle.com/competitions/csiro-biomass) | 规则、数据、排行榜 |
| [数据集论文](https://www.alphaxiv.org/abs/2510.22916) | 采样和标注流程 |
| [完整数据](https://www.kaggle.com/datasets/qiyuliaocsiro/csiro-biomass-fullrelease) | 赛后公开，包含测试集图片和标签，CC BY-SA 4.0 |
| [分割标注](https://www.kaggle.com/competitions/csiro-biomass/discussion/681602) | 赛后公开，357 张训练图的像素级标注 |
| [第 2 名的合成图](https://www.kaggle.com/datasets/quan0095/csiro-synthetic-dataset) | 2,855 张，附生成脚本，CC0 |
| [官方赛后总结](https://www.kaggle.com/competitions/csiro-biomass/discussion/670996) | 参赛人数、提交次数 |

> [!note] 数字从哪里来
> 各方案的分数都是作者在帖子或代码里自己报告的，名次以最终榜单为准。数据集和榜单的统计、指标的拆解、对公开代码的核对，不是选手报告的，是整理这个系列时用赛后公开的数据和代码算的。标了（推断）的是整理时的理解，作者没有这么说过。
