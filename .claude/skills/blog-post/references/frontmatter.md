# Front matter 规则

每篇文章是一个 page bundle：`content/posts/<slug>/index.md` + 同目录的 `figures/`。front matter 决定了首页卡片、分类页、系列导航和论文信息卡怎么显示，填错了页面不会报错，只是悄悄显示不对，所以按下面逐项填。

## 目录

1. 字段一览
2. 各字段怎么填
3. 三种完整示例：单篇论文笔记 / 概念笔记 / 系列
4. 新增研究领域

## 1. 字段一览

| 字段 | 必填 | 说明 |
|---|---|---|
| `title` | 是 | 中文标题，双引号包起来 |
| `date` | 是 | `2026-12-20T14:30:00+09:00`（东京时间，发布时取当前时间） |
| `draft` | 是 | `false` 发布；`true` 草稿，网站上不显示 |
| `categories` | 是 | 文章类型，四选一，只能一个 |
| `topics` | 强烈建议 | 研究领域，只写最细一级 |
| `tags` | 是 | 3–6 个 |
| `summary` | 是 | 首页卡片和列表上显示的摘要 |
| `paper` | 论文笔记必填 | 论文信息卡 |
| `cover` | 有好图时填 | 首页卡片封面 |
| `series` / `weight` / `hiddenInHomeList` | 系列才填 | 见第 3 节 |

不要在正文里再写 `# 标题`：页面标题来自 `title`。

## 2. 各字段怎么填

**title**：说清楚这篇讲什么，读者能从标题判断要不要点。
- 论文笔记：`<论文名> <这篇的角度>：<一句话亮点>`，例如「MechVQA 详细解读：让多模态大模型读懂机械图纸」「DINOv2 概览：不靠任何标注训练出来的通用视觉特征」。
- 概念笔记：直接写主题，例如「LLM 的输入层：分词、嵌入与位置编码」。

**categories**：`论文笔记`（围绕一篇论文）/ `概念笔记`（围绕一个概念或技术）/ `代码解读`（围绕一份源码）/ `随笔`（其他都算这类）。这只是首页筛选栏用的大类，不限制文章写什么、怎么写；拿不准就选最接近的一个。

**topics**：可选值只能来自 `data/topics.yaml`，目前是 `NLP`、`机器学习`、`神经网络 › 视觉任务`、`LLM › 多模态`、`Kaggle`（比赛复盘）。写**能覆盖这篇的最细一级**：视觉论文写 `["视觉任务"]`，不要再加父级 `神经网络`（父级页面会自动汇总子分类）；一篇讲 LLM 但跟多模态无关，就写父级 `["LLM"]`。横跨两个领域可以写两个，例如 `["LLM", "NLP"]`。

**tags**：3–6 个，写具体的东西：模型名、方法名、关键技术（`DINOv2`、`自监督`、`DAPO`、`RoPE`）。先看已有标签，能复用就复用，避免同义词各写一个：

```bash
grep -h '^tags:' content/posts/*/index.md | tr -d '[]"' | tr ',' '\n' | sed 's/tags://;s/^ *//' | sort | uniq -c | sort -rn
```

**summary**：一两句话，40–120 字为宜（按字符数算，英文字母和标点也算；`check_post.py` 在少于 20 或多于 150 时提醒）。写这篇的核心结论，带上具体数字或对象；不要写「本文介绍了…」。好例子：

> 作者造了机械图纸问答数据集 MechVQA（3,281 张图、20,778 个问答），测出现有多模态大模型看不懂机械图；再用 SFT + DAPO 强化学习把 Qwen3-VL-4B 训成 MechVL-4B，总分 84.85，比 Gemini-3-Pro 高 7.57 分。

**paper**（论文笔记）：
```yaml
paper:
  title: "论文英文全名"
  venue: "ICML 2026"          # 会议/期刊 + 年份；只有 arXiv 就写年份
  arxiv: "2605.30794"         # 只写编号，不写网址；页面会自动生成 arXiv 和 PDF 链接
  code: "https://github.com/…"  # 官方代码仓库
  # url: "…"                  # 不在 arXiv 上时，原文链接写这里
```
能查到的都填；查不到的整行删掉，不要留空字符串。

**cover**：首页卡片的封面。论文笔记一般用论文的 Figure 1：
```yaml
cover:
  image: "figures/fig1_overview.png"
  alt: "MechVQA"
  hiddenInSingle: true        # 只在卡片上用，文章页不重复显示
```
概念笔记没有合适的图就不填。

## 3. 完整示例

### 单篇论文笔记

```yaml
---
title: "MechVQA 详细解读：让多模态大模型读懂机械图纸"
date: 2026-12-13T20:26:05+09:00
draft: false
categories: [论文笔记]
topics: ["多模态"]
tags: ["MechVQA", "多模态", "Benchmark", "强化学习", "DAPO"]
summary: "作者造了机械图纸问答数据集 MechVQA（…），总分 84.85，比 Gemini-3-Pro 高 7.57 分。"
cover:
  image: "figures/fig1_overview.png"
  alt: "MechVQA"
  hiddenInSingle: true
paper:
  title: "MechVQA: Benchmarking and Enhancing Multimodal LLMs on Comprehensive Mechanical Drawing Understanding"
  arxiv: "2605.30794"
  code: "https://github.com/xiaofengShi/MechVQA"
  venue: "ICML 2026"
---
```

### 概念笔记

```yaml
---
title: "LLM 的输入层：分词、嵌入与位置编码"
date: 2026-12-13T13:10:00+09:00
draft: false
categories: [概念笔记]
topics: ["LLM", "NLP"]
tags: ["分词", "BPE", "嵌入", "位置编码", "RoPE"]
summary: "文字进入 Transformer 之前要经过三步：切成 token、查表变成向量、再注入位置信息。用 tiktoken 实测、手写 BPE 和几组小数字，把这三步讲清楚。"
---
```

### 系列（一篇论文拆成多篇）

slug 用 `<系列>-00`、`<系列>-01`…，同一系列的 `series` 写同一个名字，`weight` 是篇号。

首页的「论文系列」书架只显示**入口篇**，所以每个系列**正好一篇**不带 `hiddenInHomeList`，其余都带。有目录篇（00）时入口就是目录篇；没有目录篇时入口是第 01 篇（如 Transformer 系列）。

入口篇（书架上的大卡片，要有封面）：
```yaml
---
title: "DINOv3 学习笔记 · 目录"
date: 2026-12-13T12:05:38+09:00
draft: false
categories: [论文笔记]
series: ["DINOv3"]
weight: 0
topics: ["视觉任务"]
tags: ["DINOv3", "自监督", "ViT"]
summary: "DINOv3 = 沿用 DINOv2 的自监督训练方法，把模型放大到 7B、数据放大到 17 亿张图，再用一个新损失 Gram anchoring 修复「训得越久、局部特征越差」的问题，最后蒸馏出一系列小模型。"
cover:
  image: "figures/dinov3_fig1.png"
  alt: "DINOv3"
  hiddenInSingle: true
paper:
  title: "DINOv3"
  arxiv: "2508.10104"
  code: "https://github.com/facebookresearch/dinov3"
  venue: "2025"
---
```

分篇：同样的 `series`、`topics`、`tags`、`paper`，加上自己的 `weight` 和
```yaml
hiddenInHomeList: true
```

`scripts/obsidian_publish.py` 会自动生成这一整套；手写时照这个格式。

## 4. 新增研究领域

现有分类放不下时（例如第一次写语音识别），先和用户确认名字和放在哪个父级下，然后改两处：

1. `data/topics.yaml`：分类树，唯一来源。
2. `static/admin/config.yml`：网页后台里两处「分类」的 `options` 列表，加上同样的名字。

不改第 1 处，`check_post.py` 会报错，分类页也不会把它放进树里。
