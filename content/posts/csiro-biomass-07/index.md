---
title: "第 2、3 名方案精读：密度图、合成数据和竖条重排"
date: 2026-12-24T09:00:00+09:00
draft: false
categories: [概念笔记]
series: ["CSIRO Image2Biomass"]
weight: 7
topics: ["Kaggle"]
tags: ["Kaggle", "DINOv3", "密度估计", "合成数据", "数据增强"]
summary: "第 2 名把猜重量改写成估密度，又用图像编辑模型造了 2,855 张图，重新打标签后混进训练；最后按州缩放预测值，private 从 0.662 涨到 0.676。第 3 名的竖条重排把布局全打乱，总重却一克不变，标签不用动。"
hiddenInHomeList: true
---

这篇把两份方案放在一起读，最后附一份已经移出榜单的。两位作者都是一个人参赛。

| 名次 | 作者 | public | private | 提交次数 |
|---|---|---|---|---|
| [第 2](https://www.kaggle.com/competitions/csiro-biomass/discussion/670895) | quan0095 | 0.77937（第 9） | 0.67558 | 304 |
| [第 3](https://www.kaggle.com/competitions/csiro-biomass/writeups/3rd-place-solution) | mayukh18 | 0.75744（第 37） | 0.66942 | 155 |

## TL;DR

- **第 2 名的视角**：先给每个小块估一个密度，再取平均，而不是直接猜整张图的重量。训练只用整图标签。
- **第 2 名的数据**：用图像编辑模型造季节、天气和杂物的变体，重新打伪标签；每个 epoch 再掺 10 张没有草的裸土图，标签全是 0。
- **第 2 名的后处理**：每个州一套缩放系数，public +0.011，private +0.014。
- **第 3 名**：19 个模型的融合，加上「竖条重排」。这种增强一个像素都不丢，标签严格不变。作者说融合本来只为防掉榜，没想到名次反而升了 34 位。

## 1. 第 2 名：把回归看成密度估计

赛后作者把训练代码放到了 [GitHub](https://github.com/quanvuhust/csiro)。后面表里的 8 个单模型，切 2 块和 8 块的 5 个都在；另外还有打伪标签的模型和认州的模型。下面讲训练细节时，以代码为准。

### 1.1 想法

**一句话直觉**：想知道一片草有多重，可以先问每一小块有多密，再把所有小块平均起来。

> "instead of treating this merely as a standard image regression problem, I want to approach it as a density estimation problem"

主干输出一张特征图，头把每个位置变成三个数（Clover、Dead、Green 的密度），最后全图平均。训练时只有整图的重量，没有任何像素级标注，所以作者把它叫作「弱监督语义分割」。

**数字例子**（数字是假设的）：把一张图分成 4 块，每块的数表示「如果整个样方都长成这一块的样子，会有多少克三叶草」：

```
┌──────┬──────┐
│  0   │  80  │
├──────┼──────┤      平均 = (0 + 80 + 40 + 0) / 4 = 30 g
│  40  │  0   │
└──────┴──────┘
```

标签只告诉模型最后的 30 g。每块该是多少，要模型自己从 357 张图里琢磨出来。作者在[帖子](https://www.kaggle.com/competitions/csiro-biomass/discussion/670895)里贴了三个目标的热力图，评价是 "The results look promising"。

### 1.2 结构

```
┌─────────┐    ┌─────────────┐    ┌──────────┐    ┌──────────────┐
│ 左半图  │───▶│             │───▶│          │───▶│ 左半 3 个数  │──┐
└─────────┘    │ 同一个      │    │ 同一个头 │    └──────────────┘  │    ┌────────────────────┐
               │ DINOv3      │    │ 密度图   │                      ├───▶│ 相加               │
┌─────────┐    │ ViT-L / H+  │    │ 再取平均 │    ┌──────────────┐  │    │ Clover Dead Green  │
│ 右半图  │───▶│             │───▶│          │───▶│ 右半 3 个数  │──┘    │ 再加出 GDM 和 Total│
└─────────┘    └─────────────┘    └──────────┘    └──────────────┘       └────────────────────┘
```

头有两种：

| 头 | 结构 |
|---|---|
| conv_relu | 最后一层特征 → 3×3 卷积 → ReLU → 全图平均 → 线性层 |
| DPT（取自 [SegDINO](https://github.com/script-Yang/SegDINO)） | 取 4 层中间特征（ViT-L 是第 4、11、17、23 层，ViT-H+ 是第 12、19、25、31 层，从 0 数），各自投影、上采样、拼接，1×1 卷积出 3 通道图 → 全图平均 |

[公开的推理 notebook](https://www.kaggle.com/code/quan0095/csiro-2-tiles-vit-huge) 用的是 DPT 头。读代码时我发现，**这个头里没有任何激活函数**，只有卷积、转置卷积、双线性插值和拼接，全是线性运算。取平均也是线性的，线性运算可以交换顺序。所以「先画密度图再平均」约等于「先把 4 层特征各自平均，再做一次线性回归」，差别只在图像边缘：卷积要补零，双线性放大又用了 `align_corners=True`，最外一圈小块的分量会和中间的不一样。左右相加和左右平均，也只差一个常数 2。

换句话说，这个单模型结构上就是微调过的 DINOv3 加一层线性回归（作者说它 private 有 0.672，模型表里结构相同的那行是 0.666）。密度图没有让精度明显变高（下一节的表里，两种头互有胜负），它的好处在另外两处：

- **能看。** 哪里算成了三叶草，画出来一目了然。
- **能解释裁剪为什么安全（推断）。** 输出是平均密度，裁掉两成再放大回来，密度基本不变，标签可以不动。作者最意外的就是 `RandomResizedCrop` 居然很有用，原本以为裁剪会弄错标签。作者自己猜的是另一个原因：剪草的框本来就不总是正好 70×30，小幅裁剪接近这种浮动。

主干没有太多可选。DINOv2、XCiT、SigLIP、PE spatial 都试过，CV 和 LB 明显低于 DINOv3。想要点多样性，也只能在 DINOv3 家族里挑，其中 ConvNeXt-Large 又明显不如 ViT-L。

### 1.3 单模型对照

作者给出了 8 个单模型在两个榜上的分数。最后一列是融合权重：[最终提交的代码](https://www.kaggle.com/code/quan0095/csiro-img2bio-final-submission-with-state)里是一层套一层的加权，我把它乘开了。

| 头 | 切几块 | 主干 | 输入 | public | private | 权重 |
|---|---|---|---|---|---|---|
| conv_relu | 1 | ViT-L | 2048×1024 | 0.75401 | 0.63349 | 3.75% |
| DPT | 1 | ViT-L | 2048×1024 | 0.75844 | 0.62890 | 15% |
| conv_relu | 1 | ViT-H+ | 1280×1280 | 0.75390 | 0.65361 | 3.75% |
| DPT，分目标选 epoch | 2 | ViT-L | 2048×1024 | 0.76379 | 0.64781 | 13.7% |
| DPT | 8 | ViT-L | 2048×1024 | 0.75036 | 0.62650 | 7.5% |
| DPT | 2 | ViT-H+ | 2048×1024 | 0.75994 | 0.66569 | 5.9% |
| conv_relu，分目标选 epoch | 2 | ViT-L | 2048×1024 | 0.76731 | 0.65615 | 29.4% |
| conv_relu | 2 | ViT-H+ | 2048×1024 | 0.75718 | **0.66731** | 21% |

切两半的四个模型合起来占 70%。每个模型又是 5 折平均，加上分目标存的权重，一共要推 50 份回归权重，外加 5 份认州的。作者靠 FP16 和两张 T4 并行，把推理从约 2 小时压到 27 分钟。

融合没有让 private 变高：不加后处理是 0.66153，比表里最好的单模型还低。作者的解释是，赛中没有办法知道哪个单模型在 private 上最好，融合换来的是不掉榜。

再挑几对出来比：

| 改动 | 头 | public | private |
|---|---|---|---|
| 1 块 → 2 块，ViT-L | conv_relu | +0.007 | +0.014 |
| ViT-L → ViT-H+，2 块 | conv_relu | −0.004 | **+0.020** |
| 1 块 → 2 块，ViT-L | DPT | +0.005 | +0.019 |
| ViT-L → ViT-H+，2 块 | DPT | −0.004 | **+0.018** |
| 2 块 → 8 块，ViT-L | DPT | −0.013 | −0.021 |

conv_relu 的两行，切两半的 ViT-L 用的是第 3 节「同一个 epoch」的分数，按模型表看只差一处。DPT 的三行没有这么干净：仓库的 [README](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/README.md?plain=1#L114-L121) 写明，切两半的那个 ViT-L 也是分目标选 epoch 的：枯草和三叶草用第 24 个，绿草用第 15 个。和它比的 8 块 ViT-L、2 块 ViT-H+ 都只用第 34 个；1 块的那个不在仓库里，用了哪个 epoch 不清楚。这一招在 conv_relu 上值 +0.006 和 +0.009，所以切 8 块掉的 0.021 里，有一部分可能要算在它头上（推断）。

换成 ViT-H+ 的两行最值得记。public 稍微掉一点，private 涨了将近 0.02，两种头都是这样。作者自己的总结也是 ViT-L 往往 public 高，ViT-H+ 往往 private 高。[第 4 名](/posts/csiro-biomass-05/)也试过 ViT-H，public 只有 0.72，没有放进最终方案。

### 1.4 训练设置

- **损失**：Clover、Dead、Green 各一个 [SmoothL1](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/pipeline/pipeline_18/code/train.py#L137-L144)，直接在克数上算，[标签没有归一化](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/pipeline/pipeline_18/code/datasets/dataset.py#L31-L33)。误差超过 1 g 以后它就是一条直线，所以差不多是在优化平均绝对误差（按公式推的）。MSE、BCE、对数变换都更差。改成五个目标，或者改成 Clover、GDM、Total，public 也下降。
- **优化器**：Schedule-Free AdamW，主干 1e-5，头 1.7e-5，weight decay 0.02，batch 2，训 35 个 epoch。存下来的全是 [EMA 权重](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/pipeline/pipeline_18/code/train.py#L131-L135)，衰减 0.995，每一步都更新，这一点帖子里没有提。
- **选哪个 epoch 是固定的**：帖子写的是 ViT-L 取第 24–26 个，ViT-H+ 取第 33–34 个。代码从 0 数，34 就是最后一个。有两个例外。分目标选 epoch 的模型，绿草用第 15 个（见第 3 节）。按仓库的 README，切 8 块的 ViT-L 用的是第 34 个。
- **增强有两套配方**。两套都先做 0.8–1.0 的随机裁剪、翻转和 90° 旋转。第一套接着做 ±5° 旋转和一串颜色、锐化增强，第二套直接接 RandAugment。公开的训练代码里只有第一套，左右两半[各抽各的随机参数](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/pipeline/pipeline_18/code/datasets/dataset.py#L151-L160)。另外还有概率 0.5 的 RandomErasing，以及 α = 0.4 的 Mixup 和 CutMix，两者[不会同时出现](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/pipeline/pipeline_18/code/train.py#L178-L194)：一半的 batch 做 Mixup 或 CutMix，另一半才轮到 RandomErasing。作者说随机裁剪和 RandomErasing 对 CV 和 public 都很关键，Mixup 和 CutMix 也都让两边涨，没有给具体数字。
- **切分**：按州分层的 5 折，不按日期分组。理由是图太少，按日期或州分组会把标签分布切歪；而且一次采样等于去一个农场，有的三叶草可能只在那个农场有，一分组，训练集里就缺了这一种。作者知道有泄漏："my split is almost certainly suffering from data leakage, and I accept that"。补救办法是同时看 CV 和 LB 走得一不一致。泄漏有多严重，见[第 4 篇](/posts/csiro-biomass-04/)。

## 2. 合成数据

### 2.1 怎么造

作者在本地跑 Qwen-Image-Edit-2509，40 步，给每张训练图生成 8 个变体（季节和天气 5 个，加杂物 2 个，去掉植被 1 个），公开的一共 2,855 张，比 357 × 8 少 1 张。图和生成脚本都[公开了](https://www.kaggle.com/datasets/quan0095/csiro-synthetic-dataset)，后来打的伪标签也在[另一个数据集](https://www.kaggle.com/datasets/quan0095/csiro-synthetic-labels)里。

![合成数据的八种样子](figures/synthetic-variants.jpg)

*图 1：训练图 ID443091455 和它的七种变体。变体来自 csiro-synthetic-dataset，CC0；原图来自比赛数据集，CC BY-SA 4.0。*

| 用途 | 提示词里的关键句 | `true_cfg_scale` |
|---|---|---|
| 换季节、天气 | spring 和 autumn 写着 "Withered grass must stay withered and must not turn green."，rainy 写着 "Do not create any new grass."，其余几种只要求保持草的颜色 | 2.0（summer 用 4.0） |
| 加杂物 | "only add small objects (stones, cameras, letters, etc.) to the image." | 2.0 |
| 去掉植被 | "Keep only the ground (soil and rocks) on the original image." | 3.5 |

`true_cfg_scale` 越大，图变得越多，离原来的标签也越远。

### 2.2 图变了，标签也变了

看图 1 的 spring。提示词写明了枯草不许变绿，模型还是把左半边换成了一片新草。作者第一次直接沿用原标签，public 明显下降。

> "In classification, the class is invariant to augmentation (e.g., a cat remains a cat), whereas in image regression, visual modifications inherently alter the target values."

后来换了个看法：合成图不是「增强过的训练图」，而是一批没有标签的外部数据，标签要重新打。

```
┌─────────────────────────┐    ┌────────┐    ┌─────────────────────────┐
│ 357 张真图 + 真标签     │───▶│ 模型 A │───▶│ 给季节、天气、杂物图    │
└────────────┬────────────┘    └────────┘    │ 打伪标签                │
             │                               └────────────┬────────────┘
             │                                            │ 20% 的概率顶替真图
             ▼                                            ▼
┌──────────────────────────────────────────────────────────────────────┐
│ 模型 B（最终）                                                       │
└──────────────────────────────────────────────────────────────────────┘
             ▲
             │ 每个 epoch 10 张
┌────────────┴────────────┐
│ 裸土图，标签全是 0      │
└─────────────────────────┘
```

[训练代码](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/pipeline/pipeline_18/code/datasets/dataset.py#L104-L142)把图里的两条线说得更细：

- **合成图不是额外加进去的。** 每取到一张真图，有 20% 的概率换成它自己的某个变体，标签也换成伪标签。作者在评论里说的是 25%，公开的几份代码写的都是 0.2。
- **裸土图不是事先挑好的 10 张。** 每个 epoch 留 10 个名额，轮到时再从训练折的裸土图里抽。不过[启动代码](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/pipeline/pipeline_18/code/run_train.py#L24-L27)在每个 epoch 开头，都把读数据的几个进程重设成同一个随机种子，抽签的顺序每次一样，真正用到的多半只有反复出现的几张（推断）。自己写的时候，可以照 [PyTorch 文档](https://docs.pytorch.org/docs/stable/notes/randomness.html#dataloader)的写法，用 `torch.initial_seed() % 2**32` 当种子，它在每个进程、每个 epoch 都不一样。

模型 A 是[整图输入的 ViT-L](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/pipeline/pipeline_6/code/models/model.py#L9-L39)，只用真图训，伪标签取它五折的平均。

裸土图这一条我觉得最巧。遇到日期戳、纸板这类杂物，多数人的做法是抹掉。第 2 名反过来，把杂物留在图里，告诉模型「这些东西的重量是 0」。作者的说法是，它至少能帮模型认出哪些地方该是 0。测试集里出现没见过的杂物时，后一种做法更有机会扛住（推断）。名额只给 10 个，是因为 0 太多会把标签分布带偏（[作者说](https://www.kaggle.com/competitions/csiro-biomass/discussion/670664)）。

### 2.3 到底有没有用

没有干净的数字。评论区有人直接问涨了多少，作者只说之前一直卡在 0.75 附近，用上伪标签以后分数才稳定下来，可以继续往上做。

别人的结果有好有坏：

| 谁 | 做法 | 结果 |
|---|---|---|
| private 第 34 名的 Geremie Yeo | 照着给合成图打伪标签 | 分数变差 |
| 同上 | 用文生图给训练图「下大雪」 | CV −0.05，public −0.02，private **+0.013** |
| 第 36 名 | 用 Nano Banana 造图训练 | public 下降，却是他们 private 最好的一次 |
| 第 917 名 | 把整张图改成枯草，标签跟着改 | 训练变差，但拿来当压力测试，一下看出模型都过拟合了 |

Geremie Yeo 还量过一件事：换成春、夏、秋的变体，DINO 特征和原图的相似度有 0.99，对模型来说几乎是同一张图，只有大雪明显不同。生成的图看着差别很大，不等于特征真的变了，这个检查很便宜，可以先做。

两个「public 降、private 升」的例子，和[第 1 名](/posts/csiro-biomass-06/)的 ε 不敏感损失是同一种情况。样本太少，还不能说这是规律。

## 3. 每个目标挑自己的 epoch

作者训练时注意到，几个目标收敛得不同步：Green 的 RMSE 在第 11–15 个 epoch 就见底，之后开始回升；Clover 和 Dead 要到第 24–30 个。

只取一个 epoch 就只能折中。于是作者存两份权重，第 15 个 epoch 的只用来出 Green，第 26 个的只出 Clover 和 Dead：

| | public | private |
|---|---|---|
| 三个目标用同一个 epoch | 0.76128 | 0.64744 |
| 分开选 | 0.76731 | 0.65615 |
| 差 | +0.006 | +0.009 |

最终提交里，两个切两半的 ViT-L 都是这样加载的，合起来占 43% 的融合权重。训练不用多跑，推理多一次前向。做多目标任务时，可以顺手把每个目标的验证曲线分开画一张，谷底错得远就值得这么做。

## 4. 按州缩放

### 4.1 做法

先单独训一个从照片认州的 5 折模型（ViT-L，看整张图），准确率超过 98%。训练时[三个重量也一起学](https://github.com/quanvuhust/csiro/blob/4bb12628858e6e5e7952730e540ca551e019df93/pipeline/pipeline_14/code/train.py#L200-L209)，州只是多出来的一个分类头。然后：

```python
dead[wa_prob > 0.75] = 0.0        # 训练集里 WA 的 32 张图，枯草全是 0

STATE_TARGET_SCALE = {
    "NSW": {"clover": 1.0,  "dead": 1.0,  "green": 1.03},
    "Tas": {"clover": 1.0,  "dead": 1.0,  "green": 1.0},
    "Vic": {"clover": 0.85, "dead": 1.0,  "green": 1.0},
    "WA":  {"clover": 0.80, "dead": 0.80, "green": 0.97},
}
```

上面是帖子里的数字。[最终提交的代码](https://www.kaggle.com/code/quan0095/csiro-img2bio-final-submission-with-state)里还要再狠一点：Vic 的 Clover 是 0.80，WA 的 Dead 是 0.75。州取概率最高的那个。WA 概率超过 0.75 的图，枯草最后都会归零，所以 WA 的 Dead 乘 0.75 这一步，只影响判成 WA、但 WA 概率没有超过 0.75 的图。缩放以后先截到训练集出现过的最大值（Clover 71.8、Dead 83.8、Green 158.0），最后才加出 GDM 和 Total。

系数是对着 public 榜一个一个试出来的，代码注释里还留着每一步，比如 WA 的 Dead 从 1.0 试到 0.97、0.90、0.80。融合的分数从 0.76822 / 0.66153 变成 0.77937 / 0.67558，两边各涨 0.011 和 0.014。没有这一步，0.66153 只能排第 5。

作者先试过更粗的办法：所有预测统一乘 0.95 或 1.03，public 都略降。只调某个目标才有用。作者的推理是，融合已经把方差压下去了，这时缩放还能涨分，说明数据本身有偏差；可是换一个年份，偏差还是不是同一种，谁也不知道。所以最后两份提交里一份加了，一份没加。

### 4.2 为什么能搬到 private

系数是照着 public 调的，按理说最容易过拟合，结果 private 涨得更多。看一眼三份数据的均值，能明白一部分：

| 均值（g） | 训练集 | public | private |
|---|---|---|---|
| Clover | 6.6 | 5.5 | 5.4 |
| Dead | 12.0 | 12.8 | **17.9** |

三叶草在两个测试集里都比训练集少，往下调，两边都对。枯草就没有这个运气：public 和训练集差不多，private 多出将近一半，只看 public 完全看不出来。

> [!tip] Insight
> 后处理能不能从 public 搬到 private，先问它修的是什么。修的是「训练集和测试集之间的偏移」，而且两个测试集偏的方向一样，就搬得过去。赛中没有办法确认后半句，所以像作者那样，两份提交一份加、一份不加，是合理的押法。

## 5. 没用的尝试，和一段赛后反思

| 尝试 | 结果 |
|---|---|
| 像语言模型一样逐位解码数字（[论文](https://www.alphaxiv.org/abs/2501.19383)），想让模型别太依赖标签分布 | 数据太少，没有收敛好 |
| SAM 2 分割 | 三叶草和草太小，又缠在一起，分不开 |
| DiffuseMix | 图变了，标签也变了 |
| Excess Green 掩码当第 4 个通道 | public 没涨 |
| 深度图双流、高度辅助损失 | public 下降 |
| NDVI、州、草种辅助损失 | 没变化或下降 |
| 用外部数据集预训练 | public 明显下降 |
| 推理时训练 | 太慢，放弃 |
| 翻转 TTA | 作者说按 6:4 加权也没有效果。最终提交的代码里，这一路的推理已经注释掉；留下来的预处理切的是原图，不是翻转后的图，所以可能并没有真的测到（推断） |

「推理时训练」这一行，正好是第 1 名拿分的地方。

作者在赛中和赛后都说过一个不太乐观的解释：

> "What the model learns may just be heuristics like: for this season and this location, the biomass value is usually around a certain level."

认州的准确率有 98%，说明照片里有很强的「这是哪个农场」的信号。作者赛后又补了一条原因：三叶草和枯草常常被上面的草盖住，看得见的比实际少，模型缺了信息，就更容易去记农场和那里的重量分布。换了农场和年份，分数自然往下掉。作者说，按州缩放之所以有效，也是因为这个。

## 6. 第 3 名

### 6.1 竖条重排

在图上随机竖切三刀，得到四条，打乱顺序再拼回去：

```
原图   │  A  │   B    │ C │    D    │
重排   │ C │    D    │  A  │   B    │
```

> "a jumbled up image still has the same amount of biomass depicted in it"

裁剪会丢掉一部分草，遮挡会盖住一部分草，竖条重排一个像素都不丢，总重**严格**不变。布局却全乱了，模型很难靠「这张图长这样」来记住样方（推断）。作者把它和 50% 概率的左右互换、Mixup（λ 取 0.2–0.3）、随机灰度一起用，没有给单独的分数，只说相信它有帮助。

几行代码就够：

```python
def strip_shuffle(img: np.ndarray, rng: np.random.Generator, cuts: int = 3) -> np.ndarray:
    """随机竖切几刀，打乱顺序再拼回去。"""
    xs = np.sort(rng.choice(np.arange(1, img.shape[1]), cuts, replace=False))
    parts = np.split(img, xs, axis=1)
    return np.concatenate([parts[i] for i in rng.permutation(len(parts))], axis=1)
```

各家的增强对标签做了什么，我在[第 3 篇](/posts/csiro-biomass-03/)里排成了一张表。

### 6.2 模型

最终提交是 19 个模型的融合。基本单元来自公开 notebook：左右两半各过主干，token 拼起来过两层「MambaBlock」，平均以后接三个 Softplus 头，GDM 和 Total 用加法得到。主干的学习率是头的十分之一，免得毁掉预训练权重。

作者把主干从一个扩到两个、三个：先是 ViT-H+ DINOv3 配 ConvNeXtV2-L，因为两者互补，再加一个 MAE 预训练的 ViT-B。多主干的版本里，每半张图、每个主干各自过模块、各自平均，最后才拼到一起。各种结构的 4 到 5 折融合都在 0.64 以上，最后训的三主干版本最高，0.67，作者没写是哪个榜。

几个不需要自己再试一遍的结论：

- 换结构收益很小，数据才是最大的因素（作者说）。
- 同样的结构，ViT-H+ 一直好过 ViT-L。
- 整张图输入的版本和左右两半的差不多。
- 早期的模型还有一个头专门猜 NDVI、高度这些元数据，再喂给最后的头，几乎没有差别，后来放弃了。
- 合成数据和测试时训练都试过，没有做成。

赛中公开的那个 notebook 只有 2 个模型，每半张图缩到 512，能看结构，复现不了最终分数。

「MambaBlock」需要说明一下。[代码](https://www.kaggle.com/code/mayukh18/dinov3-no-tta-postprocess)里它是这样的：

```python
x = self.norm(x)
x = x * torch.sigmoid(self.gate(x))                   # 门控
x = self.dwconv(x.transpose(1, 2)).transpose(1, 2)    # 核为 5 的逐通道一维卷积
return shortcut + self.drop(self.proj(x))
```

里面没有状态空间模型，和 Mamba 只有名字上的关系。它做的事是让相邻的 token 互相看一眼，外加一个门。

### 6.3 一个反直觉的 CV 发现

作者一个月后就不看 CV 了，"I gave up on CV scores and solely trusted LB scores"。原因是不管怎么切，总有一两折在 LB 上特别好，一两折特别差。作者的对策是不挑折：每种结构训出来的所有折都放进融合。

不过作者试过的第二种分折办法很有意思：

1. 用图像 embedding 聚成 50 类，同一类的图不跨折，防止相似图泄漏；同时按加权总目标切成 10 档分层。
2. 每张验证图算一下到最近 5 张训练图的平均距离，每一折按这个距离对半切，近的一半叫 easy，远的一半叫 hard。

照理说 hard 更像没见过的测试集，应该更有参考价值。结果**正好相反**，和 LB 走势一致的是 easy。

作者的猜测是，测试集里的难样本谁都做不好，不如把简单的做到极致。我的理解（推断）接近：hard 样本的误差主要来自照片里看不见的东西，比如压在绿草下面的枯草，在这上面比模型，比的是运气。另外每折的 hard 只有三十多张，分数本身就抖得厉害。

### 6.4 后处理

「Clover × 0.8；Dead 大于 20 乘 1.1，小于 10 乘 0.9」这组数字就是第 3 名在 1 月 18 日公开的，[第 1 名](/posts/csiro-biomass-06/)和[第 4 名](/posts/csiro-biomass-05/)后来用的是同一组。

Dead 为什么两头往外拉？作者的观察是，所有模型对枯草都猜得保守，往平均值靠，真实值更分散。

代码里缩放之后没有重算 GDM 和 Total。占权重 0.8 的三类行（Green、GDM、Total）不动，只改各占 0.1 的 Clover 和 Dead，风险小，收益也小：作者说 public 涨了不到 0.01。最终提交在这三条上又扩展了一点，没写加了什么。TTA 让 LB 变差，所以关掉了；作者觉得增强够重、融合够大，本来也不需要它。

## 7. 一份已经移出榜单的方案

[这份 writeup](https://www.kaggle.com/competitions/csiro-biomass/discussion/670677) 标题写的是第 4 名，作者在评论里说队伍被移除了。原因我不清楚，分数也只有作者自报的两位小数，这里只看技术。代码在 [GitHub](https://github.com/Jatin-Mehra119/Kaggle-CSIRO-4th-Position-Solution-) 上，README 里仍然写着第 4 名，别和榜单上真正的[第 4 名](/posts/csiro-biomass-05/)搞混。

**用辅助模型补上测试时没有的字段。** 主模型同时吃照片和真实的 NDVI、高度，测试时这两个数没有，就让辅助模型从照片里猜：

```
训练主模型     照片 + 真实 NDVI、高度 ──▶ 五个目标
训练辅助模型   照片 ──▶ NDVI、高度        （从主模型的权重开始训）
推理           照片 ──▶ 辅助模型 ──▶ 猜出的 NDVI、高度 ──┐
               照片 ─────────────────────────────────────┴──▶ 主模型 ──▶ 五个目标
```

关键在括号里那句。评论区有人说自己直接训练模型预测高度和 NDVI，没有成功。这位作者先让主干学会估重量，再去学高度，就能学会了。自报两边各 +0.01，比的是推理时这两个数都填均值的版本。

**手工裁掉训练图边缘的纸板。** 自报从 0.74 / 0.64 到 0.75 / 0.65，测试图没有处理。第 2 名用裸土图解决的是同一个问题。

## 8. 文章和代码对不上的地方

| 文章 | 代码或榜单 |
|---|---|
| 第 2 名：表格里加了后处理的 public 是 0.77839 | 正文和榜单都是 0.77937 |
| 第 2 名：最好的单模型 private 0.67156 | 模型表里没有这一行，结构相同的那行是 0.66569 |
| 第 2 名：第二种输入尺寸写的是 1024×1024 | 模型表和代码里都是 1280×1280 |
| 第 2 名：热力图一个像素对应 16×16 的小块 | 代码里又放大了 4 倍，一个像素对应 4×4 |
| 第 2 名：逐层设置学习率 | 只分了主干和头两组 |
| 第 2 名：合成图的概率是 25%（评论里说的） | 公开的训练代码里都是 0.2 |
| 第 2 名：模型表里「DPT、2 块、ViT-L」没有特别说明 | 仓库的 README 写明它也分目标选了 epoch，分数相同 |
| 第 2 名：挑了一个让各折分布接近的种子 | 公开的切分 notebook 直接用 42，看不到挑的过程 |
| 第 3 名：ConvNeXt 作为第二个主干 | 代码在通道上取了平均，留下的是 16×16 的激活强度图，不是常规的语义特征。作者没有说是不是有意的 |

## 9. 我会带走什么

1. **动手前先把任务换个说法。** 第 1 名看成人群计数，第 2 名看成密度估计。换了说法，才想得到去借分档、密度图这些现成的做法。
2. **合成数据做回归，图和标签要一起变。** 先当成无标签的外部数据，再考虑怎么打标签。
3. **杂物不一定要抹掉。** 放几张标签为 0 的负样本，成本更低。
4. **多目标任务，每个目标分开选 epoch。**
5. **一种增强好不好，先问总量变不变。** 竖条重排、左右互换都是严格不变的，可以放心用。
6. **拿不准的后处理，两份提交一份加一份不加。**
