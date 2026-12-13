---
title: "Transformer 数据流全解析"
date: 2026-12-13T13:25:00+09:00
draft: false
categories: [概念笔记]
series: ["Transformer"]
weight: 2
topics: ["LLM"]
tags: ["Transformer", "注意力机制", "NLP"]
summary: "同一条主线的另一版笔记：Tokenizer、Embedding、位置编码、多头注意力、残差与 LayerNorm、FFN、输出层的数据流与形状。"
hiddenInHomeList: true
---

> 本笔记以一条数据从输入到输出的完整旅程为主线，拆解 Transformer 每一层对数据做了什么。

---

## 0. 全局数据流总览

```
原始文本
  │
  ▼
Tokenizer  ──→  token_ids: [101, 2023, 3456, ...]
  │
  ▼
Token Embedding + Positional Encoding  ──→  X: (batch, seq_len, d_model)
  │
  ▼
┌─────────────────── Encoder Block × N ───────────────────┐
│  Multi-Head Self-Attention                               │
│    ├─ Linear 映射 → Q, K, V                              │
│    ├─ Scaled Dot-Product Attention                       │
│    └─ Concat + Linear 投影                               │
│  Add & LayerNorm                                         │
│  Feed-Forward Network (FFN)                              │
│  Add & LayerNorm                                         │
└──────────────────────────────────────────────────────────┘
  │
  ▼
最终 Linear + Softmax  ──→  输出概率分布 / 分类结果
```

---

## 1. Tokenizer — 文本 → 离散 ID

### 作用

将原始字符串切分为模型能理解的最小单元（token），并映射为整数 ID。

### 常见算法

| 算法 | 代表模型 | 特点 |
|------|---------|------|
| BPE (Byte-Pair Encoding) | GPT 系列 | 从字符级别逐步合并高频对 |
| WordPiece | BERT | 类似 BPE，但以似然为合并标准 |
| SentencePiece / Unigram | T5, LLaMA | 语言无关，直接处理原始字节流 |

### 数据变化

```
输入: "Transformer is great"
           │
      Tokenizer (以 BPE 为例)
           │
           ▼
tokens:    ["Trans", "former", " is", " great"]
token_ids: [  8291,   16354,   318,    1049   ]

形状: (batch_size, seq_len)  →  例如 (1, 4)
数据类型: int64
```

> **关键点**: Tokenizer 不是神经网络的一部分，它是纯规则 / 统计的预处理步骤。词表大小（vocab_size）通常为 32K ~ 128K。

---

## 2. Token Embedding — 离散 ID → 连续向量

### 作用

将每个 token_id 查表映射为一个 $d_{model}$ 维的稠密向量，让模型能在连续空间中学习语义。

### 实现

本质就是一个可学习的查找表（`nn.Embedding`）：

$$
\text{Embedding}(x) = W_e[x] \quad W_e \in \mathbb{R}^{V \times d_{model}}
$$

- $V$：词表大小
- $d_{model}$：模型隐藏维度（如 512、768、4096）

### 数据变化

```
token_ids: (batch, seq_len)          →  (1, 4)
              │
         Embedding 查表
              │
              ▼
embeddings:  (batch, seq_len, d_model) →  (1, 4, 512)
数据类型: float32
```

每个整数 ID 被替换为一个 512 维的浮点向量。

---

## 3. Positional Encoding — 注入位置信息

### 为什么需要

Self-Attention 本身是**置换不变的**（permutation invariant）——它不关心 token 的顺序。位置编码告诉模型"谁在前、谁在后"。

### 两种主流方案

**正弦余弦编码（原始 Transformer）**

$$
PE_{(pos, 2i)} = \sin\left(\frac{pos}{10000^{2i/d_{model}}}\right), \quad PE_{(pos, 2i+1)} = \cos\left(\frac{pos}{10000^{2i/d_{model}}}\right)
$$

- 固定不可学习，理论上可外推到任意长度

**可学习位置编码（BERT、GPT）**

- 直接学习一个 $(max\_len, d_{model})$ 的参数矩阵

**RoPE 旋转位置编码（LLaMA、Qwen）**

- 将位置信息编码为旋转矩阵，作用于 Q 和 K 上
- 具备更好的长度外推能力

### 数据变化

```
embeddings:  (1, 4, 512)
     +
PE:          (1, 4, 512)     ← 逐元素相加
     =
X:           (1, 4, 512)     ← 输入 Encoder 的最终表示
```

---

## 4. Multi-Head Self-Attention — 核心机制

这是 Transformer 最核心的部分。我们一步步拆解。

### 4.1 线性映射生成 Q、K、V

对输入 $X$ 分别做三次独立的线性变换：

$$
Q = XW^Q, \quad K = XW^K, \quad V = XW^V
$$

其中 $W^Q, W^K, W^V \in \mathbb{R}^{d_{model} \times d_{model}}$。

```
X:  (1, 4, 512)
         │
    ┌────┼────┐
    │    │    │
   W_Q  W_K  W_V      ← 三个独立的 Linear(512, 512)，无 bias
    │    │    │
    ▼    ▼    ▼
Q: (1,4,512)  K: (1,4,512)  V: (1,4,512)
```

> **直觉理解**:
> - **Q (Query)**: "我在找什么信息？"
> - **K (Key)**: "我能提供什么信息？"
> - **V (Value)**: "我实际携带的内容是什么？"

### 4.2 拆分为多头 (Multi-Head)

将 $d_{model}$ 拆成 $h$ 个头，每个头的维度为 $d_k = d_{model} / h$。

```
假设 h = 8, d_k = 512 / 8 = 64

Q: (1, 4, 512) → reshape → (1, 8, 4, 64)
K: (1, 4, 512) → reshape → (1, 8, 4, 64)
V: (1, 4, 512) → reshape → (1, 8, 4, 64)
      batch  heads seq  d_k
```

> **为什么多头**: 不同的头可以关注不同类型的关系（语法、语义、位置等），类似于 CNN 的多通道。

### 4.3 Scaled Dot-Product Attention

每个头内部独立计算注意力：

$$
\text{Attention}(Q, K, V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right) V
$$

分步拆解：

```
步骤 1: 计算注意力分数
    score = Q @ K^T
    (1, 8, 4, 64) @ (1, 8, 64, 4) = (1, 8, 4, 4)

    这是一个 4×4 的矩阵：每个 token 对所有 token 的"相关度"

步骤 2: 缩放
    score = score / sqrt(64) = score / 8.0

    防止 d_k 较大时点积值过大，导致 softmax 梯度消失

步骤 3: Mask（可选）
    Decoder 中: 将未来位置设为 -inf，确保因果性
    Padding: 将 pad token 位置设为 -inf

步骤 4: Softmax 归一化
    attn_weights = softmax(score, dim=-1)
    (1, 8, 4, 4)  ← 每行加和为 1，表示注意力权重分布

步骤 5: 加权求和
    output = attn_weights @ V
    (1, 8, 4, 4) @ (1, 8, 4, 64) = (1, 8, 4, 64)
```

### 4.4 拼接 + 输出投影

```
多头拼接:
    (1, 8, 4, 64) → reshape → (1, 4, 512)

输出投影:
    output = concat_output @ W_O     W_O ∈ R^(512×512)
    (1, 4, 512) → Linear → (1, 4, 512)
```

### 4.5 Attention 完整数据流图

```
        X (1, 4, 512)
        │
   ┌────┼────┐
  W_Q  W_K  W_V
   │    │    │
   Q    K    V          ← (1, 4, 512) 各自
   │    │    │
  reshape reshape reshape
   │    │    │
   Q    K    V          ← (1, 8, 4, 64) 各自
   │    │    │
   └─┬──┘    │
     │       │
  Q @ K^T    │
     │       │
  / sqrt(dk) │
     │       │
   softmax   │
     │       │
   attn @ V──┘
     │
  (1, 8, 4, 64)
     │
  reshape → (1, 4, 512)
     │
    W_O (线性投影)
     │
  (1, 4, 512)         ← Attention 子层输出
```

---

## 5. Add & LayerNorm — 残差连接与归一化

### 残差连接 (Residual Connection)

$$
\text{output} = X + \text{SubLayer}(X)
$$

将子层的输入直接加到输出上，缓解深层网络的梯度消失问题。

### Layer Normalization

在 $d_{model}$ 维度上做归一化，将每个 token 的表示拉回到均值为 0、方差为 1 的分布。

$$
\text{LayerNorm}(x) = \frac{x - \mu}{\sqrt{\sigma^2 + \epsilon}} \cdot \gamma + \beta
$$

### 两种风格

| 风格 | 顺序 | 代表模型 |
|------|------|---------|
| Post-Norm | SubLayer → Add → LN | 原始 Transformer |
| Pre-Norm | LN → SubLayer → Add | GPT-2、LLaMA（训练更稳定） |

### 数据变化

```
X_in:        (1, 4, 512)
attn_out:    (1, 4, 512)
     │
  X_in + attn_out  (残差连接)
     │
  LayerNorm
     │
     ▼
X_normed:    (1, 4, 512)      ← 数值稳定，分布规整
```

---

## 6. Feed-Forward Network (FFN) — 逐位置的非线性变换

### 结构

两层全连接 + 激活函数，逐 token 独立处理（position-wise）：

$$
\text{FFN}(x) = \text{Activation}(xW_1 + b_1)W_2 + b_2
$$

- $W_1 \in \mathbb{R}^{d_{model} \times d_{ff}}$，通常 $d_{ff} = 4 \times d_{model}$
- $W_2 \in \mathbb{R}^{d_{ff} \times d_{model}}$

### 激活函数的演进

| 激活函数 | 模型 |
|---------|------|
| ReLU | 原始 Transformer |
| GELU | BERT, GPT |
| SwiGLU | LLaMA, PaLM（当前主流） |

### 数据变化

```
输入:    (1, 4, 512)
            │
        Linear_1 (512 → 2048)     ← 升维，扩展表达能力
            │
        Activation (GELU / SwiGLU)
            │
        Linear_2 (2048 → 512)     ← 降维，恢复原始维度
            │
输出:    (1, 4, 512)
```

> **直觉理解**: Attention 负责"token 之间交换信息"，FFN 负责"每个 token 内部的深层加工"。FFN 的参数量通常占整个 Transformer 的 2/3。

之后再经过一次 **Add & LayerNorm**：

```
X_normed + FFN(X_normed) → LayerNorm → 最终输出 (1, 4, 512)
```

---

## 7. 堆叠 N 层 — 深度带来能力

一个 Encoder Block = Self-Attention + FFN（各带残差和 LN）。

将该 Block 重复堆叠 $N$ 次：

| 模型 | 层数 N | d_model | 参数量 |
|------|--------|---------|-------|
| Transformer-base | 6 | 512 | 65M |
| BERT-base | 12 | 768 | 110M |
| GPT-2 | 48 | 1600 | 1.5B |
| LLaMA-2 70B | 80 | 8192 | 70B |

```
X (1, 4, 512)
    │
 Block 1: Attention → Add&LN → FFN → Add&LN
    │
 Block 2: Attention → Add&LN → FFN → Add&LN
    │
   ...
    │
 Block N: Attention → Add&LN → FFN → Add&LN
    │
    ▼
最终隐藏状态 (1, 4, 512)
```

> 每一层都在"精炼"表示：浅层捕获语法和局部模式，深层捕获语义和长距离依赖。

---

## 8. 输出层 — 隐藏状态 → 最终结果

根据任务不同，输出层的处理方式不同：

### 8.1 语言模型（下一个 token 预测）

```
最终隐藏状态: (1, 4, 512)
       │
  Linear (512 → vocab_size)     ← 通常与 Embedding 权重共享 (weight tying)
       │
  logits: (1, 4, 32000)         ← 每个位置对整个词表的打分
       │
  Softmax / 采样策略
       │
  predicted_token_id: 下一个 token
```

**权重共享 (Weight Tying)**：输出层的权重矩阵 = Embedding 矩阵的转置。这在 GPT、T5 等模型中广泛使用，减少参数量并提升一致性。

### 8.2 分类任务（如 BERT）

```
最终隐藏状态: (1, 4, 768)
       │
  取 [CLS] token: (1, 768)     ← 第一个 token 的表示作为整句摘要
       │
  Linear (768 → num_classes)
       │
  Softmax
       │
  class_probabilities: (1, num_classes)
```

---

## 9. 完整数据流一览（Decoder-Only 为例）

以 GPT 风格的 Decoder-Only 模型为例，追踪一条数据的完整旅程：

```
"Hello world"
    │
    │  ① Tokenizer
    ▼
[15496, 995]                          int64, (1, 2)
    │
    │  ② Token Embedding
    ▼
[[0.12, -0.34, ...], [0.56, 0.78, ...]]   float32, (1, 2, 512)
    │
    │  ③ + Positional Encoding
    ▼
[[0.15, -0.30, ...], [0.60, 0.82, ...]]   float32, (1, 2, 512)
    │
    │  ④ × N Decoder Blocks
    │   ┌──────────────────────────────────┐
    │   │  Masked Self-Attention           │
    │   │    X → Q, K, V (线性映射)         │
    │   │    Causal Mask (防止看到未来)      │
    │   │    score → softmax → 加权V       │
    │   │    Concat → 输出投影 W_O         │
    │   │  Add & LayerNorm                 │
    │   │  FFN (升维 → 激活 → 降维)         │
    │   │  Add & LayerNorm                 │
    │   └──────────────────────────────────┘
    ▼
[[0.88, -0.12, ...], [0.43, 0.91, ...]]   float32, (1, 2, 512)
    │
    │  ⑤ 取最后一个位置 → Linear → Softmax
    ▼
[0.001, 0.003, ..., 0.02, ...]            float32, (1, 32000)
    │
    │  ⑥ argmax / sampling
    ▼
next_token_id = 318                       "is"
```

---

## 10. 关键维度速查表

| 符号 | 含义 | 典型值 |
|------|------|--------|
| $V$ | 词表大小 (vocab_size) | 32K ~ 128K |
| $d_{model}$ | 模型隐藏维度 | 512 / 768 / 4096 / 8192 |
| $h$ | 注意力头数 | 8 / 12 / 32 / 64 |
| $d_k$ | 每个头的维度 ($d_{model}/h$) | 64 / 128 |
| $d_{ff}$ | FFN 中间层维度 ($4 \times d_{model}$) | 2048 / 3072 / 11008 |
| $N$ | 堆叠层数 | 6 / 12 / 32 / 80 |
| $seq\_len$ | 序列长度 | 512 / 2048 / 8192 / 128K |

---

## 参考资料

- Vaswani et al., *Attention Is All You Need* (2017)
- Jay Alammar, *The Illustrated Transformer*
- Andrej Karpathy, *Let's build GPT from scratch*

## 更新记录

- 2026-12-13：更正 "Transformer is great" 的 token id。原文写的是 `[1285, 6624, 318, 1049]`，用 GPT-2 分词器（tiktoken `gpt2`）实测为 `[8291, 16354, 318, 1049]`。
