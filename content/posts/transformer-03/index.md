---
title: "Transformer 架构深度解析"
date: 2026-12-13T13:25:00+09:00
draft: false
categories: [概念笔记]
series: ["Transformer"]
weight: 3
topics: ["LLM"]
tags: ["Transformer", "注意力机制", "NLP"]
summary: "Transformer 核心组件回顾，以及训练与推理模式、Encoder-Only / Decoder-Only / Conformer 等架构变体和演进路线。"
hiddenInHomeList: true
---

Transformer 是一种基于**自注意力机制**的深度学习架构，最初由 Vaswani 等人在 2017 年的论文 "Attention Is All You Need" 中提出。它摒弃了传统的循环或卷积结构，完全依赖注意力机制来捕获序列中的长距离依赖关系，成为现代 NLP（如 GPT、BERT、LLaMA）和语音领域（如 Conformer）的基础架构。

本文档以**一条数据从输入到输出的完整旅程**为主线，逐层拆解 Transformer 对数据做了什么。每一步都标注了张量形状变化，方便对照代码实现。

## 一、全局数据流

从原始文本到最终输出概率的端到端管道：

```
原始文本
    ↓
Tokenizer → [seq_len]
    ↓
Token Embedding → [seq_len, d_model]
    ↓
Positional Encoding → [seq_len, d_model]
    ↓
------------------------------------------
| Multi-Head Self-Attention              |
|     ↓ [seq_len, d_model]              |
| Add & LayerNorm → [seq_len, d_model]  |
|                                         |
| Feed-Forward Network                   |
|     ↓ [seq_len, d_model]              |
| Add & LayerNorm → [seq_len, d_model]  |
------------------------------------------
    ↓ × N 层堆叠
Layer Norm（可选） → [seq_len, d_model]
    ↓
输出层（LM Head / Classifier）
    ↓
Softmax → [seq_len, vocab_size] 或 [num_classes]
```

## 二、核心组件详解

### 2.1 Tokenizer

Tokenizer 是数据流的起点，将原始文本切分为离散的 token ID。

**类型**：
- **BPE（Byte Pair Encoding）**：从字符级别开始，迭代合并最频繁的字节对，GPT 系列使用
- **WordPiece**：基于最大似然合并子词单元，BERT 使用
- **SentencePiece**：不依赖空格分割，直接处理原始文本，LLaMA 使用

**输出**：形状为 `[seq_len]` 的整数序列，每个整数代表一个 token 的索引。

### 2.2 Token Embedding

Token Embedding 是一个可学习的查找表，将离散的 token ID 映射为连续的稠密向量。

**计算**：
```
Embedding = W_embedding[token_id]
```
其中 $W_{embedding} \in \mathbb{R}^{V \times d_{model}}$，$V$ 是词汇表大小，$d_{model}$ 是模型维度。

**输出**：形状 `[seq_len, d_model]`。

### 2.3 Positional Encoding

位置编码 向模型注入位置信息，打破自注意力机制的置换不变性。

**为什么需要**：自注意力（Self-Attention）不关心输入 token 的顺序。为模型注入位置信息，使模型能够利用序列的顺序信息。

**主要变体**：
1. **正弦余弦编码**（原始 Transformer）：
   $$
   PE_{(pos, 2i)} = \sin(pos / 10000^{2i / d_{model}})
   $$
   $$
   PE_{(pos, 2i+1)} = \cos(pos / 10000^{2i / d_{model}})
   $$

2. **可学习位置编码**（BERT）：
   - 将位置编码作为可学习参数，与输入数据一起训练

3. **RoPE**（LLaMA，当前主流）：
   - 在计算注意力分数时，通过旋转矩阵将位置信息编码到 Q 和 K 中
   - 优势：相对位置感知、可外推到更长的序列

**输出**：形状 `[seq_len, d_model]`，与 Embedding 相加。

### 2.4 Multi-Head Self-Attention

多头注意力 是 Transformer 的核心机制，通过 QKV 映射和缩放点积注意力捕获 token 间的依赖关系。

**计算流程**：
1. **QKV 映射**：通过三个权重矩阵将输入 $X$ 映射为查询 $Q$、键 $K$、值 $V$
   $$
   Q = XW^Q, \quad K = XW^K, \quad V = XW^V
   $$

2. **拆分多头**：将 $Q, K, V$ 切分为 $h$ 个头
   $$
   Q_i, K_i, V_i \in \mathbb{R}^{seq\_len \times d_k}, \quad d_k = d_{model} / h
   $$

3. **缩放点积注意力**（每个头独立计算）
   $$
   \text{Attention}(Q_i, K_i, V_i) = \text{softmax}\left(\frac{Q_i K_i^T}{\sqrt{d_k}}\right) V_i
   $$

4. **拼接与投影**：将所有头的输出拼接，通过输出权重矩阵 $W^O$ 映射回 $d_{model}$ 维度

**关键参数**：
- $d_k$：缩放因子，防止 Softmax 进入梯度极小区域。随着维度 $d_k$ 增大，点积值也会增大，除以 $\sqrt{d_k}$ 保持方差恒定
- $h$：注意力头数，Conformer 消融实验发现 16 头最优

### 2.5 Add & LayerNorm

**残差连接（Residual Connection）**：将子层输入直接加到输出上，缓解深层网络梯度消失：
$$
\text{Output} = x + \text{Sublayer}(x)
$$

**Layer Normalization**：在隐藏维度上进行归一化，稳定训练。两种放置位置：

| 风格 | 位置 | 特点 |
|------|------|------|
| **Post-Norm**（原始 Transformer） | 子层之后 | 需要学习率热身（warmup） |
| **Pre-Norm**（GPT-2, LLaMA，当前主流） | 子层之前 | 训练更稳定，无需 warmup |

**输出**：形状 `[seq_len, d_model]`。

### 2.6 Feed-Forward Network

Feed-Forward Network 对每个 token 位置独立进行非线性变换，是模型参数量的主要组成部分。

**结构**：
```
FFN(x) = W_2 * activation(W_1 * x + b_1) + b_2
```

**激活函数演进**：
1. **ReLU**（原始 Transformer）
2. **GELU**（GPT, BERT）：$\text{GELU}(x) = x \cdot \Phi(x)$，其中 $\Phi(x)$ 是标准正态分布的 CDF
3. **SwiGLU**（LLaMA，当前主流）：$\text{SwiGLU}(x) = (\text{Swish}(xW) \odot xV)W_o$，其中 $\text{Swish}(x) = x \cdot \sigma(x)$

**对比**：Conformer 的消融实验证明 Swish 优于 ReLU。

**输出**：形状 `[seq_len, d_model]`。

## 三、完整 Transformer 块

一个 Transformer 层（或者块）的标准结构：

```
输入 x

    ↓
Multi-Head Self-Attention
    Residual Connection (Add)
    Layer Normalization

    ↓
Feed-Forward Network
    Residual Connection (Add)
    Layer Normalization

    ↓
输出
```

## 四、训练与推理

### 4.1 训练模式

因果掩码（Causal Mask）确保自回归生成中的因果性。

### 4.2 推理模式

自回归生成，每次预测下一个 token。

### 4.3 输出层

语言模型预测与分类任务。

## 五、架构变体

### 5.1 Encoder-Only
如 BERT，用于理解任务。

### 5.2 Decoder-Only
如 GPT、LLaMA，用于生成任务。

### 5.3 Encoder-Decoder
如原始 Transformer，用于序列到序列任务（如翻译）。

### 5.4 Conformer

Conformer 在 Encoder 中引入卷积模块，适用于语音领域。其核心设计包括：

1. **Macaron 风格三明治结构**：双 FFN 夹住 MHSA 和卷积模块
2. **卷积模块**：包含门控机制和深度可分离卷积
3. **相对位置编码**：来自 Transformer-XL，增强对序列长度变化的鲁棒性

数学表达式：
```
x̃_i = x_i + ½ FFN(x_i)
x'_i = x̃_i + MHSA(x̃_i)
x''_i = x'_i + Conv(x'_i)
y_i = Layernorm(x''_i + ½ FFN(x''_i))
```

## 六、关键演进路线图

```
原始 Transformer (2017)
├── Positional Encoding: Sinusoidal → Learnable → RoPE
├── Normalization: Post-Norm → Pre-Norm
├── Activation: ReLU → GELU → SwiGLU
└── Modifications:
    ├── BERT (2018): Encoder-Only, Masked LM
    ├── GPT (2018): Decoder-Only, Autoregressive
    ├── Conformer (2020): Encoder + Convolution
    └── LLaMA (2023): RoPE + SwiGLU + Pre-Norm (RMSNorm)
```

## 七、关键维度速查表

| 符号 | 含义 | 典型值 |
|------|------|--------|
| $V$ | 词汇表大小 | 16K - 128K (T5: 32K, GPT: 50K) |
| $d_{model}$ | 模型维度 | 512 - 12288 (BERT-base: 768, GPT-3: 12288) |
| $h$ | 注意力头数 | 8 - 96 (BERT-base: 12, GPT-3: 96) |
| $d_k$ | 每头维度 | 64 - 128 (一般为 $d_{model}/h$) |
| $d_{ff}$ | FFN 中间维度 | 2048 - 49152 (一般为 $4\times d_{model}$) |
| $N$ | 层数 | 6 - 96 (BERT-base: 12, GPT-3: 96) |
| $seq\_len$ | 序列长度 | 512 - 8192+ |

## 更新记录

- 2026-12-13：更正演进路线图中的 LLaMA 一行。原文写有 “Weight Tying”，但 LLaMA 的输出层**不与**嵌入层共享权重（[HuggingFace 上 LLaMA-7B 的配置](https://huggingface.co/huggyllama/llama-7b/blob/main/config.json)中 `tie_word_embeddings: false`），并补充其 Pre-Norm 使用 RMSNorm。
