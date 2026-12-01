# LLM-Forge

A study project. I followed the book [*Build a Large Language Model (From Scratch)*](https://www.manning.com/books/build-a-large-language-model-from-scratch) by Sebastian Raschka and wrote each part in PyTorch as I read it. The design and most names come from the book and its repository, [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch). The comments and notes are my own.

The goal was to be able to read a GPT-style model in code and explain each line. It is not an original model or a reusable library.

## What is in it

| Stage | Files | What it covers |
| --- | --- | --- |
| Text data | `models/textData.ipynb`, `models/GPTDatasetV1.py`, `models/dataloader.py` | A simple tokenizer, GPT-2 byte-pair encoding with `tiktoken`, and sliding-window input and target pairs |
| Attention | `models/attentionMechanism.ipynb`, `models/MultiHeadAttention.py` | Self-attention built step by step up to multi-head attention with a causal mask. It uses linear layers, not `nn.MultiheadAttention`. |
| Model | `models/TransformerBlock.py`, `models/llmArchitecture.py`, `models/llmArchitecture.ipynb` | Layer normalization, GELU, the feed-forward layer, the Transformer block, and a decoder-only GPT model |
| Pretraining | `models/pretraining.py`, `models/pretraining.ipynb` | A next-token training loop with AdamW on a short story (`data/the-verdict.txt`), text generation with temperature and top-k, and loading the public GPT-2 weights |
| Classification fine-tuning | `models/FineTuningForClassification.ipynb` | A spam / not-spam classifier on GPT-2 weights. Most layers are frozen; the last Transformer block, the final layer norm and a new output layer are trained. |
| Instruction fine-tuning | `models/Instruction fine-tuning.ipynb` | Fine-tuning GPT-2 on the book's small instruction dataset, then scoring the answers with a local model through Ollama |
| PyTorch basics | `models/demoPytorch.ipynb` | A minimal training loop |
| Slides | `llm_slide/` | My study notes as a Slidev deck |

## What is not in it

- No learning-rate scheduler or gradient clipping. The training loop is the book's simple one.
- No LoRA or other parameter-efficient method. The classifier freezes layers instead.
- The classifier is binary, not multi-class.
- The model trained from scratch is tiny and only shows that the loop works. Useful output comes from the loaded GPT-2 weights.
- No tests and no requirements file.

## Credit

`models/gpt_download.py` is copied from the book's repository (Copyright (c) Sebastian Raschka, Apache License 2.0). The other code was typed by me while following the book, so it stays close to the original.

---

## 项目简介

这是一个学习项目。我跟着 Sebastian Raschka 的《Build a Large Language Model (From Scratch)》一书，边读边用 PyTorch 把每一部分写了一遍。设计和大部分命名来自这本书和它的仓库 [rasbt/LLMs-from-scratch](https://github.com/rasbt/LLMs-from-scratch)，注释和笔记是我自己写的。

目的是能读懂一个 GPT 结构的模型的代码，并讲清每一行在做什么。它不是原创模型，也不是可以复用的库。

**包含的内容**：文本数据处理（分词、滑动窗口取样）、从自注意力一步步写到带因果掩码的多头注意力、Transformer 块和 decoder-only 的 GPT 模型、下一个 token 预测的预训练循环（AdamW）、带 temperature 和 top-k 的文本生成、加载公开的 GPT-2 权重、垃圾短信二分类微调、指令微调。

**不包含的内容**：学习率调度和梯度裁剪；LoRA 等参数高效微调（分类微调用的是冻结大部分层）；多分类；测试和依赖清单。

**出处**：`models/gpt_download.py` 复制自原书仓库（Copyright (c) Sebastian Raschka，Apache License 2.0）。
