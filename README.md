<img width="115" height="180" alt="Psychometrics.ai book cover" src="https://github.com/user-attachments/assets/93576aed-66b1-4e62-acfd-c03e72a7e0fb" />

# Psychometrics.ai: code for the book

I am a psychologist interested in how artificial intelligence can improve psychometric assessment. This repository holds the code for my free online book, [psychometrics.ai](https://psychometrics.ai). The aim is to understand modern AI systems through the lens of psychological measurement and to show how they can be used for measurement of people and of AI systems themselves.

![How transformers are used across the life of a test](images/assessment-lifecycle.png)

The folders follow the six parts of the book. Each one links to the chapter it belongs to.

## Part 1: AI foundations

| Code | What it does | Chapter |
|---|---|---|
| [`encoder-minilm`](part1-foundations/encoder-minilm) | Decoupled reconstruction of the MiniLM sentence encoder, matched to the official model to high decimal precision | [Encoder architectures](https://psychometrics.ai/encoder-architectures) |
| [`decoder-gpt2`](part1-foundations/decoder-gpt2) | Decoupled reconstruction of the GPT-2 small decoder, matched to the official model to high decimal precision | [Decoder architectures](https://psychometrics.ai/decoder-architectures) |

## Part 2: How LLMs learn

| Code | What it does | Chapter |
|---|---|---|
| [`forward-pass`](part2-how-llms-learn/forward-pass) | Every number in the forward pass of a one-block GPT-2 style model, worked by hand and checked in code | [Forward pass](https://psychometrics.ai/toc/llms-forward-pass) |
| [`back-propagation`](part2-how-llms-learn/back-propagation) | The matching backward pass, checked against PyTorch autograd | [Back propagation](https://psychometrics.ai/llms-backpropagation) |
| [`optimization`](part2-how-llms-learn/optimization) | Weight updates with plain SGD, and the loss over 100 steps | [Optimization](https://psychometrics.ai/optimization) |
| [`seedling`](part2-how-llms-learn/seedling) | Seedling, an LLM written from the ground up (see below) | [Seedling](https://psychometrics.ai/llm-training) |

**Seedling** is a suite of language models written from scratch in PyTorch for psychometric interpretability research. Every model uses about 124 million parameters per token and is trained identically, on the same data in the same order with the same tokenizer, so only the architecture differs. Each architecture is trained from four starting-weight seeds (1974, 2012, 2015 and 2026), which shows how much results vary with the starting weights alone. The suite includes `seedling-124m-gpt2`, `seedling-124m-llama`, `seedling-124m-llama-deep`, `seedling-326m-a124m-moe` and `seedling-124m-mamba`. It grew out of the original Seedling, released 7 July 2025. Model weights, with checkpoints from across training, are on [Hugging Face](https://huggingface.co/psychometrics-ai).

The seed 2012, 2015 and 2026 runs keep 87 checkpoints each, packed densely into the start of training because we expect the representation of psychological constructs to take shape early: step 0; steps 1, 2, 4, 8, 16, 32, 64 and 128 (the first 34 million tokens); every 10 million tokens to 100 million; every 25 million to 500 million; every 50 million to 1 billion; every 250 million to 3 billion; then every 500 million to 20 billion. The 11 checkpoints of the seed 1974 runs are among them. Each checkpoint is a branch of its model's Hugging Face repository, named by its training step or tokens seen (for example `step64`, `10M` or `1.25B`).

[**seedling-124m-gpt2**](part2-how-llms-learn/seedling/gpt2) (December 2026): a GPT-2-style model (LayerNorm, learned position embeddings, GELU feed-forward layer, 12 attention heads, bias terms) with 124.5 million parameters, in modular code with one file per chapter of the book. Trained four times, from starting-weight seeds 1974, 2012, 2015 and 2026, on the same 20 billion tokens of FineWeb and FineWeb-Edu in the same order, on a rented A100 for US$63.56–65.43 per run: validation loss 3.148–3.160, WikiText-2 .956–.959 bits per byte.

[**seedling-124m-llama**](part2-how-llms-learn/seedling/llama) (December 2026): a Llama 3-style model (RMSNorm, rotary position embeddings, SwiGLU, grouped-query attention, no bias terms) with 124.8 million parameters. Trained four times, from starting-weight seeds 1974, 2012, 2015 and 2026, on the same 20 billion tokens of FineWeb and FineWeb-Edu in the same order, on a rented A100 for US$65.80–68.79 per run: validation loss 3.125–3.128, WikiText-2 .951–.952 bits per byte. Only the architecture differs from seedling-124m-gpt2.

[**seedling-124m-llama-deep**](part2-how-llms-learn/seedling/llama-deep) (December 2026): seedling-124m-llama made deep and narrow, with 124.6 million parameters in 27 layers of 576 dimensions (the width and heads of MobileLLM-125M) in place of 12 layers of 768. Trained four times, from starting-weight seeds 1974, 2012, 2015 and 2026, on the same 20 billion tokens of FineWeb and FineWeb-Edu in the same order, on a rented A100 for US$89.06–90.75 per run: validation loss 3.102–3.105, WikiText-2 .942–.945 bits per byte. Only the shape differs from seedling-124m-llama.

[**seedling-326m-a124m-moe**](part2-how-llms-learn/seedling/moe) (December 2026): seedling-124m-llama with a mixture of experts, with 326.6 million parameters in total and 124.8 million active per token: each layer's feed-forward layer is replaced by 8 experts, of which each token uses 2. Trained four times, from starting-weight seeds 1974, 2012, 2015 and 2026, on the same 20 billion tokens of FineWeb and FineWeb-Edu in the same order, on a rented H100 for US$116.68–117.41 per run: validation loss 2.990–2.999, WikiText-2 .907–.909 bits per byte. Only the feed-forward layer differs from seedling-124m-llama.

[**seedling-124m-mamba**](part2-how-llms-learn/seedling/mamba) (December 2026): a Mamba-2 state space model, the only non-transformer in the suite (23 Mamba-2 blocks with RMSNorm, no attention or separate feed-forward layers, shared input and output embeddings) with 125.2 million parameters. In place of attention, each block carries a compressed running state along the text. Trained four times, from starting-weight seeds 1974, 2012, 2015 and 2026, on the same 20 billion tokens of FineWeb and FineWeb-Edu in the same order, on a rented H100 for US$164.10–198.90 per run: validation loss 3.087–3.099, WikiText-2 .940–.945 bits per byte.

![The Seedling suite (five architectures, four starting-weight seeds each) and six open models on standard benchmarks](part2-how-llms-learn/seedling/eval/figures/seedling_suite_model_comparison.png)

We have smoke tested scaled designs on GPUs (350M, 760M and 1.3B parameters for all five architectures) in [seedling-suite-dev](https://github.com/mistr3ated/seedling-suite-dev).

## Part 3: Psychometric AI methods & tools

| Code | What it does | Chapter |
|---|---|---|
| [`xai`](part3-methods-and-tools/xai) | Permutation test of which words drive an LLM's score of an interview answer | [XAI](https://psychometrics.ai/explainable-ai) |
| [`local-llm-ollama`](part3-methods-and-tools/local-llm-ollama) | Item generation with a local model (gpt-oss-20b in Ollama), contributed by Michael John Ilagan and Carl Falk | [Generating items via local LLMs](https://psychometrics.ai/local-llm-ollama) |
| [`rag-item-generation`](part3-methods-and-tools/rag-item-generation) | Retrieval augmented item generation from the IPIP item pool, with re-ranking | [RAG](https://psychometrics.ai/retrieval-augmented-generation) |
| [`zero-shot-scoring`](part3-methods-and-tools/zero-shot-scoring) | LLM scoring of the Hewlett ASAP-SAS data, re-running question 10 of Jiang and Bosch (2024) | [Zero and few-shot scoring](https://psychometrics.ai/zero-shot-llm-scoring) |

## Part 4: Psychometric AI hybrid analyses

| Code | What it does | Chapter |
|---|---|---|
| [`semantic-validity`](part4-hybrid-analyses/semantic-validity) | Moral foundations compared with personality, HDS and career anchors using embeddings | [Semantic validity](https://psychometrics.ai/semantic-validity) |
| [`semantic-item-alignment`](part4-hybrid-analyses/semantic-item-alignment) | Similarity of each moral foundations item to every foundation, with density plots and a correlation heatmap | [Semantic item alignment](https://psychometrics.ai/semantic-item-alignment) |
| [`pseudo-factor`](part4-hybrid-analyses/pseudo-factor) | Interactive sunburst plot of the moral foundations pseudo factor loadings | [Pseudo factor analysis](https://psychometrics.ai/pseudo-factor) |
| [`pseudo-alpha-omega`](part4-hybrid-analyses/pseudo-alpha-omega) | Alpha, omega and omega hierarchical computed from an embedding similarity matrix and compared with human data | [Pseudo alpha and omega](https://psychometrics.ai/toc/pseudo-alpha-omega) |
| [`pseudo-invariance`](part4-hybrid-analyses/pseudo-invariance) | Configural, metric and scalar invariance checked from embeddings before any data are collected | [Pseudo invariance](https://psychometrics.ai/toc/llms-and-psychometric-bias) |
| [`frozen-embedding-scoring`](part4-hybrid-analyses/frozen-embedding-scoring) | Seven scoring heads on frozen sentence embeddings, compared on ASAP-SAS question 10 | [Frozen embedding scoring](https://psychometrics.ai/frozen-embedding-automated-scoring) |

## Part 5: End-to-end AI psychometric modeling

| Code | What it does | Chapter |
|---|---|---|
| [`npcr`](part5-end-to-end-models/npcr) | Neural pairwise contrastive regression for essay scoring, built from the paper | [NPCR](https://psychometrics.ai/neural-pairwise-contrastive-regression-essay-scoring) |
| [`arts`](part5-end-to-end-models/arts) | Autoregressive multi-trait essay scoring with T5, built from the paper | [ArTS](https://psychometrics.ai/auto-regressive-multi-trait-scoring) |
| [`qlora-decoder-scoring`](part5-end-to-end-models/qlora-decoder-scoring) | QLoRA fine-tuning of Phi-4-mini for essay scoring | [QLoRA scoring](https://psychometrics.ai/qlora-decoder-scoring) |

## Part 6: Advanced topics and critical perspectives

| Code | What it does | Chapter |
|---|---|---|
| [`negative-control`](part6-advanced-topics/negative-control) | Pseudo factor recovery as semantic signal is replaced step by step with noise | [Negative control](https://psychometrics.ai/negative-control) |
| [`abliteration`](part6-advanced-topics/abliteration) | Removing the conscientiousness direction from a language model and measuring how its responses change | [Abliteration](https://psychometrics.ai/abliteration) |
| [`encoder-mtmm`](part6-advanced-topics/encoder-mtmm) | Correlated traits, correlated methods CFA on G50 item embeddings from two encoders | [Encoder pseudo-MTMM](https://psychometrics.ai/encoder-mtmm) |
| [`irt-review`](part6-advanced-topics/irt-review) | Coded papers, venue analysis and model-type chart for the review of IRT in machine learning | [IRT in machine learning](https://psychometrics.ai/irt-in-machine-learning-systematic-review) |

## Papers

Preprints and conference material referred to in the book are in [`papers`](papers): pseudo factor analysis from the Psychometric Society conference and EPM journal, convex hulls for Likert scoring, free text factor analysis, pseudo intercepts, vision transformers for matrix reasoning item parameters, and the July 2026 European Conference on Personality presentation.

## Licensing

Book Content: The text, examples, and educational materials in this book are shared under a Creative Commons Attribution-NonCommercial 4.0 International License (CC BY-NC 4.0). You're welcome to use the ideas, methods, and concepts in your own work, whether that's product development, internal tools, client services, or research. All I ask is that you don't sell or repackage this content as-is, and you credit psychometrics.ai when using it:

Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.

Software Code: All code examples, scripts, and software tools are licensed under the MIT License, allowing you to use, modify, and distribute them freely in both commercial and non-commercial projects.

[![License: CC BY-NC 4.0](https://img.shields.io/badge/License-CC%20BY--NC%204.0-lightgrey.svg)](https://creativecommons.org/licenses/by-nc/4.0/) [![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
