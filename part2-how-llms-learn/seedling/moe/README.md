# seedling-326m-a124m-moe

A mixture-of-experts version of [seedling-124m-llama](../llama): the same Llama 3-style code with each layer's
feed-forward layer replaced by 8 experts, of which each token uses 2. It has 326.6 million parameters in total and
124.8 million active per token, the size of seedling-124m-llama. It is trained on the same 20 billion tokens of
FineWeb and FineWeb-Edu, in the same order and with the same seed, as [seedling-124m-gpt2](../gpt2),
seedling-124m-llama and [seedling-124m-llama-deep](../llama-deep). Only the feed-forward layer differs from
seedling-124m-llama. It accompanies the Seedling chapter on [psychometrics.ai](https://psychometrics.ai/llm-training).

## What changes from seedling-124m-llama

Each layer's SwiGLU feed-forward layer becomes a sparse mixture of experts (Shazeer et al., 2017; Fedus et al., 2022),
laid out as in Mixtral (Jiang et al., 2024). A router scores the 8 experts for each token, sends the token to the 2
with the highest probability and adds their outputs, weighted by the router's probabilities renormalised over the
two. Each expert is a SwiGLU layer of half the Llama width (1,216), so every token passes through the same
feed-forward width as in seedling-124m-llama (2 × 1,216 = 2,432). A load-balancing loss (Fedus et al., 2022), with
weight 0.01 (Muennighoff et al., 2024), is added to the training loss to keep the experts evenly used.

| | seedling-124m-llama | seedling-326m-a124m-moe |
|---|---|---|
| Feed-forward layer | One SwiGLU layer of width 2,432 | 8 SwiGLU experts of width 1,216; each token uses 2 |
| Parameters | 124.8M (86.1M excluding embeddings) | 326.6M in total (287.9M excluding embeddings); 124.8M active per token (86.2M excluding embeddings) |
| Load-balancing loss | None | Weight 0.01 |

Unchanged: 12 layers of 768 dimensions, RMSNorm, rotary position embeddings (base 500,000), grouped-query attention
(12 query heads sharing 4 key/value heads), no bias terms, the output layer tied to the input embedding, the
1,024-token context, the tokenizer, the data and its order, seed 1974, and the settings of GPT-3 Small (Brown et al.,
2020, Table 2.1), including the peak learning rate.

## Results

| | |
|---|---|
| Training data | FineWeb + FineWeb-Edu, half each (Penedo et al., 2024); each token seen once |
| Training tokens | 20B (76,293 steps of 262,144 tokens) |
| Best validation loss | 2.994 (perplexity 19.975) on held-out FineWeb + FineWeb-Edu (seedling-124m-llama-deep: 3.105; seedling-124m-llama: 3.128; seedling-124m-gpt2: 3.150) |
| WikiText-2 bits per byte | .907 (seedling-124m-llama-deep: .945; seedling-124m-llama: .951; seedling-124m-gpt2: .956; GPT-2 small: .977) |
| Hardware and time | 1× NVIDIA H100 SXM 80GB, 27.1 h of training |
| Training cost | US$119.80 |

Tests against six open models are in [`../eval`](../eval). The full summary, with samples from each stage of
training, is in `figures/summary.md`.

Copies of the model were kept at 10M, 30M, 100M, 300M, 1B, 3B, 7B, 10B and 15B tokens, plus the untrained and
final models, at the same steps as seedling-124m-gpt2's.

| File | What it does | Book chapter |
|---|---|---|
| `config.py` | All settings: model shape, number of experts, batch size, learning rate, token budget | |
| `tokenization.py` | The tokenizer and the FineWeb + FineWeb-Edu token stream (as in seedling-124m-gpt2) | Tokenization |
| `forward_pass.py` | The model: embeddings, RoPE, grouped-query attention, router and SwiGLU experts, load-balancing loss, RMSNorm, residuals, tied output layer | How LLMs learn (2 of 4): Forward pass |
| `optimization.py` | AdamW and the learning rate schedule | How LLMs learn (4 of 4): Optimization |
| `training.py` | The training loop: loss, back propagation, updates, validation, checkpoints, logging | How LLMs learn (3 of 4): Back propagation |
| `generation.py` | Generates text from a trained model | |
| `plots.py` | Draws the figures of the training run | |
| `convert_to_hf.py` | Saves a trained model in Hugging Face's Mixtral format, so it loads with `AutoModelForCausalLM` | |
| `cloud_run_moe.sh` | Runs training, figures, conversion and tests on a rented GPU, on seedling-124m-gpt2's token stream | |

## Starting-weight seeds

The same model trained three more times from new starting weights (seeds 2012, 2015 and 2026), with the same data, data order and settings. Each folder holds the exact code of its run and keeps 87 checkpoints, including the original 11. Run one with `RATE=<price per hour> DATA=<data folder> bash run.sh`.

| Folder | Model | Validation loss | WikiText-2 bits per byte | Training cost |
|---|---|---|---|---|
| [`seedling-326m-a124m-moe-seed2012`](seedling-326m-a124m-moe-seed2012) | [seedling-326m-a124m-moe-seed2012](https://huggingface.co/psychometrics-ai/seedling-326m-a124m-moe-seed2012) | 2.990 | .908 | US$117.41 |
| [`seedling-326m-a124m-moe-seed2015`](seedling-326m-a124m-moe-seed2015) | [seedling-326m-a124m-moe-seed2015](https://huggingface.co/psychometrics-ai/seedling-326m-a124m-moe-seed2015) | 2.999 | .909 | US$116.68 |
| [`seedling-326m-a124m-moe-seed2026`](seedling-326m-a124m-moe-seed2026) | [seedling-326m-a124m-moe-seed2026](https://huggingface.co/psychometrics-ai/seedling-326m-a124m-moe-seed2026) | 2.992 | .907 | US$116.88 |

## Files from the training run

| Path | Contents |
|---|---|
| `data/tokenizer/` | The tokenizer (`vocab.json`, `merges.txt`; the same as seedling-124m-gpt2's), needed to use the model |
| `runs/small/run.json` | Settings of the run |
| `runs/small/metrics.jsonl` | Training loss, learning rate and gradient norm at every step |
| `runs/small/evals.jsonl` | Validation loss every 250 steps, loss by position and text samples |
| `runs/small/attention/` | Attention weights for one sentence every 250 steps (used for the attention figure) |
| `runs/small/train_moe.log` | Training log |
| `figures/` | Figures of the run and `summary.md` |

`python plots.py --run-dir runs/small` redraws the figures from these files (the prompt tree also needs the saved
models). The training data and model weights are not included.

## Run it

```bash
pip install -r requirements.txt

python tokenization.py --source fineweb-mix --tokens 40e9   # the same token stream as seedling-124m-gpt2, about 80 GB
python training.py --size small                             # trains on the first 20B tokens, writes runs/small/
python plots.py --run-dir runs/small
python generation.py --checkpoint runs/small/best.pt --prompt "The sky is"
python convert_to_hf.py --checkpoint runs/small/best.pt --out hf/seedling-326m-a124m-moe --check
```

On a rented GPU with the token stream already built, `bash cloud_run_moe.sh 4.42` checks that the stream matches
seedling-124m-gpt2's, then trains, draws the figures, converts the model and runs the tests in the background (4.42
is the hourly price, used for the cost figure). If training stops, `python training.py --size small --resume`
continues from the last checkpoint. On an H100 the experts run as one grouped matrix multiplication in bfloat16; on other GPUs
they run padded to the same number of tokens per expert, in 32-bit precision, more slowly.

## References

Brown, T. B., et al. (2020). Language models are few-shot learners. arXiv:2005.14165.

Fedus, W., Zoph, B., & Shazeer, N. (2022). Switch transformers: Scaling to trillion parameter models with simple and efficient sparsity. *Journal of Machine Learning Research, 23*(120), 1–39.

Jiang, A. Q., et al. (2024). Mixtral of experts. arXiv:2401.04088.

Muennighoff, N., et al. (2024). OLMoE: Open mixture-of-experts language models. arXiv:2409.02060.

Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., & Wolf, T. (2024). The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557.

Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously large neural networks: The sparsely-gated mixture-of-experts layer. arXiv:1701.06538.

## Licence

Released under the MIT License. Please cite: Guenole, N. (2025). *Psychometrics.ai: Transforming Behavioral Science with Machine Learning*. https://psychometrics.ai.
