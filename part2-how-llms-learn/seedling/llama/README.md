# seedling-124m-llama

A Llama 3-style language model of about 124M parameters, written from the ground up in PyTorch and trained on
the same 20 billion tokens of FineWeb and FineWeb-Edu, in the same order and with the same seed, as
[seedling-124m-gpt2](../gpt2). Only the architecture differs. It accompanies the Seedling chapter on
[psychometrics.ai](https://psychometrics.ai/llm-training).

## What changes from seedling-124m-gpt2

Each change is written from its original paper; together they make up the Llama 3 recipe (Touvron et al., 2023;
Grattafiori et al., 2024).

| | seedling-124m-gpt2 | seedling-124m-llama |
|---|---|---|
| Normalisation | LayerNorm | RMSNorm (Zhang & Sennrich, 2019) |
| Positions | Learned position embeddings | Rotary position embeddings, base 500,000 (Su et al., 2021) |
| Feed-forward layer | GELU MLP, 3,072 wide | SwiGLU, 2,432 wide (Shazeer, 2020) |
| Attention | 12 heads | 12 query heads sharing 4 key/value heads (Ainslie et al., 2023) |
| Bias terms | Yes | None |
| Parameters | 124.5M (85.1M excluding embeddings) | 124.8M (86.1M excluding embeddings) |

Unchanged: 12 layers, 768 dimensions, 1,024-token context, pre-normalisation, the output layer tied to the input
embedding (as in Llama 3.2 1B and 3B), the tokenizer, the data and its order, seed 1974, and the settings of GPT-3
Small (Brown et al., 2020, Table 2.1).

## Results

| | |
|---|---|
| Training data | FineWeb + FineWeb-Edu, half each (Penedo et al., 2024); each token seen once |
| Training tokens | 20B (76,293 steps of 262,144 tokens) |
| Best validation loss | 3.128 (perplexity 22.828) on held-out FineWeb + FineWeb-Edu (seedling-124m-gpt2: 3.150) |
| WikiText-2 bits per byte | .951 (seedling-124m-gpt2: .956; GPT-2 small: .977) |
| Hardware and time | 1× NVIDIA A100 SXM 80GB, 31.5 h of training |
| Training cost | US$70.03 |

Tests against six open models are in [`../eval`](../eval). The full summary, with samples from each stage of
training, is in `figures/summary.md`.

Copies of the model were kept at 10M, 30M, 100M, 300M, 1B, 3B, 7B, 10B and 15B tokens, plus the untrained and
final models. The run passed the 7B and 15B points rounded to six significant figures, so those two copies were
kept one step (262,144 tokens) after seedling-124m-gpt2's: steps 26,703 and 57,221, against 26,702 and 57,220.
`training.py` now passes them exactly.

| File | What it does | Book chapter |
|---|---|---|
| `config.py` | All settings: model shape, batch size, learning rate, token budget | |
| `tokenization.py` | The tokenizer and the FineWeb + FineWeb-Edu token stream (as in seedling-124m-gpt2) | Tokenization |
| `forward_pass.py` | The model: embeddings, RoPE, grouped-query attention, SwiGLU, RMSNorm, residuals, tied output layer | How LLMs learn (2 of 4): Forward pass |
| `optimization.py` | AdamW and the learning rate schedule | How LLMs learn (4 of 4): Optimization |
| `training.py` | The training loop: loss, back propagation, updates, validation, checkpoints, logging | How LLMs learn (3 of 4): Back propagation |
| `generation.py` | Generates text from a trained model | |
| `plots.py` | Draws the figures of the training run | |
| `cloud_run_llama.sh` | Runs training, figures and tests on a rented GPU, on seedling-124m-gpt2's token stream | |

## Starting-weight seeds

The same model trained three more times from new starting weights (seeds 2012, 2015 and 2026), with the same data, data order and settings. Each folder holds the exact code of its run and keeps 87 checkpoints, including the original 11. Run one with `RATE=<price per hour> DATA=<data folder> bash run.sh`.

| Folder | Model | Validation loss | WikiText-2 bits per byte | Training cost |
|---|---|---|---|---|
| [`seedling-124m-llama-seed2012`](seedling-124m-llama-seed2012) | [seedling-124m-llama-seed2012](https://huggingface.co/psychometrics-ai/seedling-124m-llama-seed2012) | 3.127 | .951 | US$67.52 |
| [`seedling-124m-llama-seed2015`](seedling-124m-llama-seed2015) | [seedling-124m-llama-seed2015](https://huggingface.co/psychometrics-ai/seedling-124m-llama-seed2015) | 3.128 | .952 | US$68.31 |
| [`seedling-124m-llama-seed2026`](seedling-124m-llama-seed2026) | [seedling-124m-llama-seed2026](https://huggingface.co/psychometrics-ai/seedling-124m-llama-seed2026) | 3.125 | .951 | US$65.80 |

## Files from the training run

| Path | Contents |
|---|---|
| `data/tokenizer/` | The tokenizer (`vocab.json`, `merges.txt`; the same as seedling-124m-gpt2's), needed to use the model |
| `runs/small/run.json` | Settings of the run |
| `runs/small/metrics.jsonl` | Training loss, learning rate and gradient norm at every step |
| `runs/small/evals.jsonl` | Validation loss every 250 steps, loss by position and text samples |
| `runs/small/attention/` | Attention weights for one sentence every 250 steps (used for the attention figure) |
| `runs/small/train_llama.log` | Training log |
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
```

On a rented GPU (A100 or H100) with the token stream already built, `bash cloud_run_llama.sh 2.22` checks that the
stream matches seedling-124m-gpt2's, then trains, draws the figures and runs the tests in the background (2.22 is
the hourly price, used for the cost figure). If training stops, `python training.py --size small --resume`
continues from the last checkpoint. On a GPU with less memory, lower `--micro-batch` (e.g. 8); the number of
tokens per update stays the same.

## References

Ainslie, J., Lee-Thorp, J., de Jong, M., Zemlyanskiy, Y., Lebrón, F., & Sanghai, S. (2023). GQA: Training generalized multi-query transformer models from multi-head checkpoints. arXiv:2305.13245.

Brown, T. B., et al. (2020). Language models are few-shot learners. arXiv:2005.14165.

Grattafiori, A., et al. (2024). The Llama 3 herd of models. arXiv:2407.21783.

Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., & Wolf, T. (2024). The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557.

Shazeer, N. (2020). GLU variants improve transformer. arXiv:2002.05202.

Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). RoFormer: Enhanced transformer with rotary position embedding. arXiv:2104.09864.

Touvron, H., et al. (2023). LLaMA: Open and efficient foundation language models. arXiv:2302.13971.

Zhang, B., & Sennrich, R. (2019). Root mean square layer normalization. arXiv:1910.07467.

## Licence

Released under the MIT License. Please cite: Guenole, N. (2025). *Psychometrics.ai: Transforming Behavioral Science with Machine Learning*. https://psychometrics.ai.
