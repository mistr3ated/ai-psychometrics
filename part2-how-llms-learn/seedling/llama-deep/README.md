# seedling-124m-llama-deep

A deep, narrow version of [seedling-124m-llama](../llama): the same Llama 3-style code and about the same number of
parameters, arranged as 27 layers of 576 dimensions in place of 12 layers of 768. It is trained on the same
20 billion tokens of FineWeb and FineWeb-Edu, in the same order and with the same seed, as
[seedling-124m-gpt2](../gpt2) and seedling-124m-llama. Only the shape differs from seedling-124m-llama. It
accompanies the Seedling chapter on [psychometrics.ai](https://psychometrics.ai/llm-training).

## What changes from seedling-124m-llama

The width and heads are those of MobileLLM-125M (Liu et al., 2024), which found that at this
size a deeper, narrower model does better than a wider, shallower one. MobileLLM-125M has 30 layers; this model has
27, so that with Seedling's larger vocabulary (50,304 tokens) it stays the size of seedling-124m-llama. The SwiGLU
width is 8/3 of the model width (1,536), the usual ratio for SwiGLU (Shazeer, 2020).

| | seedling-124m-llama | seedling-124m-llama-deep |
|---|---|---|
| Layers | 12 | 27 |
| Width | 768 | 576 |
| Attention | 12 query heads sharing 4 key/value heads | 9 query heads sharing 3 key/value heads |
| Head size | 64 | 64 |
| SwiGLU width | 2,432 | 1,536 |
| Parameters | 124.8M (86.1M excluding embeddings) | 124.6M (95.6M excluding embeddings) |

Unchanged: RMSNorm, rotary position embeddings (base 500,000), SwiGLU, grouped-query attention, no bias terms,
the output layer tied to the input embedding, the 1,024-token context, the tokenizer, the data and its order,
seed 1974, and the settings of GPT-3 Small (Brown et al., 2020, Table 2.1), including the peak learning rate.

## Results

| | |
|---|---|
| Training data | FineWeb + FineWeb-Edu, half each (Penedo et al., 2024); each token seen once |
| Training tokens | 20B (76,293 steps of 262,144 tokens) |
| Best validation loss | 3.105 (perplexity 22.318) on held-out FineWeb + FineWeb-Edu (seedling-124m-llama: 3.128; seedling-124m-gpt2: 3.150) |
| WikiText-2 bits per byte | .945 (seedling-124m-llama: .951; seedling-124m-gpt2: .956; GPT-2 small: .977) |
| Hardware and time | 1× NVIDIA A100 SXM 80GB, 40.9 h of training |
| Training cost | US$90.75 |

Tests against six open models are in [`../eval`](../eval). The full summary, with samples from each stage of
training, is in `figures/summary.md`.

Copies of the model were kept at 10M, 30M, 100M, 300M, 1B, 3B, 7B, 10B and 15B tokens, plus the untrained and
final models, at the same steps as seedling-124m-gpt2's.

| File | What it does | Book chapter |
|---|---|---|
| `config.py` | All settings: model shape, batch size, learning rate, token budget | |
| `tokenization.py` | The tokenizer and the FineWeb + FineWeb-Edu token stream (as in seedling-124m-gpt2) | Tokenization |
| `forward_pass.py` | The model: embeddings, RoPE, grouped-query attention, SwiGLU, RMSNorm, residuals, tied output layer | How LLMs learn (2 of 4): Forward pass |
| `optimization.py` | AdamW and the learning rate schedule | How LLMs learn (4 of 4): Optimization |
| `training.py` | The training loop: loss, back propagation, updates, validation, checkpoints, logging | How LLMs learn (3 of 4): Back propagation |
| `generation.py` | Generates text from a trained model | |
| `plots.py` | Draws the figures of the training run | |
| `cloud_run_llama_deep.sh` | Runs training, figures and tests on a rented GPU, on seedling-124m-gpt2's token stream | |

## Starting-weight seeds

The same model trained three more times from new starting weights (seeds 2012, 2015 and 2026), with the same data, data order and settings. Each folder holds the exact code of its run and keeps 87 checkpoints, including the original 11. Run one with `RATE=<price per hour> DATA=<data folder> bash run.sh`.

| Folder | Model | Validation loss | WikiText-2 bits per byte | Training cost |
|---|---|---|---|---|
| [`seedling-124m-llama-deep-seed2012`](seedling-124m-llama-deep-seed2012) | [seedling-124m-llama-deep-seed2012](https://huggingface.co/psychometrics-ai/seedling-124m-llama-deep-seed2012) | 3.105 | .945 | US$89.26 |
| [`seedling-124m-llama-deep-seed2015`](seedling-124m-llama-deep-seed2015) | [seedling-124m-llama-deep-seed2015](https://huggingface.co/psychometrics-ai/seedling-124m-llama-deep-seed2015) | 3.102 | .943 | US$90.49 |
| [`seedling-124m-llama-deep-seed2026`](seedling-124m-llama-deep-seed2026) | [seedling-124m-llama-deep-seed2026](https://huggingface.co/psychometrics-ai/seedling-124m-llama-deep-seed2026) | 3.103 | .942 | US$90.75 |

## Files from the training run

| Path | Contents |
|---|---|
| `data/tokenizer/` | The tokenizer (`vocab.json`, `merges.txt`; the same as seedling-124m-gpt2's), needed to use the model |
| `runs/small/run.json` | Settings of the run |
| `runs/small/metrics.jsonl` | Training loss, learning rate and gradient norm at every step |
| `runs/small/evals.jsonl` | Validation loss every 250 steps, loss by position and text samples |
| `runs/small/attention/` | Attention weights for one sentence every 250 steps (used for the attention figure) |
| `runs/small/train_llama_deep.log` | Training log |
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

On a rented GPU (A100 or H100) with the token stream already built, `bash cloud_run_llama_deep.sh 2.22` checks that
the stream matches seedling-124m-gpt2's, then trains, draws the figures and runs the tests in the background (2.22
is the hourly price, used for the cost figure). If training stops, `python training.py --size small --resume`
continues from the last checkpoint. On a GPU with less memory, lower `--micro-batch` (e.g. 8); the number of
tokens per update stays the same.

## References

Brown, T. B., et al. (2020). Language models are few-shot learners. arXiv:2005.14165.

Liu, Z., Zhao, C., Iandola, F., Lai, C., Tian, Y., Fedorov, I., Xiong, Y., Chang, E., Shi, Y., Krishnamoorthi, R., Lai, L., & Chandra, V. (2024). MobileLLM: Optimizing sub-billion parameter language models for on-device use cases. arXiv:2402.14905.

Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., & Wolf, T. (2024). The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557.

Shazeer, N. (2020). GLU variants improve transformer. arXiv:2002.05202.

## Licence

Released under the MIT License. Please cite: Guenole, N. (2025). *Psychometrics.ai: Transforming Behavioral Science with Machine Learning*. https://psychometrics.ai.
