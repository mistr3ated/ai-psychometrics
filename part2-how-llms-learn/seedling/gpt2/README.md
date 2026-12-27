# seedling-124m-gpt2

A small GPT-style language model (12 layers, 12 heads, 768-dimensional embeddings, about 124M parameters) written from the ground up in PyTorch and trained on 20 billion tokens of FineWeb and FineWeb-Edu. It accompanies the Seedling chapter on [psychometrics.ai](https://psychometrics.ai/llm-training).

## Results

| | |
|---|---|
| Parameters | 124.5M (85.1M excluding embeddings) |
| Training data | FineWeb + FineWeb-Edu, half each (Penedo et al., 2024); each token seen once |
| Training tokens | 20B (76,293 steps of 262,144 tokens) |
| Best validation loss | 3.150 (perplexity 23.336) on held-out FineWeb + FineWeb-Edu |
| WikiText-2 bits per byte | .956 (GPT-2 small: .977) |
| Hardware and time | 1× NVIDIA A100 SXM 80GB, 29.5 h of training |
| Training cost | US$65.43 |

The log time (34.41 h, US$76.38) also counts validation checks and text samples. The run was resumed once from a
checkpoint, without repeating any step. Settings follow GPT-3 Small (Brown et al., 2020, Table 2.1); seed 1974.
Tests against six open models are in [`../eval`](../eval). The full summary, with samples from each stage of
training, is in `figures/summary.md`.

| File | What it does | Book chapter |
|---|---|---|
| `config.py` | All settings: model sizes, batch size, learning rate, token budgets | |
| `tokenization.py` | Trains the byte-level BPE tokenizer (on OpenWebText text) and builds the FineWeb + FineWeb-Edu token stream | Tokenization |
| `forward_pass.py` | The model: embeddings, attention, MLP, LayerNorm, residuals, tied output layer | How LLMs learn (2 of 4): Forward pass |
| `optimization.py` | AdamW and the learning rate schedule | How LLMs learn (4 of 4): Optimization |
| `training.py` | The training loop: loss, back propagation, updates, validation, checkpoints, logging | How LLMs learn (3 of 4): Back propagation |
| `generation.py` | Generates text from a trained model | |
| `plots.py` | Draws the figures of the training run | |
| `cloud_run_mix.sh` | Runs everything on a rented GPU: data, training, figures, tests | |
| `cloud_resume_local.sh` | Resumes the run with checkpoints on the machine's local disk | |

## Starting-weight seeds

The same model trained three more times from new starting weights (seeds 2012, 2015 and 2026), with the same data, data order and settings. Each folder holds the exact code of its run and keeps 87 checkpoints, including the original 11. Run one with `RATE=<price per hour> DATA=<data folder> bash run.sh`.

| Folder | Model | Validation loss | WikiText-2 bits per byte | Training cost |
|---|---|---|---|---|
| [`seedling-124m-gpt2-seed2012`](seedling-124m-gpt2-seed2012) | [seedling-124m-gpt2-seed2012](https://huggingface.co/psychometrics-ai/seedling-124m-gpt2-seed2012) | 3.153 | .956 | US$64.54 |
| [`seedling-124m-gpt2-seed2015`](seedling-124m-gpt2-seed2015) | [seedling-124m-gpt2-seed2015](https://huggingface.co/psychometrics-ai/seedling-124m-gpt2-seed2015) | 3.148 | .956 | US$63.56 |
| [`seedling-124m-gpt2-seed2026`](seedling-124m-gpt2-seed2026) | [seedling-124m-gpt2-seed2026](https://huggingface.co/psychometrics-ai/seedling-124m-gpt2-seed2026) | 3.160 | .959 | US$64.43 |

## Files from the training run

| Path | Contents |
|---|---|
| `data/tokenizer/` | The trained tokenizer (`vocab.json`, `merges.txt`), needed to use the model |
| `data_mix/manifest.json` | How the token stream was built: dataset versions, documents, token counts, tokenizer checksums |
| `runs/124M/run.json` | Settings of the run |
| `runs/124M/metrics.jsonl` | Training loss, learning rate and gradient norm at every step |
| `runs/124M/evals.jsonl` | Validation loss every 250 steps, loss by position and text samples |
| `runs/124M/attention/` | Attention weights for one sentence every 250 steps (used for the attention figure) |
| `runs/124M/*.log` | Logs: data preparation, training, the resumed training, tests (see the note below) |
| `figures/` | Figures of the run and `summary.md` |

`eval_124M.log` is the first round of tests, run on the GPU straight after training. The 3-shot tests were run
again on 12 December with fixed worked examples (task version 2.0), so next in a sequence and next prime in the
log (.758, .429) differ from the published scores (73%, 14%); the published scores are in
`../eval/results/best_3shot_mix/`. The log's "not a git repository" lines are the harness noting that the code
folder on the GPU machine had no version history; they do not affect the results.

`python plots.py --run-dir runs/124M` redraws the figures from these files (the prompt tree also needs the saved
models). The training data and model weights are not included; `tokenization.py` downloads the data and reuses
the tokenizer in `data/tokenizer/`.

## Run it

```bash
pip install -r requirements.txt

python tokenization.py --source fineweb-mix --tokens 40e9   # about 80 GB of tokens
python training.py --size 124M                             # trains on the first 20B tokens, writes runs/124M/
python plots.py --run-dir runs/124M
python generation.py --checkpoint runs/124M/best.pt --prompt "The sky is"
```

The 40B-token stream is enough for the larger sizes in `config.py`, which read the same stream in the same order.
On a rented GPU (A100 or H100), `bash cloud_run_mix.sh 2.22` does all of this and the tests in the background
(2.22 is the hourly price, used for the cost figure). If the machine reports more CPUs than it allows (check
`/sys/fs/cgroup/cpu.max`), set `OMP_NUM_THREADS` to the allowed number first. Copies of the model at 10M, 30M,
100M, 300M, 1B, 3B, 7B, 10B and 15B tokens, plus the untrained and final models, are kept in `runs/124M/kept/`.

If training stops, `python training.py --size 124M --resume` continues from the last checkpoint. On a GPU with
less memory, lower `--micro-batch` (e.g. 8); the number of tokens per update stays the same.

## References

Brown, T. B., et al. (2020). Language models are few-shot learners. arXiv:2005.14165.

Penedo, G., Kydlíček, H., Ben Allal, L., Lozhkov, A., Mitchell, M., Raffel, C., Von Werra, L., & Wolf, T. (2024). The FineWeb datasets: Decanting the web for the finest text data at scale. arXiv:2406.17557.

## Licence

Released under the MIT License. Please cite: Guenole, N. (2025). *Psychometrics.ai: Transforming Behavioral Science with Machine Learning*. https://psychometrics.ai.
