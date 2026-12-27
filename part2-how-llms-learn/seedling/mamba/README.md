# seedling-124m-mamba

A 125.2 million parameter Mamba-2 language model trained on the same 20 billion tokens of FineWeb and FineWeb-Edu, in the same order and with the same tokenizer and seed (1974), as the other Seedling models. It accompanies the Seedling chapter on [psychometrics.ai](https://psychometrics.ai/llm-training).

## What changes from seedling-124m-llama

Each of the 23 blocks applies RMSNorm and a selective state space mixer. The model has no attention layers, rotary position embeddings or separate feed-forward layers. A recurrent state carries information between positions. The model uses 768 embedding dimensions, expansion by a factor of two, 24 heads of width 64, state size 128 and convolution width 4. Input and output embeddings share weights.

For consistency with the other runs, the files under `runs/small/attention/` retain the same names. They show the Mamba-2 mixing matrix described in [forward_pass.py](forward_pass.py). Its entries can be negative and do not represent attention probabilities.

## Results

| Measure | Value |
|---|---|
| Parameters | 125,236,600 (86.6M excluding embeddings) |
| Training data | Equal proportions of [FineWeb](https://huggingface.co/datasets/HuggingFaceFW/fineweb) and [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu), Penedo et al. (2024), ODC-By 1.0 |
| Training tokens | 19,999,752,192 in 76,293 steps of 262,144 tokens |
| Best validation loss | 3.090 at the final step (perplexity 21.966) |
| WikiText-2 bits per byte | 0.944 |
| Hardware and time | One NVIDIA H100 80GB, 38.09 hours including training checks |
| Estimated GPU cost | US$168.38 at US$4.42 per hour |

![Training and validation loss](figures/loss.png)

The 11 saved stages are initialization, 10M, 30M, 100M, 300M, 1B, 3B, 7B, 10B, 15B and 20B tokens. See the [run summary](figures/summary.md) and [comparison with six open models](../eval/figures/seedling_124m_mamba_model_comparison.png).

## Starting-weight seeds

The same model trained three more times from new starting weights (seeds 2012, 2015 and 2026), with the same data, data order and settings. Each folder holds the exact code of its run and keeps 87 checkpoints, including the original 11. Run one with `RATE=<price per hour> DATA=<data folder> bash run.sh`.

| Folder | Model | Validation loss | WikiText-2 bits per byte | Training cost |
|---|---|---|---|---|
| [`seedling-124m-mamba-seed2012`](seedling-124m-mamba-seed2012) | [seedling-124m-mamba-seed2012](https://huggingface.co/psychometrics-ai/seedling-124m-mamba-seed2012) | 3.091 | .944 | US$166.37 |
| [`seedling-124m-mamba-seed2015`](seedling-124m-mamba-seed2015) | [seedling-124m-mamba-seed2015](https://huggingface.co/psychometrics-ai/seedling-124m-mamba-seed2015) | 3.099 | .945 | US$164.10 |
| [`seedling-124m-mamba-seed2026`](seedling-124m-mamba-seed2026) | [seedling-124m-mamba-seed2026](https://huggingface.co/psychometrics-ai/seedling-124m-mamba-seed2026) | 3.087 | .940 | US$198.90 |

## Reproduce the run

Use a fresh working directory for a new run. The included logs in `runs/small` describe the original run. The commands below use a separate output directory. The shared [manifest](../gpt2/data_mix/manifest.json) records the data revisions. Allow space for the 80 GB token stream and the training checkpoints.

```bash
python -m pip install -r requirements.txt
python tokenization.py --source fineweb-mix --tokens 40e9
python training.py --size small --data-dir data --out-dir runs/reproduction
python plots.py --run-dir runs/reproduction --data-dir data --out figures/reproduction
python convert_to_hf.py --checkpoint runs/reproduction/best.pt --out hf/reproduction --check
```

The PyTorch implementation runs without external state space kernels. For the accelerated CUDA path, install a compatible build of [mamba-ssm v2.2.6](https://github.com/state-spaces/mamba/tree/v2.2.6) before training. The original run used the upstream Triton SSD kernels from that release (Apache-2.0). See [Dao and Gu (2024)](https://arxiv.org/abs/2405.21060) for the architecture.

To resume an interrupted run, put its trusted `latest.pt` in the output directory and repeat the training command with `--resume`. Verify that the training data fingerprint matches [run.json](runs/small/run.json). Continuing past the final step requires a larger token budget and a decision about the learning-rate schedule.

## Evaluation

Use the [evaluation setup](../eval) before running the following commands from this directory.

```bash
cd ../eval
CODE=../mamba SEEDLING=../mamba/runs/reproduction/best.pt LABEL=_mamba_reproduction PY=python bash run_table.sh seedling
python maths_analysis.py results/best_3shot_mamba_reproduction
```

To redraw the published comparison from the original scores, run `python book_table.py mamba` in `eval/`.
