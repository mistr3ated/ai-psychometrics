# seedling-124m-llama-deep — settings (identical to seedling-124m-llama except the model shape)
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.

from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int = 50_304   # the tokenizer has 50,000 tokens; 304 unused rows round the table up to a multiple of 64 (any such multiple works)
    seq_len: int = 1024        # context length
    # Deep and narrow: the width and heads of MobileLLM-125M (Liu et al., 2024: 30 layers of 576),
    # with 27 layers so that, with this larger vocabulary, the model is the size of seedling-124m-llama
    # (124.6M vs 124.8M)
    n_layer: int = 27
    n_head: int = 9            # 9 heads of 64 dimensions, as in seedling-124m-llama
    n_embd: int = 576
    n_kv_head: int = 3         # grouped-query attention: each key/value head is shared by 3 query heads
    ffn_hidden: int = 1536     # SwiGLU width: 8/3 x 576 (Shazeer, 2020), a multiple of 128
    rope_base: float = 500_000.0   # RoPE base, as in Llama 3
    norm_eps: float = 1e-5
    dropout: float = 0.0       # each token is seen about once, so there is little to overfit


@dataclass
class DataConfig:
    data_dir: str = "data"
    target_gb: float = 10.0          # GB of OpenWebText text to download
    tokenizer_vocab: int = 50_000
    tokenizer_gb: float = 3.0        # the tokenizer is trained on the first 3 GB (keeps memory use modest)
    val_every_n_docs: int = 200      # every 200th document (0.5%) is held out for validation
    mix_tokens: float = 40e9         # fineweb-mix: training tokens to prepare (enough for sizes up to about 1.5B)


@dataclass
class TrainConfig:
    out_dir: str = "run"
    micro_batch: int = 16            # sequences per forward pass; lower it if the GPU runs out of memory
    grad_accum: int = 16             # 16 x 16 x 1024 = 262,144 tokens per optimiser step
    max_tokens: float = 2.0e9        # total training tokens
    # lr, min_lr, betas and weight_decay follow the GPT-3 125M settings (Brown et al., 2020, Table 2.1)
    lr: float = 6e-4                 # peak learning rate
    min_lr: float = 6e-5             # cosine decay ends at 10% of the peak
    warmup_steps: int = 200
    weight_decay: float = 0.1
    betas: tuple = (0.9, 0.95)
    grad_clip: float = 1.0
    eval_every: int = 250            # optimiser steps between validation checks, samples and checkpoints
    eval_batches: int = 50
    seed: int = 1974
    compile: bool = True             # torch.compile (CUDA only)
    gpu_cost_per_hour: float = 0.0   # for the cost figure; set to the rental price
    # Models kept at these token counts (plus the untrained model and the final one) for the
    # psychometric analysis of how structure develops during training
    keep_at_tokens: tuple = (1e7, 3e7, 1e8, 3e8, 1e9, 3e9, 6_999_769_088, 1e10, 14_999_879_680)   # seedling-124m-gpt2's kept copies

    @property
    def tokens_per_step(self):
        return self.micro_batch * self.grad_accum * ModelConfig.seq_len

    @property
    def max_steps(self):
        return max(1, int(self.max_tokens // self.tokens_per_step))


# Model size for python training.py --size small: the deep, narrow shape above, with the peak learning rate and
# 20B-token budget of seedling-124m-gpt2 and seedling-124m-llama (GPT-3 Small, Brown et al., 2020, Table 2.1), on the
# same token stream in the same order.
SIZES = {
    "small": dict(n_layer=27, n_head=9, n_embd=576, n_kv_head=3, ffn_hidden=1536, lr=6.0e-4, tokens=20e9, micro_batch=16),
}
