# Seedling — adapter for the EleutherAI lm-evaluation-harness
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# Lets the harness give tests to any Seedling model. The adapter never looks inside the model:
# it loads a checkpoint with that version's own load_model and load_tokenizer, passes tokens in
# and reads the next-token scores (logits) back. Every Seedling version must keep that interface:
# the checkpoint holds its own model_config, and the forward pass returns the logits first.
#
#     model = SeedlingLM(code_dir="../gpt2", checkpoint="../gpt2/runs/124M/best.pt", data_dir="../gpt2/data")

import importlib
import os
import sys

import torch
import torch.nn.functional as F
from lm_eval.api.model import LM
from lm_eval.api.registry import register_model
from lm_eval.utils import get_rolling_token_windows, make_disjoint_window
from tqdm import tqdm


@register_model("seedling")
class SeedlingLM(LM):
    def __init__(self, code_dir, checkpoint, data_dir=None, device=None, batch_size=16, **kwargs):
        super().__init__()
        code_dir = os.path.abspath(code_dir)
        sys.path.insert(0, code_dir)                       # that version's config, forward_pass, tokenization
        generation = importlib.import_module("generation")
        tokenization = importlib.import_module("tokenization")
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
        self.dev = torch.device(device)
        self.model = generation.load_model(checkpoint, self.dev)
        self.tok = tokenization.load_tokenizer(data_dir or os.path.join(code_dir, "data"))
        self.vocab = self.tok.get_vocab_size()            # rows of the output table beyond this are padding
        self.eot = self.tok.token_to_id("<|endoftext|>")
        self.seq_len = self.model.cfg.seq_len
        self.batch_size = int(batch_size) if str(batch_size).isdigit() else 16

    def encode(self, text):
        return self.tok.encode(text).ids

    @torch.no_grad()
    def log_probs(self, ids):
        """Log-probabilities over the vocabulary at every position, for a batch of token lists.
        Lists are padded on the right; the model is causal, so padding never affects earlier positions."""
        T = max(len(x) for x in ids)
        batch = torch.full((len(ids), T), self.eot, dtype=torch.long)
        for i, x in enumerate(ids):
            batch[i, :len(x)] = torch.tensor(x)
        logits = self.model(batch.to(self.dev))[0]      # logits first; anything after is ignored
        return F.log_softmax(logits[:, :, :self.vocab].float(), dim=-1).cpu()

    def score(self, pairs):
        """pairs: (context tokens, continuation tokens). Returns (log-likelihood, greedy) for each:
        the summed log-probability of the continuation, and whether it is the model's top choice at every token."""
        results = []
        for start in range(0, len(pairs), self.batch_size):
            chunk = pairs[start:start + self.batch_size]
            inputs = [(ctx + cont)[-(self.seq_len + 1):][:-1] for ctx, cont in chunk]
            lp = self.log_probs(inputs)
            for i, ((ctx, cont), inp) in enumerate(zip(chunk, inputs)):
                n = len(cont)
                rows = lp[i, len(inp) - n:len(inp)]          # the positions that predict the continuation
                target = torch.tensor(cont)
                total = rows.gather(1, target[:, None]).sum().item()
                greedy = bool((rows.argmax(-1) == target).all())
                results.append((total, greedy))
        return results

    def loglikelihood(self, requests):
        pairs = []
        for context, continuation in [r.args for r in requests]:
            # A trailing space belongs to the next word in this tokenizer, so move it to the continuation
            n_spaces = len(context) - len(context.rstrip())
            if n_spaces:
                continuation, context = context[-n_spaces:] + continuation, context[:-n_spaces]
            whole = self.encode(context + continuation)
            ctx = self.encode(context) if context else []
            cont = whole[len(ctx):]
            pairs.append(([self.eot] + ctx, cont))           # <|endoftext|> marks the start of a document
        return self.score(pairs)

    def loglikelihood_rolling(self, requests):
        """Log-likelihood of whole texts (for perplexity), in windows of the model's context length."""
        out = []
        for (text,) in tqdm([r.args for r in requests], disable=len(requests) < 50):
            windows = [make_disjoint_window(w) for w in get_rolling_token_windows(
                self.encode(text), prefix_token=self.eot, max_seq_len=self.seq_len, context_len=1)]
            out.append(sum(ll for ll, _ in self.score(windows)))
        return out

    @torch.no_grad()
    def generate_until(self, requests):
        """Greedy generation (always the most likely token), stopped at any of the 'until' strings."""
        out = []
        for context, kwargs in [r.args for r in requests]:
            until = kwargs.get("until", ["<|endoftext|>"])
            until = [until] if isinstance(until, str) else until
            max_new = kwargs.get("max_gen_toks", 256)
            ids = [self.eot] + self.encode(context)
            new = []
            text = ""
            for _ in range(max_new):
                lp = self.log_probs([(ids + new)[-self.seq_len:]])
                next_id = lp[0, -1].argmax().item()
                if next_id == self.eot:
                    break
                new.append(next_id)
                text = self.tok.decode(new)
                if any(u in text for u in until):
                    break
            for u in until:
                text = text.split(u)[0]
            out.append(text)
        return out
