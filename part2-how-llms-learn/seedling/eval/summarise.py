# Seedling — one table from everything in results/ (python summarise.py → results/summary.md)
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# Besides right/wrong, the times-table multiple choice is scored on probability: the model's log-likelihoods
# for the 12 options are turned into probabilities that add up to 1, and we report the probability on the
# correct option (chance 1/12 = .083) and the correct option's rank (1 = top, chance 6.5). These move
# before accuracy does.

import json
import math
import os

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")

MODELS = [  # (results folder prefix, label); Seedling models are "best" + the label of their results folders
    ("best_mix", "seedling-124m-gpt2 (124M, FineWeb mix, 20B tokens)"),
    ("best_llama", "seedling-124m-llama (124M, FineWeb mix, 20B tokens)"),
    ("best_llama_deep", "seedling-124m-llama-deep (124M, FineWeb mix, 20B tokens)"),
    ("best_mamba", "seedling-124m-mamba (125M, FineWeb mix, 20B tokens)"),
    ("best_moe", "seedling-326m-a124m-moe (124M active, FineWeb mix, 20B tokens)"),
    ("gpt2", "GPT-2 small (124M)"),
    ("SmolLM2-135M", "SmolLM2-135M"),
    ("pythia-160m", "Pythia-160M"),
    ("gpt2-medium", "GPT-2 medium (355M)"),
    ("SmolLM2-360M", "SmolLM2-360M"),
    ("pythia-410m", "Pythia-410M"),
]
TABLES = (2, 5, 10, 9)


def load(folder):
    path = os.path.join(RES, folder, "results.json")
    if not os.path.exists(path):
        return None
    r = json.load(open(path))
    return {**r.get("groups", {}), **r["results"]}


def metric(r, task, key):
    if r is None or task not in r:
        return None
    for k, v in r[task].items():
        if k.split(",")[0] == key and isinstance(v, (int, float)):
            return v
    return None


def mc_probability(folder, task):
    """Mean probability on the correct option and mean rank of the correct option."""
    path = os.path.join(RES, folder, f"samples_{task}.jsonl")
    if not os.path.exists(path):
        return None, None
    probs, ranks = [], []
    for line in open(path):
        s = json.loads(line)
        ll = [float(x[0]) for x in s["filtered_resps"]]
        top = max(ll)
        p = [math.exp(x - top) for x in ll]
        gold = int(s["target"])
        probs.append(p[gold] / sum(p))
        ranks.append(1 + sum(x > ll[gold] for x in ll))
    return sum(probs) / len(probs), sum(ranks) / len(ranks)


def f(x, pct=True):
    if x is None:
        return "–"
    return f"{100 * x:.0f}%" if pct else f"{x:.2f}"


# The tests in the table: (column name, guessing rate, results folder kind, task, metric)
TESTS = [
    ("9 times table", "–", "3shot", "times_9_gen", "exact_match"),
    ("Graded maths, written", "–", "maths", "maths_graded_gen", "exact_match"),
    ("Graded maths, chosen", "10%", "maths", "maths_graded_mc", "acc"),
    ("Next in a sequence", "–", "3shot", "sequences_gen", "exact_match"),
    ("Next prime", "–", "3shot", "primes_next_gen", "exact_match"),
    ("Grammar (BLiMP)", "50%", "blimp", "blimp", "acc"),
    ("Last word (LAMBADA)", "–", "bench", "lambada_openai", "acc"),
    ("Story ending (HellaSwag)", "25%", "bench", "hellaswag", "acc_norm"),
    ("Physical sense (PIQA)", "50%", "bench", "piqa", "acc_norm"),
    ("Science (ARC-Easy)", "25%", "bench", "arc_easy", "acc"),
    ("WikiText-2 bits per byte", "–", "wiki", "wikitext", "bits_per_byte"),
]


def folders(prefix):
    """The results folders for one model (a Seedling model's carry its label, e.g. _mix; its maths are in its 3-shot folder)."""
    if prefix.startswith("best_"):
        tag = prefix[4:]
        return {"3shot": f"best_3shot{tag}", "maths": f"best_3shot{tag}", "bench": f"best_0shot{tag}_bench",
                "blimp": f"best_0shot{tag}_blimp", "wiki": f"best_0shot{tag}_wiki"}
    return {"3shot": f"{prefix}_3shot", "maths": f"{prefix}_3shot_maths", "bench": f"{prefix}_0shot_bench",
            "blimp": f"{prefix}_0shot_blimp", "wiki": f"{prefix}_0shot_wiki"}


def scores():
    """{model prefix: {column name: score}} straight from the results.json files (None if missing)."""
    out = {}
    for prefix, _ in MODELS:
        loaded = {kind: load(folder) for kind, folder in folders(prefix).items()}
        out[prefix] = {name: metric(loaded[kind], task, key) for name, _, kind, task, key in TESTS}
    return out


if __name__ == "__main__":
    s = scores()
    rows = ["| Model | " + " | ".join(t[0] for t in TESTS) + " |", "|" + "---|" * (len(TESTS) + 1),
            "| *Guessing* | " + " | ".join(f"*{t[1]}*" for t in TESTS) + " |"]
    for prefix, label in MODELS:
        cells = [("–" if s[prefix][t[0]] is None else f"{s[prefix][t[0]]:.3f}") if t[2] == "wiki" else f(s[prefix][t[0]])
                 for t in TESTS]
        rows.append(f"| {label} | " + " | ".join(cells) + " |")
    text = "\n".join(rows) + "\n"
    open(os.path.join(RES, "summary.md"), "w").write(text)
    print(text)
