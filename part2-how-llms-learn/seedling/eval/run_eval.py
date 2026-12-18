# Seedling — give a Seedling model tests through the EleutherAI lm-evaluation-harness
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
#     python run_eval.py --code-dir ../gpt2 --checkpoint ../gpt2/runs/124M/best.pt --tasks nine_times_gen,nine_times_mc
#     python run_eval.py ... --tasks hellaswag,piqa,arc_easy      # the harness's own tasks work too
#     python run_eval.py --hf gpt2 --tasks ...                     # a comparison model from Hugging Face
#
# Results go to results/<checkpoint name>/: the scores (results.json) and every item with the
# model's response and per-option log-likelihoods (samples_<task>.jsonl), for the psychometric analysis.

import argparse
import json
import os

import lm_eval
import torch
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import TaskManager

from seedling_lm import SeedlingLM

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--code-dir", help="the Seedling version's code folder, e.g. ../gpt2")
    p.add_argument("--checkpoint")
    p.add_argument("--hf", help="a Hugging Face model name instead of Seedling, e.g. gpt2")
    p.add_argument("--data-dir", help="folder holding tokenizer/ (default: <code-dir>/data)")
    p.add_argument("--tasks", required=True, help="comma-separated task names")
    p.add_argument("--fewshot", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--limit", type=int, help="only the first n items of each task")
    p.add_argument("--label", default="", help="added to the results folder name")
    p.add_argument("--max-length", type=int, default=1024,
                   help="Hugging Face models: context length (1,024 = Seedling's and GPT-2's, for a fair comparison)")
    p.add_argument("--device", help="cuda, mps or cpu (default: the fastest available)")
    p.add_argument("--dtype", default="auto", help="Hugging Face models: auto (the model's own), float32, ...")
    args = p.parse_args()

    if args.hf:
        device = args.device or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
        model = HFLM(pretrained=args.hf, device=device, dtype=args.dtype, batch_size=args.batch_size,
                     max_length=args.max_length)
        name = args.hf.split("/")[-1]
    else:
        model = SeedlingLM(args.code_dir, os.path.abspath(args.checkpoint),
                           args.data_dir and os.path.abspath(args.data_dir), device=args.device,
                           batch_size=args.batch_size)
        name = os.path.splitext(os.path.basename(args.checkpoint))[0]
    os.chdir(HERE)                                      # task files name their data relative to this folder
    results = lm_eval.simple_evaluate(model=model, tasks=args.tasks.split(","),
                                      num_fewshot=args.fewshot, limit=args.limit, log_samples=True,
                                      task_manager=TaskManager(include_path=os.path.join(HERE, "tasks")),
                                      random_seed=1974, numpy_random_seed=1974, torch_random_seed=1974,
                                      fewshot_random_seed=1974)

    out = os.path.join(HERE, "results", f"{name}_{args.fewshot}shot{args.label}")
    os.makedirs(out, exist_ok=True)
    samples = results.pop("samples")
    with open(os.path.join(out, "results.json"), "w") as f:
        json.dump(results, f, indent=2, default=str)
    for task, items in samples.items():
        with open(os.path.join(out, f"samples_{task}.jsonl"), "w") as f:
            for item in items:
                f.write(json.dumps(item, default=str) + "\n")

    for task, r in results["results"].items():
        scores = ", ".join(f"{k} {v:.3f}" for k, v in r.items() if isinstance(v, float))
        print(f"{task}: {scores}")
    print(f"saved to {out}")
