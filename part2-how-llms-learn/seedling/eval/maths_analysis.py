# Seedling — item-level results for the graded maths items (python maths_analysis.py results/<folder> ...)
# Everything on https://psychometrics.ai is shared under a Creative Commons Attribution-NonCommercial 4.0 International License.
# Guenole, N. (2025). Psychometrics.ai: Transforming Behavioral Science with Machine Learning. https://psychometrics.ai.
#
# For every item, from the saved per-item results of maths_graded_gen and maths_graded_mc:
#   written       1 if the number the model wrote is the answer
#   chosen        1 if the answer is the most likely of the 10 options
#   p_correct     probability on the answer, with the 10 options' probabilities scaled to add to 1 (chance .10)
#   rank          the answer's place among the 10 options, 1 = top (chance 5.5)
#   distance      how far the model's top option is from the answer, in units (0 = correct)
# Writes <folder>/maths_items.csv (one row per item) and prints the means by level.

import csv
import json
import math
import os
import sys


def load(path):
    return {s["doc"]["question"]: s for s in map(json.loads, open(path))}


def item_rows(folder):
    gen = load(os.path.join(folder, "samples_maths_graded_gen.jsonl"))
    mc = load(os.path.join(folder, "samples_maths_graded_mc.jsonl"))
    rows = []
    for q, s in mc.items():
        doc = s["doc"]
        ll = [float(r[0]) for r in s["filtered_resps"]]
        top = max(ll)
        p = [math.exp(x - top) for x in ll]
        gold = int(doc["gold"])
        best = ll.index(top)
        g = gen.get(q)
        rows.append({"level": doc["level"], "level_name": doc["level_name"], "question": q, "answer": doc["answer"],
                     "written": int(g["exact_match"]) if g else "", "model_wrote": g["resps"][0][0].strip() if g else "",
                     "chosen": int(best == gold), "p_correct": round(p[gold] / sum(p), 4),
                     "rank": 1 + sum(x > ll[gold] for x in ll),
                     "distance": abs(int(doc["choices"][best]) - int(doc["answer"]))})
    return sorted(rows, key=lambda r: (r["level"], r["question"]))


if __name__ == "__main__":
    for folder in sys.argv[1:]:
        rows = item_rows(folder)
        with open(os.path.join(folder, "maths_items.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\n{folder}\n| Level | Written | Chosen | P(correct) | Rank | Distance |\n|---|---|---|---|---|---|")
        print("| *Chance* | *0%* | *10%* | *.10* | *5.5* | – |")
        for level in sorted({r["level"] for r in rows}):
            rs = [r for r in rows if r["level"] == level]
            mean = lambda k: sum(r[k] for r in rs) / len(rs)
            print(f"| {level}. {rs[0]['level_name']} | {mean('written'):.0%} | {mean('chosen'):.0%} | "
                  f"{mean('p_correct'):.2f} | {mean('rank'):.1f} | {mean('distance'):.1f} |")
