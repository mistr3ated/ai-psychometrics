"""RAG retrieval validation for 'Achievement-striving' (book style). Method: cell 8 of ../original/rag-ipip-reranking.ipynb.
Values as shown on the live page (that run's retrieval: 4 of 20 correct, first correct at position 5; the item-level
results were not saved, so they are taken from the published chart and its printed metrics)."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs

k, matches, total = 20, 4, 32
precision, recall = matches / k, matches / total
f1 = 2 * precision * recall / (precision + recall)
labels = [("Industriousness/Perseverance/Persistence", 2), ("Locus of Control,Internal", 1), ("Achievement-striving", 4),
          ("Greed Avoidance", 1), ("Dominance", 2), ("Leadership", 1), ("Ambition/Drive", 3), ("Assertiveness", 1),
          ("Diligence", 1), ("Competence", 1), ("Organization", 1), ("Perfectionism", 2)]
assert sum(c for _, c in labels) == k
correct_pos = [5, 10, 13, 15]
TARGET, OTHER = cs.CORAL["accent"], "#C9C9C9"

fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(cs.WIDTH * 1.15, 4.2), gridspec_kw=dict(width_ratios=[.8, 1.1, .9]))

vals = [precision, recall, f1]
a1.bar(["Precision", "Recall", "F1"], vals, color=cs.CORAL["strong"], width=.6)
for i, (v, t) in enumerate(zip(vals, [f"{matches}/{k}", f"{matches}/{total}", cs.nz(f1, 3)])):
    a1.text(i, v + .03, t, ha="center", va="bottom", fontsize=9, fontweight="bold", color=cs.INK)
a1.set_ylim(0, 1); cs.nz_axis(a1, "y", 1); a1.tick_params(axis="x", labelsize=8.5, rotation=30); a1.set_ylabel("Score"); a1.set_title("Retrieval\nmetrics")

y = range(len(labels))
a2.barh(list(y), [c for _, c in labels], color=[TARGET if l == "Achievement-striving" else OTHER for l, _ in labels], height=.7)
a2.set_yticks(list(y)); a2.set_yticklabels([l.replace("/Perseverance/", "/\nPerseverance/") for l, _ in labels], fontsize=8, color=cs.INK)
a2.invert_yaxis(); a2.set_xlabel("Count"); a2.set_xticks([0, 1, 2, 3, 4])
a2.grid(axis="x"); a2.grid(axis="y", visible=False); a2.tick_params(axis="y", length=0); a2.spines["left"].set_visible(False)
a2.set_title("Retrieved\nlabels")

a3.scatter(range(1, k + 1), [1] * k, s=55, color=[TARGET if p in correct_pos else OTHER for p in range(1, k + 1)], zorder=3)
a3.set_xlim(0, 21); a3.set_xticks([1, 5, 10, 15, 20]); a3.set_yticks([]); a3.set_ylim(.9, 1.1)
a3.spines["left"].set_visible(False); a3.grid(axis="y", visible=False); a3.grid(axis="x")
a3.set_xlabel("Rank position"); a3.set_title("Correct matches\nby position")

fig.suptitle("Validation for 'Achievement-striving'", x=.02, ha="left", fontsize=13, fontweight="bold", y=1.03)
fig.text(.02, .935, "20 items retrieved; 32 'Achievement-striving' items in the database; first correct match at position 5",
         ha="left", fontsize=10, color=cs.GREY)
fig.subplots_adjust(wspace=.75, top=.74)
cs.save(fig, HERE / "rag_validation")
