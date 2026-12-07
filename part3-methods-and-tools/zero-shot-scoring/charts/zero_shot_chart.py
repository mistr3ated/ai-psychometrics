"""Zero-shot GPT scoring, six panels (book style). Same metrics as cell 10 of ../original/asap-sas-q10-jiang-bosch-2024.ipynb."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from sklearn.metrics import confusion_matrix, cohen_kappa_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs

SEED = 609159
df_no = pd.read_csv(HERE.parent / f"no_examples_seed_{SEED}_scores.csv")
df_yes = pd.read_csv(HERE.parent / f"with_examples_seed_{SEED}_scores.csv")
NO, YES = cs.PEACH["strong"], cs.PEACH["accent"]
cmap_no = LinearSegmentedColormap.from_list("no", ["white", NO])
cmap_yes = LinearSegmentedColormap.from_list("yes", ["white", YES])

acc = [df_no["correct"].mean(), df_yes["correct"].mean()]
qwk = [cohen_kappa_score(d["human_score"], d["gpt4_score"], weights="quadratic") for d in (df_no, df_yes)]
print("accuracy", np.round(acc, 3), "qwk", np.round(qwk, 3))

fig, axes = plt.subplots(3, 2, figsize=(cs.WIDTH, 10.5))
labels = ["No examples", "With examples"]
for ax, vals, name in [(axes[0, 0], acc, "Accuracy"), (axes[0, 1], qwk, "QWK")]:
    ax.bar(labels, vals, color=[NO, YES], width=0.55)
    for i, v in enumerate(vals):
        ax.text(i, v + .01, cs.nz(v, 3), ha="center", va="bottom", fontsize=10, fontweight="bold", color=cs.INK)
    ax.set_ylim(.5, 1.0); cs.nz_axis(ax, "y", 1); ax.set_ylabel(name)
ax_a, ax_b = axes[0]
ax_a.set_title("A. Accuracy"); ax_b.set_title("B. Quadratic weighted kappa (QWK)")

bins = [-2, -1, 0, 1, 2]
cn = df_no["error"].value_counts().reindex(bins, fill_value=0); cy = df_yes["error"].value_counts().reindex(bins, fill_value=0)
x = np.arange(len(bins)); w = .38
ax = axes[1, 0]
ax.bar(x - w / 2, cn, w, color=NO, label="No examples"); ax.bar(x + w / 2, cy, w, color=YES, label="With examples")
for xs, cts in [(x - w / 2, cn), (x + w / 2, cy)]:
    for xi, c in zip(xs, cts):
        if c > 0:
            ax.text(xi, c + .6, str(c), ha="center", va="bottom", fontsize=9, fontweight="bold", color=cs.INK)
ax.set_xticks(x); ax.set_xticklabels(bins); ax.set_xlabel("Error (GPT − human)"); ax.set_ylabel("Count")
ax.set_title("C. Error distribution"); ax.legend(loc="upper left", fontsize=9)

for ax, d, cm_, title in [(axes[1, 1], df_no, cmap_no, "D. Confusion matrix: no examples"),
                          (axes[2, 0], df_yes, cmap_yes, "E. Confusion matrix: with examples")]:
    cm = confusion_matrix(d["human_score"], d["gpt4_score"], labels=[0, 1, 2])
    ax.imshow(cm, cmap=cm_)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, cm[i, j], ha="center", va="center", fontsize=11, fontweight="bold", color=cs.INK)
    ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2]); ax.grid(False)
    ax.set_xlabel("Predicted"); ax.set_ylabel("Human"); ax.set_title(title)
    for s in ax.spines.values(): s.set_visible(False)

merged = df_no[["Id", "gpt4_score"]].merge(df_yes[["Id", "gpt4_score"]], on="Id", suffixes=("_no", "_yes"))
pc = merged.value_counts(["gpt4_score_no", "gpt4_score_yes"]).reset_index(name="count")
ax = axes[2, 1]
ax.plot([0, 2], [0, 2], ls="--", color=cs.GREY, lw=1.2, zorder=1)
ax.scatter(pc["gpt4_score_no"], pc["gpt4_score_yes"], s=pc["count"] * 30, color=YES, alpha=.85, edgecolor="white", zorder=2)
for _, r in pc.iterrows():
    ax.text(r["gpt4_score_no"], r["gpt4_score_yes"], str(r["count"]), ha="center", va="center", fontsize=9, fontweight="bold", color="white" if r["count"] > 8 else cs.INK, zorder=3)
ax.set_xticks([0, 1, 2]); ax.set_yticks([0, 1, 2]); ax.set_xlim(-.4, 2.4); ax.set_ylim(-.4, 2.4)
ax.set_xlabel("GPT score (no examples)"); ax.set_ylabel("GPT score (with examples)")
ax.set_title("F. Per-response score shift"); ax.grid(axis="x")
fig.tight_layout(h_pad=2.2, w_pad=2.5)
cs.save(fig, HERE / "figure1")
