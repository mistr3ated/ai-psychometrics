"""Stage 1 test QWK by fold, styled to match 01 NCPR/test_qwk_by_fold.png."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PAPER_QWK = 0.828  # paper's fine-tuned Phi-3-mini-4k-instruct, essay_set 4 (Table 4)

GREEN = "#3AB078"
RED = "#C0392B"
GREY_LINE = "#8A8A86"
GRID = "#ECECEA"
TITLE_INK = "#1A1A1A"
SUBTITLE_INK = "#8A8A86"

results = pd.read_csv("stage1_cv_results.csv").sort_values("fold")
folds = [f"fold {i}" for i in results.fold]
qwk = results.test_qwk.tolist()
mean_qwk = float(results.test_qwk.mean())

fig, ax = plt.subplots(figsize=(10.4, 5.6), dpi=200, facecolor="white")
ax.set_facecolor("white")

x = np.arange(len(folds))
ax.bar(x, qwk, width=0.62, color=GREEN, zorder=3)

for xi, v in zip(x, qwk):
    ax.text(xi, v + 0.006, f"{v:.3f}", ha="center", va="bottom",
             fontsize=15, fontweight="bold", color=TITLE_INK)

ax.axhline(PAPER_QWK, color=RED, linestyle=(0, (6, 4)), linewidth=1.8, zorder=2)
ax.axhline(mean_qwk, color=GREY_LINE, linestyle=(0, (6, 4)), linewidth=1.6, zorder=2)

ax.text(4.5, 0.888, f"paper: {PAPER_QWK:.3f}", ha="right", va="center",
         fontsize=14, fontweight="bold", color=RED)
ax.text(4.5, 0.868, f"5-fold mean: {mean_qwk:.3f}", ha="right", va="center",
         fontsize=14, fontweight="bold", color=GREY_LINE)

ax.set_ylim(0.700, 0.900)
ax.set_xlim(-0.6, len(folds) - 0.4)
ax.set_xticks(x)
ax.set_xticklabels(folds, fontsize=13, color=TITLE_INK)
ax.set_ylabel("test QWK", fontsize=13, color=TITLE_INK)
yticks = np.arange(0.700, 0.901, 0.025)
ax.set_yticks(yticks)
ax.set_yticklabels([f"{v:.3f}" for v in yticks], fontsize=13, color=TITLE_INK)

ax.yaxis.grid(True, color=GRID, linewidth=1.2, zorder=0)
ax.set_axisbelow(True)
ax.spines[["top", "right", "left"]].set_visible(False)
ax.spines["bottom"].set_color("#D9D9D6")
ax.tick_params(length=0)

fig.text(0.065, 0.965, "Phi-4-mini test QWK by fold", fontsize=17, fontweight="normal", color=TITLE_INK, ha="left", va="top")
fig.text(0.065, 0.895, "held-out test QWK by fold, fine-tuned on essay_set 4",
          fontsize=14, color=SUBTITLE_INK, ha="left", va="top")

fig.subplots_adjust(left=0.085, right=0.97, top=0.80, bottom=0.11)
fig.savefig("stage1_test_qwk_by_fold.png", dpi=200)
