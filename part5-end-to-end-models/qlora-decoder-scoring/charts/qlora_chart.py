"""Phi-4-mini QLoRA test QWK by fold, book style. Data: ../original/stage1_cv_results.csv."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs

PAPER_QWK = .828  # as in the original script / live chart
r = pd.read_csv(HERE.parent / "stage1_cv_results.csv").sort_values("fold")
mean = r.test_qwk.mean()
fig, ax = plt.subplots(figsize=(cs.WIDTH, 3.6))
bars = ax.bar([f"Fold {i}" for i in r.fold], r.test_qwk, color=cs.PEACH["strong"], width=0.6, zorder=2)
for b, v in zip(bars, r.test_qwk):
    ax.text(b.get_x() + b.get_width() / 2, v + .003, cs.nz(v, 3), ha="center", va="bottom", fontsize=10,
            color=cs.INK, fontweight="bold", zorder=4, bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
ax.axhline(PAPER_QWK, color=cs.INK, ls="--", lw=1.4, zorder=1, label=f"Paper: {cs.nz(PAPER_QWK, 3)}")
ax.axhline(mean, color=cs.GREY, ls=":", lw=1.6, zorder=1, label=f"5-fold mean: {cs.nz(mean, 3)}")
ax.set_ylim(.70, .90); cs.nz_axis(ax, "y", 3); ax.set_ylabel("Test QWK")
ax.set_title("Phi-4-mini test QWK by fold"); cs.subtitle(ax, "Held-out test QWK by fold, fine-tuned on essay set 4")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
cs.save(fig, HERE / "stage1_test_qwk_by_fold")
