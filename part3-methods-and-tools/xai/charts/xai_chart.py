"""XAI comprehensiveness analysis: tokens whose removal changes the GPT-3.5 score (book style).
Method: cell 6 of ../original/xai-permutation-scoring.ipynb."""
import sys
from pathlib import Path
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs

# Values as shown on the live page (bar labels of the published chart, a later run than the notebook's saved output;
# the notebook scores at temperature 0.8, so runs differ). Steps are thirds of 5 points (3 runs per token).
T = 5 / 3
helpful = [("after", 6 * T), ("to", 6 * T), ("to", 6 * T), ("member", 6 * T), ("met", 6 * T), ("board", 4 * T),
           ("acquisition.", 3 * T), ("became", 2 * T), ("follow-ups", 2 * T), ("surface", 2 * T), ("failed", 2 * T),
           ("chair,", T), ("was", T), ("do.", T), ("left", T)]
harmful = [("work", -7 * T), ("I", -5 * T), ("say", -4 * T), ("transparent", -4 * T), ("were", -3 * T), ("and", -3 * T),
           ("so", -3 * T), ("resolutions", -3 * T), ("record", -3 * T), ("introduced", -3 * T), ("each", -3 * T),
           ("a", -3 * T), ("some", -2 * T), ("board", -2 * T), ("rationales", -2 * T)]

fig, (a1, a2) = plt.subplots(1, 2, figsize=(cs.WIDTH, 5.4))
for ax, data, col, title, sub in [
        (a1, helpful, cs.PEACH["accent"], "Tokens that improve score", "Removing them hurts"),
        (a2, harmful, "#7A9CC6", "Tokens that reduce score", "Removing them helps")]:
    y = list(range(len(data))); vals = [v for _, v in data]
    ax.barh(y, [abs(v) for v in vals], color=col, height=.7)
    for yi, v in zip(y, vals):
        ax.text(abs(v) + .25, yi, f"{v:+.1f}", va="center", fontsize=8.5, color=cs.INK)
    ax.set_yticks(y); ax.set_yticklabels([t for t, _ in data], color=cs.INK, fontsize=9.5); ax.invert_yaxis()
    ax.set_xlim(0, 14); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_title(title); cs.subtitle(ax, sub)
a1.set_xlabel("Score impact (points)"); a2.set_xlabel("Score impact (points, absolute)")
fig.tight_layout(w_pad=3)
cs.save(fig, HERE / "comprehensiveness_analysis")
