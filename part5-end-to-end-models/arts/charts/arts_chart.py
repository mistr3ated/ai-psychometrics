from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


PAPER_TRAIT = {
    "Overall": 0.712,
    "Content": 0.695,
    "PA": 0.720,
    "Lang": 0.667,
    "Nar": 0.711,
    "Org": 0.630,
    "Conv": 0.606,
    "WC": 0.631,
    "SF": 0.625,
    "Style": 0.694,
    "Voice": 0.474,
}

PAPER_PROMPT = {
    1: 0.696,
    2: 0.669,
    3: 0.682,
    4: 0.732,
    5: 0.712,
    6: 0.743,
    7: 0.712,
    8: 0.492,
}

TRAIT_LABELS = {
    "Voice": "Voice",
    "WC": "Word choice",
    "SF": "Fluency",
    "Org": "Organization",
    "Style": "Style",
    "Overall": "Overall",
    "Content": "Content",
    "Nar": "Narrativity",
    "PA": "Adherence",
    "Conv": "Conventions",
    "Lang": "Language",
}

TRAIT_ORDER = [
    "Voice",
    "WC",
    "SF",
    "Org",
    "Style",
    "Overall",
    "Content",
    "Nar",
    "PA",
    "Conv",
    "Lang",
]
PROMPT_ORDER = [8, 1, 2, 7, 6, 5, 3, 4]


import sys
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs


def draw_panel(ax, mine, paper, order, labels, ylabel, title):
    for y, key in enumerate(order):
        p, m = paper[key], mine[key]
        ax.plot([p, m], [y, y], color=cs.GRID, lw=6, solid_capstyle="round", zorder=1)
        ax.scatter(p, y, s=80, color=cs.INK, edgecolor="white", lw=1, zorder=3)
        higher = m > p
        ax.scatter(m, y, s=80, color=cs.PEACH["accent"] if higher else "white",
                   edgecolor=cs.PEACH["accent"], lw=1.6, zorder=4)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([labels[k] for k in order], color=cs.INK)
    ax.invert_yaxis()
    ax.set_xlim(.30, .80); ax.set_xticks([.3, .4, .5, .6, .7, .8]); cs.nz_axis(ax, "x", 1)
    ax.set_xlabel("Quadratic weighted kappa"); ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.grid(axis="x", color=cs.GRID); ax.grid(axis="y", visible=False)
    ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)


def main():
    q = pd.read_csv(HERE.parent / "results" / "per_prompt_qwk.csv")
    trait = q.groupby("trait")["qwk"].mean(); prompt = q.groupby("essay_set")["qwk"].mean()
    fig, axes = plt.subplots(1, 2, figsize=(cs.WIDTH * 1.25, 4.6))
    draw_panel(axes[0], trait, PAPER_TRAIT, TRAIT_ORDER, TRAIT_LABELS, "Trait", "Trait-wise QWK")
    draw_panel(axes[1], prompt, PAPER_PROMPT, PROMPT_ORDER, {i: str(i) for i in PROMPT_ORDER}, "Prompt", "Prompt-wise QWK")
    h = [plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=cs.INK, markeredgecolor="white", markersize=9),
         plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=cs.PEACH["accent"], markeredgecolor=cs.PEACH["accent"], markersize=9),
         plt.Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=cs.PEACH["accent"], markeredgewidth=1.6, markersize=9)]
    fig.legend(h, ["Paper", "Psychometrics.ai higher", "Psychometrics.ai lower"], loc="lower center", ncol=3, bbox_to_anchor=(.5, -.04))
    fig.subplots_adjust(wspace=.35, bottom=.2)
    cs.save(fig, HERE / "replication_fidelity")


if __name__ == "__main__":
    main()
