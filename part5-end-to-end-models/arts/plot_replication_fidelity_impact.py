import shutil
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

PAPER = "#e84fa6"
HIGHER = "#0b987d"
LOWER = "#df8f12"
GRID = "#dedede"
TEXT = "#171717"


def draw_panel(ax, mine, paper, order, labels, ylabel, title):
    y_positions = list(range(len(order)))

    for y, key in zip(y_positions, order):
        paper_value = paper[key]
        mine_value = mine[key]
        psych_color = HIGHER if mine_value > paper_value else LOWER

        ax.plot(
            [paper_value, mine_value],
            [y, y],
            color="#d7d7d7",
            linewidth=7,
            solid_capstyle="round",
            zorder=1,
        )
        ax.scatter(
            paper_value,
            y,
            s=145,
            color=PAPER,
            edgecolor="white",
            linewidth=1.2,
            zorder=3,
        )
        ax.scatter(
            mine_value,
            y,
            s=145,
            color=psych_color,
            edgecolor="white",
            linewidth=1.2,
            zorder=4,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([labels[k] for k in order], fontsize=17, color=TEXT)
    ax.invert_yaxis()
    ax.set_xlim(0.30, 0.80)
    ax.set_xticks([0.3, 0.4, 0.5, 0.6, 0.7, 0.8])
    ax.set_xlabel("Quadratic weighted kappa", fontsize=17, color=TEXT)
    ax.set_ylabel(ylabel, fontsize=17, fontweight="bold", color=TEXT, labelpad=12)
    ax.set_title(title, fontsize=22, fontweight="bold", color=TEXT, pad=20)
    ax.grid(axis="x", color=GRID, linewidth=1)
    ax.tick_params(axis="x", labelsize=16, colors="#6a6a6a")
    ax.tick_params(axis="y", length=0)

    for spine in ["top", "right", "left"]:
        ax.spines[spine].set_visible(False)
    ax.spines["bottom"].set_color("#c7c7c7")


def main():
    per_prompt_qwk = pd.read_csv("per_prompt_qwk.csv")
    trait_wise = per_prompt_qwk.groupby("trait")["qwk"].mean()
    prompt_wise = per_prompt_qwk.groupby("essay_set")["qwk"].mean()

    fig, axes = plt.subplots(1, 2, figsize=(16.705, 8.725), dpi=200)
    fig.patch.set_facecolor("white")

    fig.suptitle(
        "Psychometrics.ai implementation of Do et al. (2024):\n"
        "AI autoregressive multi-trait scoring",
        fontsize=26,
        fontweight="bold",
        color=TEXT,
        y=0.96,
    )

    draw_panel(
        axes[0],
        trait_wise,
        PAPER_TRAIT,
        TRAIT_ORDER,
        TRAIT_LABELS,
        "Trait",
        "Trait-wise QWK",
    )
    draw_panel(
        axes[1],
        prompt_wise,
        PAPER_PROMPT,
        PROMPT_ORDER,
        {i: str(i) for i in PROMPT_ORDER},
        "Prompt",
        "Prompt-wise QWK",
    )

    legend_handles = [
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=PAPER, markeredgecolor="white", markersize=12),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=HIGHER, markeredgecolor="white", markersize=12),
        plt.Line2D([0], [0], marker="o", color="none", markerfacecolor=LOWER, markeredgecolor="white", markersize=12),
    ]
    fig.legend(
        legend_handles,
        ["Paper", "Psychometrics.ai higher", "Psychometrics.ai lower"],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=16,
        handletextpad=0.6,
        columnspacing=3.4,
        bbox_to_anchor=(0.5, 0.03),
    )

    fig.subplots_adjust(left=0.15, right=0.98, top=0.76, bottom=0.15, wspace=0.33)

    output = Path("replication_fidelity_impact.jpg")
    fig.savefig(output, dpi=200, facecolor="white")
    fig.savefig("replication_fidelity.jpg", dpi=200, facecolor="white")
    plt.close(fig)

    share_dir = Path("github_share/results")
    if share_dir.exists():
        shutil.copyfile(output, share_dir / "replication_fidelity.jpg")


if __name__ == "__main__":
    main()
