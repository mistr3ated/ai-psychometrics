"""NPCR charts, book style. Data: ../original/epoch_log.csv and fold_summary.csv."""
import sys
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs

ep = pd.read_csv(HERE.parent / "epoch_log.csv")
fo = pd.read_csv(HERE.parent / "fold_summary.csv")
by = ep.groupby("epoch")


def band_chart(col, title, sub, ylabel, stem, log=False, digits=2):
    m, lo, hi = by[col].mean(), by[col].min(), by[col].max()
    fig, ax = plt.subplots(figsize=(cs.WIDTH, 3.6))
    ax.fill_between(m.index, lo, hi, color=cs.CORAL["fill"], lw=0, label="Range across the 5 folds")
    ax.plot(m.index, m, color=cs.CORAL["accent"], lw=2.2, label="5-fold mean")
    ax.annotate(f"5-fold mean\n{cs.nz(m.iloc[-1], digits)}", (m.index[-1], m.iloc[-1]), xytext=(8, 0),
                textcoords="offset points", va="center", fontsize=10, color=cs.CORAL["accent"], fontweight="bold")
    if log:
        ax.set_yscale("log")
        from matplotlib.ticker import FixedLocator, NullFormatter
        ax.yaxis.set_major_locator(FixedLocator([.1, .03, .01, .003]))
        ax.yaxis.set_minor_formatter(NullFormatter())
        cs.nz_axis(ax, "y", 3)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: cs.nz(v, 3).rstrip("0")))
    else:
        cs.nz_axis(ax, "y", 2)
    ax.set_xlabel("Epoch"); ax.set_ylabel(ylabel)
    ax.set_xticks([1, 5, 10, 15, 20]); ax.set_xlim(1, 20)
    ax.set_title(title); cs.subtitle(ax, sub)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    cs.save(fig, HERE / stem)


band_chart("avg_loss", "NPCR training loss", "5-fold mean, with the range across folds shaded behind it",
           "Average training loss (log scale)", "training_loss_by_epoch", log=True, digits=4)
band_chart("valid_qwk", "NPCR validation QWK", "5-fold mean, with the range across folds shaded behind it",
           "Validation QWK", "valid_qwk_by_epoch", digits=3)

fig, ax = plt.subplots(figsize=(cs.WIDTH, 3.6))
x = [f"Fold {i}" for i in fo["fold"]]
bars = ax.bar(x, fo["test_qwk"], color=cs.CORAL["strong"], width=0.6, zorder=2)
for b, v in zip(bars, fo["test_qwk"]):
    ax.text(b.get_x() + b.get_width() / 2, v + .003, cs.nz(v, 3), ha="center", va="bottom", fontsize=10, color=cs.INK, fontweight="bold", zorder=4,
            bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
mean = fo["test_qwk"].mean()
ax.axhline(.851, color=cs.INK, ls="--", lw=1.4, label="Paper: .851", zorder=1)
ax.axhline(mean, color=cs.GREY, ls=":", lw=1.6, zorder=1, label=f"5-fold mean: {cs.nz(mean, 3)}")
ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
ax.set_ylim(.70, .90); cs.nz_axis(ax, "y", 3); ax.set_ylabel("Test QWK")
ax.set_title("NPCR test QWK by fold"); cs.subtitle(ax, "Held-out test QWK at each fold's best-validation checkpoint")
cs.save(fig, HERE / "test_qwk_by_fold")
