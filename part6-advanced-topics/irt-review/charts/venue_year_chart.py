"""IRT papers by venue and year (book style). Data: ../original/coded_papers.csv (same counting as 05_Venue_analysis.ipynb)."""
import sys
from pathlib import Path
from collections import defaultdict
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs

df = pd.read_csv(HERE.parent / "coded_papers.csv")
venue_year = defaultdict(lambda: defaultdict(int))
for _, row in df.iterrows():
    year, venue = row.get("year"), row.get("venue")
    if pd.notna(year) and pd.notna(venue):
        year, venue = str(year).strip(), str(venue).strip().upper()
        if year.isdigit() and venue:
            venue_year[venue][int(year)] += 1
years = list(range(2017, max(y for v in venue_year.values() for y in v) + 1))
venues = sorted(venue_year)
m = np.array([[venue_year[v].get(y, 0) for y in years] for v in venues])
m = np.vstack([m.sum(axis=0, keepdims=True), m])
labels = ["All venues"] + venues
print(dict(zip(years, m[0])))

fig, ax = plt.subplots(figsize=(cs.WIDTH, 5.2))
ax.imshow(np.where(m > 0, m, np.nan), cmap=cs.SEQ, aspect="auto", vmin=0, vmax=m.max())
ax.set_xticks(range(len(years))); ax.set_xticklabels(years)
ax.set_yticks(range(len(labels))); ax.set_yticklabels(labels, color=cs.INK)
ax.get_yticklabels()[0].set_fontweight("bold")
for i in range(m.shape[0]):
    for j in range(m.shape[1]):
        if m[i, j] > 0:
            ax.text(j, i, str(m[i, j]), ha="center", va="center", fontsize=9.5,
                    fontweight="bold" if i == 0 else "normal", color="white" if m[i, j] > .6 * m.max() else cs.INK)
ax.axhline(0.5, color="#BBBBBB", lw=0.8)
ax.set_xticks(np.arange(-.5, len(years)), minor=True); ax.set_yticks(np.arange(-.5, len(labels)), minor=True)
ax.grid(which="minor", color="white", lw=1.5); ax.grid(which="major", visible=False)
ax.tick_params(which="both", length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_title("All papers by venue and year (2017–present)")
cs.subtitle(ax, "Number of papers")
key = ("Venue key:\n"
       "AAAI – AAAI Conference on Artificial Intelligence\n"
       "ACL – Annual Meeting of the Association for Computational Linguistics\n"
       "EACL – European Chapter of the Association for Computational Linguistics\n"
       "NAACL – North American Chapter of the Association for Computational Linguistics\n"
       "EMNLP – Empirical Methods in Natural Language Processing\n"
       "TACL – Transactions of the Association for Computational Linguistics\n"
       "ICML – International Conference on Machine Learning\n"
       "ICLR – International Conference on Learning Representations\n"
       "NEURIPS – Neural Information Processing Systems")
fig.text(0.02, -0.01, key, ha="left", va="top", fontsize=8, color=cs.GREY, linespacing=1.4)
cs.save(fig, HERE / "venue_year_heatmap")
