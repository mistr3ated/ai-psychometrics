"""Frozen-embedding scoring charts (book style). Same computations as ../original/frozen-embeddings-sas-q10.ipynb:
Score1 distribution, t-SNE of all-MiniLM-L6-v2 embeddings (seed 42), tuned ranking with the Nadeau-Bengio test, QWK heatmap."""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy import stats

os.environ.setdefault("HF_HUB_OFFLINE", "1")
HERE = Path(__file__).resolve().parent
ORIG = HERE.parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs

RANDOM_SEED = 42
df = pd.read_csv(ORIG / "q10_full.csv")
y = df["Score1"].to_numpy()
SCORE_COL = {0: "#7A9CC6", 1: cs.CORAL["strong"], 2: cs.CORAL["accent"]}

# 1. Score distribution
vc = df["Score1"].value_counts().sort_index(); print("counts", vc.to_dict())
fig, ax = plt.subplots(figsize=(cs.WIDTH * .7, 3.6))
ax.bar(vc.index.astype(str), vc.values, color=cs.CORAL["strong"], width=.6)
for i, v in enumerate(vc.values):
    ax.text(i, v + 12, str(v), ha="center", va="bottom", fontsize=10, fontweight="bold", color=cs.INK)
ax.set_xlabel("Score1"); ax.set_ylabel("Count"); ax.set_title("Score1 distribution (Q10, n = 1,640)")
cs.save(fig, HERE / "artifact1")

# 2. t-SNE of frozen embeddings
from sentence_transformers import SentenceTransformer
from sklearn.manifold import TSNE
X = SentenceTransformer("all-MiniLM-L6-v2").encode(df["EssayText"].tolist(), show_progress_bar=False)
X2 = TSNE(n_components=2, random_state=RANDOM_SEED, perplexity=30).fit_transform(X)
fig, ax = plt.subplots(figsize=(cs.WIDTH * .8, 5))
for s in [0, 1, 2]:
    m = y == s
    ax.scatter(X2[m, 0], X2[m, 1], s=9, alpha=.65, color=SCORE_COL[s], label=str(s), lw=0)
ax.legend(title="Score1", markerscale=2.2); ax.grid(True, axis="both")
ax.set_xlabel("t-SNE dim 1"); ax.set_ylabel("t-SNE dim 2"); ax.set_title("Frozen embeddings: t-SNE projection colored by Score1")
cs.save(fig, HERE / "artifact2")

# 3. Ranking (same test as the notebook)
raw = pd.read_csv(ORIG / "nested_cv_tuning_7models_raw_results.csv")
means = raw.mean().sort_values(ascending=False); best = means.index[0]; bv = raw[best].to_numpy()
n_test = len(df) // 5; n_train = len(df) - n_test
def p_corr(d):
    n = len(d); se = np.sqrt((1 / n + n_test / n_train) * d.var(ddof=1)); t = d.mean() / se
    return 2 * (1 - stats.t.cdf(abs(t), n - 1))
rank = pd.DataFrame({"QWK": means, "std": raw[means.index].std(),
                     "p": [np.nan if k == best else p_corr(bv - raw[k].to_numpy()) for k in means.index]})
print(rank.round(3))
pdf = rank.sort_values("QWK")
cols = [cs.YELLOW["accent"] if k == best else (cs.CORAL["accent"] if p < .05 else cs.CORAL["strong"]) for k, p in zip(pdf.index, pdf["p"].fillna(1))]
fig, ax = plt.subplots(figsize=(cs.WIDTH, 5))
ax.barh(pdf.index, pdf["QWK"], xerr=pdf["std"], color=cols, height=.65, error_kw=dict(ecolor=cs.GREY, lw=1, capsize=3))
for i, (q, s, p) in enumerate(zip(pdf["QWK"], pdf["std"], pdf["p"])):
    ax.text(q + s + .012, i, "best" if np.isnan(p) else f"p = {cs.nz(p, 3)}", va="center", fontsize=9, color=cs.INK)
ax.set_xlim(0, 1.0); cs.nz_axis(ax, "x", 1); ax.grid(axis="x"); ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
ax.set_xlabel("QWK (mean ± SD across 50 tuned fold evaluations)")
ax.set_title("Tuned model × preprocessing ranking")
cs.subtitle(ax, "Yellow = best, dark coral = significantly worse (p < .05)")
cs.save(fig, HERE / "artifact3")

# 4. Heatmap of mean QWK
h = raw.mean().rename("QWK").to_frame()
h[["Model", "Prep"]] = h.index.to_series().str.extract(r"^(.*) \((.*)\)$")
hp = h.pivot(index="Model", columns="Prep", values="QWK")[["raw", "PCA(50)"]].sort_values("raw", ascending=False)
fig, ax = plt.subplots(figsize=(cs.WIDTH * .62, 4.4))
im = ax.imshow(hp.values, cmap=cs.SEQ, vmin=hp.values.min() - .02, vmax=hp.values.max(), aspect="auto")
for i in range(hp.shape[0]):
    for j in range(2):
        v = hp.values[i, j]
        ax.text(j, i, cs.nz(v, 3), ha="center", va="center", fontsize=10, color="white" if v > hp.values.max() - .03 else cs.INK)
ax.set_xticks([0, 1]); ax.set_xticklabels(hp.columns); ax.set_yticks(range(len(hp))); ax.set_yticklabels(hp.index, color=cs.INK)
ax.set_xticks([.5], minor=True); ax.set_yticks(np.arange(-.5, len(hp)), minor=True)
ax.grid(which="minor", color="white", lw=2); ax.grid(which="major", visible=False); ax.tick_params(which="both", length=0)
for s in ax.spines.values(): s.set_visible(False)
ax.set_xlabel("Preprocessing"); ax.set_title("Tuned mean QWK: model × preprocessing")
cb = fig.colorbar(im, ax=ax, fraction=.05, pad=.03); cb.outline.set_visible(False)
cb.ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: cs.nz(v, 2))); cb.set_label("QWK")
cs.save(fig, HERE / "artifact4")

# 5. Ranking table (same numbers as the notebook's ranking table)
tbl = rank.copy(); tbl["diff"] = tbl["QWK"] - tbl["QWK"].iloc[0]
cols = ["Model (preprocessing)", "Rank", "QWK", "Difference\nfrom best", "p-value\n(corrected)", "SD"]
rows = [[k, str(i + 1), cs.nz(r.QWK, 4), "–" if i == 0 else cs.nz(r["diff"], 4), "–" if np.isnan(r.p) else cs.nz(r.p, 4), cs.nz(r["std"], 4)]
        for i, (k, r) in enumerate(tbl.iterrows())]
fig, ax = plt.subplots(figsize=(cs.WIDTH * 1.15, 5.6)); ax.axis("off")
t = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center", colWidths=[.27, .08, .11, .19, .19, .1])
t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 1.55)
for (r, c), cell in t.get_celld().items():
    cell.set_edgecolor("white"); cell.set_linewidth(1.2)
    if r == 0:
        cell.set_facecolor("white"); cell.get_text().set_fontweight("bold"); cell.get_text().set_color(cs.INK)
        cell.visible_edges = "B"; cell.set_edgecolor(cs.INK); cell.set_height(cell.get_height() * 1.9)
        continue
    p = tbl["p"].iloc[r - 1]
    cell.set_facecolor(cs.YELLOW["strong"] if r == 1 else cs.CORAL["strong"] if p < .05 else ("#F7F7F7" if r % 2 else "white"))
    cell.get_text().set_color(cs.INK)
ax.set_title("Final ranking: 7 models × 2 preprocessing (tuned, 50-fold Nadeau-Bengio test)", pad=4)
cs.save(fig, HERE / "artifact5")
