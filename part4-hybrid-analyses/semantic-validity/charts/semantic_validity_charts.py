"""Cosine similarity heatmaps: trait frameworks vs moral foundations (book style).
Same computation as ../original/moral-foundations.ipynb (all-MiniLM-L6-v2 on the definitions)."""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs

df = pd.read_csv(HERE.parent / "aipsych_moralfoundations.csv")
emb = SentenceTransformer("all-MiniLM-L6-v2", device="cpu").encode(df["definition"].tolist(), batch_size=8)
moral = df["framework"] == "moral"
col_labels = [l.replace("Opression", "Oppression").replace(" /", "/").replace("/", "/\n") for l in df.loc[moral, "label"]]


def heatmap(rows_mask, ylabel, title, stem, vmax=.6):
    rows = [r.replace("Opression", "Oppression").replace(" /", "/") for r in df.loc[rows_mask, "label"].str.strip()]
    sim = cosine_similarity(emb[rows_mask.values], emb[moral.values])
    print(stem, np.round(sim, 2).tolist()[0])
    h = 1.0 + 0.42 * len(rows)
    fig, ax = plt.subplots(figsize=(cs.WIDTH, max(h, 3.2)))
    im = ax.imshow(sim, cmap=cs.SEQ, vmin=0, vmax=vmax, aspect="auto")
    for i in range(sim.shape[0]):
        for j in range(sim.shape[1]):
            ax.text(j, i, cs.nz(sim[i, j]), ha="center", va="center", fontsize=8.5,
                    color="white" if sim[i, j] > .75 * vmax else cs.INK)
    ax.set_xticks(range(len(col_labels))); ax.set_xticklabels(col_labels, fontsize=8.5, color=cs.INK)
    ax.set_yticks(range(len(rows))); ax.set_yticklabels(rows, fontsize=9.5, color=cs.INK)
    ax.xaxis.tick_top(); ax.tick_params(which="both", length=0)
    ax.set_xticks(np.arange(-.5, len(col_labels)), minor=True); ax.set_yticks(np.arange(-.5, len(rows)), minor=True)
    ax.grid(which="minor", color="white", lw=1.5); ax.grid(which="major", visible=False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_xlabel("Moral foundations"); ax.xaxis.set_label_position("top"); ax.set_ylabel(ylabel)
    ax.set_title(title, pad=58)
    ticks = [0, .2, .4, .6] if vmax < 1 else [0, .25, .5, .75, 1]
    cb = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02, ticks=ticks)
    cb.ax.set_yticklabels([cs.nz(t) for t in ticks]); cb.outline.set_visible(False)
    cb.set_label("Cosine similarity", color=cs.INK)
    cs.save(fig, HERE / stem)


heatmap(df["framework"] == "typical", "Typical traits", "Cosine similarity heatmap", "typical_traits_heatmap")
heatmap(df["framework"] == "maladaptive", "Maladaptive traits", "Cosine similarity heatmap", "darktraits_heatmap")
heatmap(df["framework"] == "values", "Values traits", "Cosine similarity heatmap", "values_heatmap")
heatmap(moral, "Moral foundations", "Cosine similarity heatmap among moral foundations", "cosine_similarity_moral_heatmap", vmax=1)
