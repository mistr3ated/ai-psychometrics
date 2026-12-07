"""MTMM heatmaps of mpnet and bge item embeddings, before and after Procrustes (book style).
Same computation as ../original/plot_heatmaps.py (bge re-encoded from the cached BAAI/bge-base-en-v1.5)."""
import os, sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap

os.environ.setdefault("HF_HUB_OFFLINE", "1")
from sentence_transformers import SentenceTransformer
from scipy.linalg import orthogonal_procrustes
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

HERE = Path(__file__).resolve().parent
ORIG = HERE.parent
sys.path.insert(0, str(HERE.parents[2]))
import chart_style as cs

DOMAIN_ORDER = ['AN', 'CO', 'DE', 'DI', 'NE', 'SC']
DOMAIN_COLORS = dict(zip(DOMAIN_ORDER, cs.SERIES))

items = pd.read_csv(ORIG / 'items_clean.csv')
items['domain'] = items['ID'].str[:2]
items['domain_rank'] = items['domain'].map({d: i for i, d in enumerate(DOMAIN_ORDER)})
items = items.sort_values(['domain_rank', 'ID']).reset_index(drop=True)
emb_mpnet = pd.read_csv(ORIG / 'embeddings_mpnet.csv', index_col=0).loc[items['ID']].values
emb_bge_n = normalize(SentenceTransformer('BAAI/bge-base-en-v1.5').encode(items['item_text'].tolist(), normalize_embeddings=False), norm='l2')
R, _ = orthogonal_procrustes(emb_bge_n, emb_mpnet)
mat_pre = cosine_similarity(np.vstack([emb_mpnet, emb_bge_n]))
mat_post = cosine_similarity(np.vstack([emb_mpnet, emb_bge_n @ R]))
saved = pd.read_csv(ORIG / 'cosine_similarity_matrix.csv', index_col=0).values
print('max |post - saved matrix| =', float(np.abs(mat_post - saved).max()))

cmap = LinearSegmentedColormap.from_list('book_div', ['#4F6F99', '#7A9CC6', '#FFFFFF', cs.CORAL['strong'], cs.CORAL['accent']])
domains_all = list(items['domain']) * 2
counts = [int((items['domain'] == d).sum()) for d in DOMAIN_ORDER]

fig, axes = plt.subplots(2, 1, figsize=(cs.WIDTH, 13.2))
for ax, mat, title, label in zip(axes, [mat_pre, mat_post], ['Pre-Procrustes', 'Post-Procrustes'], ['A', 'B']):
    im = ax.imshow(mat, cmap=cmap, vmin=-1, vmax=1, interpolation='nearest')
    for b in np.cumsum(counts)[:-1]:
        for off in [0, 50]:
            ax.axhline(b - .5 + off, color='#999999', lw=0.5); ax.axvline(b - .5 + off, color='#999999', lw=0.5)
    ax.axhline(49.5, color=cs.INK, lw=1.6); ax.axvline(49.5, color=cs.INK, lw=1.6)
    for i, dom in enumerate(domains_all):
        ax.add_patch(mpatches.Rectangle((-3.6, i - .5), 2.2, 1, color=DOMAIN_COLORS[dom], clip_on=False))
        ax.add_patch(mpatches.Rectangle((i - .5, 100.9), 1, 2.2, color=DOMAIN_COLORS[dom], clip_on=False))
    for v, txt in [(25, 'mpnet'), (75, 'bge')]:
        ax.text(v, -2, txt, ha='center', va='bottom', fontsize=10, fontweight='bold', color=cs.INK)
        ax.text(-5, v, txt, ha='right', va='center', fontsize=10, fontweight='bold', color=cs.INK, rotation=90)
    ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
    for s in ax.spines.values(): s.set_visible(False)
    ax.set_title(f'{label}.  {title}', pad=22)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.03, ticks=[-1, -.5, 0, .5, 1])
    cb.ax.set_yticklabels([cs.nz(t, 1) for t in [-1, -.5, 0, .5, 1]]); cb.outline.set_visible(False)
    cb.set_label('Cosine similarity', color=cs.INK)
fig.legend(handles=[mpatches.Patch(color=DOMAIN_COLORS[d], label=d) for d in DOMAIN_ORDER],
           loc='lower center', ncol=6, bbox_to_anchor=(0.45, 0.0))
fig.suptitle('G50 item embedding cosine similarity\nmpnet vs bge: pre and post Procrustes rotation', x=0.06, ha='left', fontsize=13, fontweight='bold', y=0.995)
plt.tight_layout(rect=[0, 0.02, 1, 0.985])
cs.save(fig, HERE / 'mtmm_heatmap')
