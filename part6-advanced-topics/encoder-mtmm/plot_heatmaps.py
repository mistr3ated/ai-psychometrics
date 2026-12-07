"""
Two-panel heatmap of the 100x100 cosine similarity matrix:
  Upper: pre-Procrustes (raw embeddings)
  Lower: post-Procrustes (aligned embeddings)
Items ordered by domain (AN, CO, DE, DI, NE, SC) within each encoder.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from sentence_transformers import SentenceTransformer
from scipy.linalg import orthogonal_procrustes
from sklearn.preprocessing import normalize
from sklearn.metrics.pairwise import cosine_similarity

DOMAIN_ORDER = ['AN', 'CO', 'DE', 'DI', 'NE', 'SC']
DOMAIN_COLORS = {
    'AN': '#E63946', 'CO': '#F4A261', 'DE': '#2A9D8F',
    'DI': '#457B9D', 'NE': '#9B5DE5', 'SC': '#F72585'
}

items = pd.read_csv('items_clean.csv')
items['domain'] = items['ID'].str[:2]
items['domain_rank'] = items['domain'].map({d: i for i, d in enumerate(DOMAIN_ORDER)})
items = items.sort_values(['domain_rank', 'ID']).reset_index(drop=True)
texts = items['item_text'].tolist()

emb_mpnet = pd.read_csv('embeddings_mpnet.csv', index_col=0).values

print("Embedding with bge ...")
bge_model = SentenceTransformer('BAAI/bge-base-en-v1.5')
emb_bge_raw = bge_model.encode(texts, show_progress_bar=False, normalize_embeddings=False)
emb_bge_n   = normalize(emb_bge_raw, norm='l2')

R, _ = orthogonal_procrustes(emb_bge_n, emb_mpnet)
emb_bge_aligned = emb_bge_n @ R

# Labels: mpnet items then bge items, both in domain order
labels_mpnet = [f"{row.ID}" for row in items.itertuples()]
labels_bge   = [f"{row.ID}" for row in items.itertuples()]
all_labels   = labels_mpnet + labels_bge
domains_all  = list(items['domain']) * 2
encoders_all = ['mpnet'] * 50 + ['bge'] * 50

# Pre and post matrices
combined_pre  = np.vstack([emb_mpnet,      emb_bge_n])
combined_post = np.vstack([emb_mpnet, emb_bge_aligned])
mat_pre  = cosine_similarity(combined_pre)
mat_post = cosine_similarity(combined_post)

# --- Plot ---
from matplotlib.colors import LinearSegmentedColormap

# Navy → white → burnt orange
consulting_cmap = LinearSegmentedColormap.from_list(
    'consulting',
    ['#003366', '#1a6faf', '#ffffff', '#e8a838', '#c0392b'],
    N=256
)

BG    = '#f7f7f7'
PANEL = '#ffffff'
TEXT  = '#1a1a2a'
GRID  = '#333333'

fig, axes = plt.subplots(2, 1, figsize=(14, 24))
fig.patch.set_facecolor(BG)

vmin, vmax = -1, 1

for ax, mat, title, label in zip(
        axes, [mat_pre, mat_post],
        ['Pre-Procrustes', 'Post-Procrustes'],
        ['A', 'B']):

    ax.set_facecolor(PANEL)
    im = ax.imshow(mat, cmap=consulting_cmap, vmin=vmin, vmax=vmax,
                   aspect='auto', interpolation='nearest')

    counts = [len(items[items['domain'] == d]) for d in DOMAIN_ORDER]
    boundaries = np.cumsum(counts)[:-1]
    for b in boundaries:
        for offset in [0, 50]:
            ax.axhline(b - 0.5 + offset, color=GRID, lw=0.7, alpha=0.6)
            ax.axvline(b - 0.5 + offset, color=GRID, lw=0.7, alpha=0.6)

    ax.axhline(49.5, color=GRID, lw=2.2, alpha=1.0)
    ax.axvline(49.5, color=GRID, lw=2.2, alpha=1.0)

    # Domain colour strips
    strip_width = 2.5
    for i, dom in enumerate(domains_all):
        color = DOMAIN_COLORS[dom]
        ax.add_patch(mpatches.Rectangle(
            (-strip_width * 2 - 0.5, i - 0.5), strip_width, 1,
            color=color, clip_on=False, transform=ax.transData))
        ax.add_patch(mpatches.Rectangle(
            (i - 0.5, 100 + 0.5), 1, strip_width,
            color=color, clip_on=False, transform=ax.transData))

    # Encoder labels
    for x, txt in [(25, 'mpnet'), (75, 'bge')]:
        ax.text(x, -6, txt, color=TEXT, ha='center', va='bottom',
                fontsize=11, fontweight='bold', fontfamily='sans-serif')
    for y, txt in [(25, 'mpnet'), (75, 'bge')]:
        ax.text(-9, y, txt, color=TEXT, ha='right', va='center',
                fontsize=11, fontweight='bold', fontfamily='sans-serif', rotation=90)

    # Panel label
    ax.text(-0.06, 1.02, label, transform=ax.transAxes,
            fontsize=18, fontweight='bold', color=TEXT, va='top')

    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor('#cccccc')
        spine.set_linewidth(0.8)

    ax.set_title(title, color=TEXT, fontsize=14, fontweight='bold',
                 pad=18, fontfamily='sans-serif')

    cb = fig.colorbar(im, ax=ax, fraction=0.02, pad=0.025)
    cb.ax.yaxis.set_tick_params(color=TEXT)
    cb.outline.set_edgecolor('#cccccc')
    plt.setp(cb.ax.yaxis.get_ticklabels(), color=TEXT, fontsize=9)
    cb.set_label('Cosine similarity', color=TEXT, fontsize=10)

# Domain legend
patches = [mpatches.Patch(color=DOMAIN_COLORS[d], label=d) for d in DOMAIN_ORDER]
fig.legend(handles=patches, loc='lower center', ncol=6, fontsize=11,
           framealpha=1.0, labelcolor=TEXT,
           bbox_to_anchor=(0.5, 0.005), facecolor=BG, edgecolor='#cccccc')

fig.suptitle('G50 Item Embedding Cosine Similarity\nmpnet vs bge — Pre and Post Procrustes Rotation',
             color=TEXT, fontsize=16, fontweight='bold', y=0.995,
             fontfamily='sans-serif')

plt.tight_layout(rect=[0, 0.04, 1, 0.985])
plt.savefig('mtmm_heatmap.png', dpi=150, bbox_inches='tight',
            facecolor=fig.get_facecolor())
print("Saved mtmm_heatmap.png")
