"""
Embed G50 items with two encoders (mpnet, bge) and compute the combined
100x100 cosine similarity matrix for CT-CM MTMM CFA.

mpnet is the reference space. bge embeddings are Procrustes-aligned to mpnet
before stacking, so cross-encoder cosines are meaningful.

Variable naming: {ITEM_ID}_mpnet and {ITEM_ID}_bge
Row/column order: all mpnet items (domain order) then all bge items (same order).
"""

import pandas as pd
import numpy as np
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import normalize
from scipy.linalg import orthogonal_procrustes

DOMAIN_ORDER = ['AN', 'CO', 'DE', 'DI', 'NE', 'SC']

items = pd.read_csv('items_clean.csv')
items['domain'] = items['ID'].str[:2]
items['domain_rank'] = items['domain'].map({d: i for i, d in enumerate(DOMAIN_ORDER)})
items = items.sort_values(['domain_rank', 'ID']).reset_index(drop=True)

print(f"Items loaded: {len(items)}")
print(items.groupby('domain').size().to_dict())

texts = items['item_text'].tolist()

print("\nEmbedding with all-mpnet-base-v2 ...")
mpnet_model = SentenceTransformer('all-mpnet-base-v2')
emb_mpnet = mpnet_model.encode(texts, show_progress_bar=True, normalize_embeddings=False)

print("\nEmbedding with BAAI/bge-base-en-v1.5 ...")
bge_model = SentenceTransformer('BAAI/bge-base-en-v1.5')
emb_bge = bge_model.encode(texts, show_progress_bar=True, normalize_embeddings=False)

# L2-normalise both to unit sphere before alignment
emb_mpnet_n = normalize(emb_mpnet, norm='l2')
emb_bge_n   = normalize(emb_bge,   norm='l2')

# Procrustes: find orthogonal R that best maps bge onto mpnet space
# orthogonal_procrustes(A, B) returns R minimising ||A @ R - B||_F
R, _ = orthogonal_procrustes(emb_bge_n, emb_mpnet_n)
emb_bge_aligned = emb_bge_n @ R

print("\nProcrustes alignment done.")
print(f"  Pre-alignment  same-item cosine: mean={np.mean([np.dot(emb_mpnet_n[i], emb_bge_n[i]) for i in range(50)]):.4f}")
print(f"  Post-alignment same-item cosine: mean={np.mean([np.dot(emb_mpnet_n[i], emb_bge_aligned[i]) for i in range(50)]):.4f}")

labels_mpnet = [f"{row.ID}_mpnet" for row in items.itertuples()]
labels_bge   = [f"{row.ID}_bge"   for row in items.itertuples()]
all_labels   = labels_mpnet + labels_bge

all_embeddings = np.vstack([emb_mpnet_n, emb_bge_aligned])

print("\nComputing 100x100 cosine similarity matrix ...")
cos_sim = cosine_similarity(all_embeddings)

cos_df = pd.DataFrame(cos_sim, index=all_labels, columns=all_labels)
cos_df.to_csv('cosine_similarity_matrix.csv')
print("Saved cosine_similarity_matrix.csv")

var_info = pd.DataFrame({
    'variable': all_labels,
    'item_id':  list(items['ID']) * 2,
    'domain':   list(items['domain']) * 2,
    'encoder':  ['mpnet'] * 50 + ['bge'] * 50,
})
var_info.to_csv('variable_info.csv', index=False)
print("Saved variable_info.csv")

pd.DataFrame(emb_mpnet_n,      index=items['ID']).to_csv('embeddings_mpnet.csv')
pd.DataFrame(emb_bge_aligned,  index=items['ID']).to_csv('embeddings_bge.csv')
print("Saved embeddings_mpnet.csv and embeddings_bge.csv")
