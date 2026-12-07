import pandas as pd
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

df = pd.read_csv("items.csv")
emb = SentenceTransformer("all-MiniLM-L6-v2").encode(df["item_text"].tolist())
sim = cosine_similarity(emb)
np.fill_diagonal(sim, 1)
pd.DataFrame(sim, index=df["ID"], columns=df["ID"]).to_csv("similarity_matrix.csv")
