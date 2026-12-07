"""Recolour the RAG box plot saved in the GitHub notebook (cell 17 output; item-level data not saved). Only colours change.
Each pixel is modelled as white + a*(fill - white) + b*(black - white); fills are swapped and the mix kept,
so semi-transparent points and their grey outlines keep their shading. Orange median lines become dark grey."""
from pathlib import Path
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
import base64, io, json
nb = json.load(open(HERE.parent / "rag-ipip-reranking.ipynb"))
png = [o["data"]["image/png"] for o in nb["cells"][17]["outputs"] if "image/png" in o.get("data", {})][0]
im = np.asarray(Image.open(io.BytesIO(base64.b64decode(png))).convert("RGB")).astype(float)
W, K = np.full(3, 255.), np.zeros(3)
MAP = [((255, 182, 193), (248, 193, 140)),   # RAG: pink -> peach #F8C18C (decoder generation)
       ((152, 216, 200), (244, 163, 160)),   # re-ranked RAG: mint -> coral #F4A3A0 (cross-encoder re-ranker)
       ((173, 216, 230), (185, 204, 227))]   # non-RAG: light blue -> light blue-grey #B9CCE3
flat = im.reshape(-1, 3); out = flat.copy()
r, g, b = flat.T
median = (r > 200) & (r - b > 100) & (g > 80) & (g < 205)          # matplotlib orange #FF7F0E and its blends
out[median] = [34, 34, 34]
done = median.copy()
for src, dst in MAP:
    s, d = np.array(src, float), np.array(dst, float)
    A = np.stack([s - W, K - W], 1)                                    # 3x2 basis
    coef, *_ = np.linalg.lstsq(A, (flat - W).T, rcond=None)            # 2xN
    a, k = coef
    resid = np.linalg.norm((flat - W).T - A @ coef, axis=0)
    m = (a > .08) & (resid < 6) & (k > -.05) & ~done
    out[m] = W + np.outer(a[m], d - W) + np.outer(k[m], K - W)
    done |= m
print("fills:", int((done & ~median).sum()), "median px:", int(median.sum()))
O = np.clip(out, 0, 255).reshape(im.shape)
M = median.reshape(im.shape[:2])
# antialiased rows just above/below each median line: take the plain fill from two rows further out
for dy in (-1, 1):
    nb = np.roll(M, dy, axis=0) & ~M
    ys, xs = np.nonzero(nb)
    O[ys, xs] = O[np.clip(ys + dy, 0, O.shape[0] - 1), xs]
Image.fromarray(O.astype(np.uint8)).save(HERE / "rag_similarity_boxplot.png")
