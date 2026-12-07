# Pseudo-MTMM-G50

CT-CM MTMM CFA applied to G50 item embeddings.

**Traits**  = 6 DSM-5 domains (AN, CO, DE, DI, NE, SC)  
**Methods** = 2 encoders: `all-mpnet-base-v2`, `BAAI/bge-base-en-v1.5`

The 50 items are embedded by each encoder, giving 100 item-encoder vectors.
The 100×100 cosine similarity matrix is the single input to the CT-CM CFA,
consistent with standard MTMM practice (one combined matrix, not separate per-method matrices).

## Model

Correlated Traits, Correlated Methods (CT-CM):
- Each item-encoder indicator loads on its trait factor and its method factor
- Trait factors allowed to correlate with each other
- Method factors allowed to correlate with each other
- All trait × method covariances fixed to zero (orthogonality assumption)
- Factor variances fixed to 1 (`std.lv = TRUE`)

## Pipeline

```
python embed_items.py       # embeddings + 100x100 cosine similarity matrix
Rscript fit_mtmm_cfa.R      # CT-CM CFA; writes mtmm_parameters.csv, mtmm_factor_correlations.csv, mtmm_fit_measures.csv
python summarize_mtmm.py    # prints validity summary
```

## Files

| File | Description |
|---|---|
| `items_clean.csv` | 50 G50 items with IDs |
| `embed_items.py` | Embeds items; writes cosine_similarity_matrix.csv, variable_info.csv, embeddings_*.csv |
| `fit_mtmm_cfa.R` | Fits CT-CM CFA in lavaan |
| `summarize_mtmm.py` | Summarizes trait/method loadings and factor correlations |
| `cosine_similarity_matrix.csv` | 100×100 cosine similarity matrix (generated) |
| `variable_info.csv` | Variable-to-domain-to-encoder mapping (generated) |
| `mtmm_parameters.csv` | Full standardized parameter estimates (generated) |
| `mtmm_factor_correlations.csv` | Factor covariance/correlation table (generated) |
| `mtmm_fit_measures.csv` | Fit indices including RMSR (generated) |

## Fit assessment

RMSR is the primary fit index (consistent with the rest of the project).
CFI/TLI/RMSEA are printed but should not be interpreted — they reflect
the arbitrary `sample.nobs = 1000` passed to lavaan.

## Dependencies

- Python: `sentence-transformers`, `scikit-learn`, `pandas`, `numpy`
- R: `lavaan`
