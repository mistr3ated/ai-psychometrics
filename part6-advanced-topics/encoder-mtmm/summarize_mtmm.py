"""
Summarize CT-CM MTMM CFA results.

Prints:
  - Fit measures
  - Factor correlation matrix (traits x traits, methods x methods, traits x methods)
  - Mean trait loadings per domain (convergent validity evidence)
  - Mean method loadings per encoder (method effect size)
"""

import pandas as pd
import numpy as np

DOMAINS  = ['AN', 'CO', 'DE', 'DI', 'NE', 'SC']
ENCODERS = ['MPNET', 'BGE']
FACTORS  = DOMAINS + ENCODERS

params    = pd.read_csv('mtmm_parameters.csv')
factor_cors = pd.read_csv('mtmm_factor_correlations.csv')
fit       = pd.read_csv('mtmm_fit_measures.csv')
var_info  = pd.read_csv('variable_info.csv')

print("=" * 60)
print("FIT MEASURES")
print("=" * 60)
print(fit.to_string(index=False))
print("(CFI/TLI/RMSEA reflect arbitrary sample.nobs=1000; interpret RMSR only)")

# Factor correlation matrix
print("\n" + "=" * 60)
print("FACTOR CORRELATION MATRIX")
print("=" * 60)
cor_matrix = pd.DataFrame(np.eye(len(FACTORS)), index=FACTORS, columns=FACTORS)
for _, row in factor_cors.iterrows():
    lhs, rhs, est = row['lhs'], row['rhs'], row['std.all']
    if lhs in FACTORS and rhs in FACTORS:
        cor_matrix.loc[lhs, rhs] = est
        cor_matrix.loc[rhs, lhs] = est
print(cor_matrix.round(3).to_string())

print("\n  Trait-trait (upper triangle):")
tt = cor_matrix.loc[DOMAINS, DOMAINS]
vals = [tt.iloc[i, j] for i in range(len(DOMAINS)) for j in range(i+1, len(DOMAINS))]
print(f"  Mean = {np.mean(vals):.3f}  Min = {np.min(vals):.3f}  Max = {np.max(vals):.3f}")

print("\n  Method-method correlation (MPNET x BGE):")
print(f"  r = {cor_matrix.loc['MPNET', 'BGE']:.3f}")

# Loadings
loadings = params[(params['op'] == '=~') & (params['std.all'].notna())].copy()
loadings['encoder'] = loadings['rhs'].str.extract(r'_(mpnet|bge)$')[0].str.upper()
loadings['domain']  = loadings['rhs'].str[:2]

print("\n" + "=" * 60)
print("TRAIT LOADINGS (std.all) — convergent validity")
print("=" * 60)
trait_loads = loadings[loadings['lhs'].isin(DOMAINS)]
summary = (trait_loads.groupby(['lhs', 'encoder'])['std.all']
           .agg(['mean', 'min', 'max'])
           .round(3))
print(summary.to_string())

print("\n" + "=" * 60)
print("METHOD LOADINGS (std.all) — method effect size")
print("=" * 60)
method_loads = loadings[loadings['lhs'].isin(ENCODERS)]
summary2 = (method_loads.groupby(['lhs', 'domain'])['std.all']
            .agg(['mean', 'min', 'max'])
            .round(3))
print(summary2.to_string())

# Discriminant validity: are trait correlations < trait loadings?
mean_trait_loading = trait_loads['std.all'].abs().mean()
mean_trait_cor = np.mean(np.abs(vals))
print("\n" + "=" * 60)
print("DISCRIMINANT VALIDITY SUMMARY")
print("=" * 60)
print(f"  Mean |trait loading|  = {mean_trait_loading:.3f}")
print(f"  Mean |trait-trait r|  = {mean_trait_cor:.3f}")
print(f"  Discriminant check OK = {mean_trait_cor < mean_trait_loading}")
