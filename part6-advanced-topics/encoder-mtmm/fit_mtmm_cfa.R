# CT-CM MTMM CFA for G50 item embeddings
#
# Traits  = 6 DSM-5 domains (AN, CO, DE, DI, NE, SC)
# Methods = 2 encoders (mpnet, bge)
# Input   = 100x100 cosine similarity matrix (50 items x 2 encoders)
#
# Model constraints:
#   - Each indicator loads on its trait factor and its method factor
#   - Trait factors allowed to correlate with each other
#   - Method factors allowed to correlate with each other
#   - All trait-method covariances fixed to zero (orthogonality)
#   - Factor variances fixed to 1 (std.lv = TRUE)
#
# Fit index: RMSR (chi-square derived indices not interpretable with
#            pseudo sample size)

library(lavaan)
library(Matrix)

cos_mat_raw <- read.csv("cosine_similarity_matrix.csv", row.names = 1, check.names = FALSE)
var_info    <- read.csv("variable_info.csv", stringsAsFactors = FALSE)

var_order <- var_info$variable
cos_mat   <- as.matrix(cos_mat_raw[var_order, var_order])

# Floating-point noise from Procrustes alignment can produce tiny negative
# eigenvalues. Project to nearest positive-definite matrix.
eigs <- eigen(cos_mat, symmetric = TRUE)$values
cat(sprintf("Eigenvalue range before nearPD: [%.2e, %.2f]\n", min(eigs), max(eigs)))
cos_mat_pd <- as.matrix(nearPD(cos_mat, corr = FALSE, keepDiag = TRUE)$mat)
rownames(cos_mat_pd) <- var_order
colnames(cos_mat_pd) <- var_order
cos_mat <- cos_mat_pd
cat("nearPD applied — matrix is now positive definite.\n\n")

domains  <- c("AN", "CO", "DE", "DI", "NE", "SC")
encoders <- c("mpnet", "bge")

# Items per domain (same order as var_info)
domain_items <- lapply(domains, function(d) var_info$item_id[var_info$domain == d & var_info$encoder == "mpnet"])
names(domain_items) <- domains

# Build trait factor lines: each domain loads all items from both encoders
trait_lines <- sapply(domains, function(d) {
  items_mpnet <- paste0(domain_items[[d]], "_mpnet")
  items_bge   <- paste0(domain_items[[d]], "_bge")
  all_items   <- c(items_mpnet, items_bge)
  paste0(d, " =~ ", paste(all_items, collapse = " + "))
})

# Build method factor lines: each encoder loads all 50 of its items
method_lines <- sapply(encoders, function(enc) {
  items_enc <- paste0(var_info$item_id[var_info$encoder == enc], "_", enc)
  paste0(toupper(enc), " =~ ", paste(items_enc, collapse = " + "))
})

# Trait-method orthogonality: all 12 trait x method covariances = 0
ortho_lines <- as.vector(outer(domains, toupper(encoders), function(t, m) {
  paste0(t, " ~~ 0*", m)
}))

model <- paste(
  "# Trait factors",
  paste(trait_lines,  collapse = "\n"),
  "\n# Method factors",
  paste(method_lines, collapse = "\n"),
  "\n# Trait-method orthogonality",
  paste(ortho_lines,  collapse = "\n"),
  sep = "\n"
)

cat("=== Model syntax (first 3000 chars) ===\n")
cat(substr(model, 1, 3000), "\n...\n\n")

cat("Fitting CT-CM MTMM CFA ...\n")
fit <- cfa(
  model,
  sample.cov  = cos_mat,
  sample.nobs = 1000,
  std.lv      = TRUE,
  estimator   = "ML",
  bounds      = TRUE,
  control     = list(iter.max = 10000)
)

cat("\n=== lavaan summary ===\n")
print(summary(fit, fit.measures = TRUE, standardized = TRUE))

# RMSR
sigma_hat  <- fitted(fit)$cov
resid_mat  <- cos_mat - sigma_hat
off_diag   <- resid_mat[lower.tri(resid_mat)]
rmsr       <- sqrt(mean(off_diag^2))
cat(sprintf("\nRMSR = %.4f\n", rmsr))

# Save standardized parameter estimates
params <- parameterEstimates(fit, standardized = TRUE)
write.csv(params, "mtmm_parameters.csv", row.names = FALSE)
cat("Saved mtmm_parameters.csv\n")

# Save factor correlations
cov_params <- params[params$op == "~~" & params$lhs != params$rhs &
                     params$lhs %in% c(domains, toupper(encoders)) &
                     params$rhs %in% c(domains, toupper(encoders)), ]
write.csv(cov_params, "mtmm_factor_correlations.csv", row.names = FALSE)
cat("Saved mtmm_factor_correlations.csv\n")

# Save fit summary
fit_df <- tryCatch({
  fit_idx <- fitMeasures(fit, c("chisq", "df", "cfi", "tli", "rmsea", "srmr"))
  data.frame(index = names(fit_idx), value = as.numeric(fit_idx))
}, error = function(e) {
  cat("Note: fit measures unavailable (model did not converge).\n")
  data.frame(index = character(0), value = numeric(0))
})
fit_df <- rbind(fit_df, data.frame(index = "rmsr", value = rmsr))
fit_df <- rbind(fit_df, data.frame(index = "converged", value = as.integer(lavInspect(fit, "converged"))))
write.csv(fit_df, "mtmm_fit_measures.csv", row.names = FALSE)
cat("Saved mtmm_fit_measures.csv\n")
