source("utils.R")
library(lavaan); library(clue); library(GPArotation)

target <- matrix(0, nrow = length(items), ncol = length(scales), dimnames = list(items, scales))
for (i in seq_along(scales)) target[grep(paste0("^", scales[i]), items), i] <- 1

daal <- function(L) {
  cost <- t(sapply(scales, function(pf) colMeans(abs(L[grep(paste0("^", pf), rownames(L)), ]))))
  setNames(as.integer(solve_LSAP(cost, maximum = TRUE)), scales)
}

omega_fn <- function(lam, theta) sum(lam)^2 / (sum(lam)^2 + sum(theta))

# ML extraction via lavaan (unrotated), then oblique Procrustes toward known structure.
# sample.nobs for pseudo is item count (arbitrary — does not affect parameter estimates).
# Chi-square-based fit indices (CFI, TLI, RMSEA) are not interpretable for pseudo.
run_efa <- function(...) {
  fit   <- efa(..., nfactors = 6, rotation = "none")[["nf6"]]
  L     <- targetQ(lavInspect(fit, "est")$lambda, Target = target)$loadings
  theta <- diag(lavInspect(fit, "est")$theta)
  rownames(L) <- items; names(theta) <- items
  list(L = L, theta = theta, fit = fit)
}

pseudo <- run_efa(sample.cov = sim, sample.nobs = ncol(sim))
real   <- run_efa(data = resp)
pf_map <- daal(pseudo$L); rf_map <- daal(real$L)

con <- file("omega_pseudo_human.csv", open = "w")

writeLines("Model Fit (6-factor EFA; pseudo chi-sq indices not interpretable — arbitrary n.obs)", con)
write.csv(rbind(fit_row(pseudo$fit, "Pseudo"), fit_row(real$fit, "Real")), con, row.names = FALSE)

writeLines("\nScale Summary", con)
summary_df <- do.call(rbind, lapply(scales, function(pf) {
  ids <- grep(paste0("^", pf), items, value = TRUE)
  data.frame(Scale         = pf,
             N_Items       = length(ids),
             Pseudo_Factor = unname(pf_map[pf]),
             Pseudo_Omega  = omega_fn(pseudo$L[ids, pf_map[pf]], pseudo$theta[ids]),
             Real_Factor   = unname(rf_map[pf]),
             Real_Omega    = omega_fn(real$L[ids, rf_map[pf]], real$theta[ids]))
}))
write.csv(summary_df, con, row.names = FALSE)

writeLines("\nPearson and Spearman Correlations (Pseudo vs Human Omega)", con)
write.csv(data.frame(r        = cor(summary_df$Pseudo_Omega, summary_df$Real_Omega, method = "pearson"),
                     rho      = cor(summary_df$Pseudo_Omega, summary_df$Real_Omega, method = "spearman"),
                     N_scales = nrow(summary_df)), con, row.names = FALSE)

for (pf in scales) {
  ids <- grep(paste0("^", pf), items, value = TRUE)
  writeLines(paste0("\n", pf, " Item Statistics"), con)
  write.csv(data.frame(
    Item              = ids,
    Pseudo_Loading    = pseudo$L[ids, pf_map[pf]],
    Pseudo_Uniqueness = pseudo$theta[ids],
    Real_Loading      = real$L[ids, rf_map[pf]],
    Real_Uniqueness   = real$theta[ids]
  ), con, row.names = FALSE)
}

close(con)
two_panel_plot("omega_plots.png", summary_df$Pseudo_Omega, summary_df$Real_Omega, summary_df$Scale, "Omega", c(0.4, 1))
