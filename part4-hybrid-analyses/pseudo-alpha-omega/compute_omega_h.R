source("utils.R")
library(lavaan); library(GPArotation)

omega_h_fn <- function(L, g_idx, theta)
  sum(L[, g_idx])^2 / (sum(L[, g_idx])^2 + sum(L[, -g_idx]^2) + sum(theta))

# ML extraction via lavaan (7 factors, unrotated) then bifactorT rotation.
# sample.nobs for pseudo is item count (arbitrary — does not affect parameter estimates).
# Chi-square-based fit indices (CFI, TLI, RMSEA) are not interpretable for pseudo.
run_bifactor <- function(...) {
  fit   <- efa(..., nfactors = 7, rotation = "none")[["nf7"]]
  L     <- bifactorT(lavInspect(fit, "est")$lambda)$loadings
  theta <- diag(lavInspect(fit, "est")$theta)
  rownames(L) <- items
  list(L = L, theta = theta, g_idx = which.max(colMeans(abs(L))), fit = fit)
}

pseudo <- run_bifactor(sample.cov = sim, sample.nobs = ncol(sim))
real   <- run_bifactor(data = resp)

con <- file("omega_h_pseudo_human.csv", open = "w")

writeLines("Model Fit (7-factor bifactor EFA; pseudo chi-sq indices not interpretable — arbitrary n.obs)", con)
write.csv(rbind(fit_row(pseudo$fit, "Pseudo"), fit_row(real$fit, "Real")), con, row.names = FALSE)

writeLines("\nOmega Hierarchical", con)
write.csv(data.frame(
  Pseudo_Omega_h = omega_h_fn(pseudo$L, pseudo$g_idx, pseudo$theta),
  Real_Omega_h   = omega_h_fn(real$L,   real$g_idx,   real$theta)
), con, row.names = FALSE)

close(con)
