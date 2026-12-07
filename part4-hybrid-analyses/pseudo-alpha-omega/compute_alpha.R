source("utils.R")

pseudo_alpha <- function(R) { k <- nrow(R); (k/(k-1)) * (1 - k/sum(R)) }
real_alpha   <- function(X) {
  k <- ncol(X)
  (k/(k-1)) * (1 - sum(apply(X, 2, var, na.rm=TRUE)) / var(rowSums(X, na.rm=TRUE), na.rm=TRUE))
}

con <- file("alpha_pseudo_human.csv", open = "w")

writeLines("Scale Summary", con)
summary_df <- do.call(rbind, lapply(scales, function(pf) {
  ids <- grep(paste0("^", pf), colnames(resp), value = TRUE)
  data.frame(Scale        = pf,
             N_Items      = length(ids),
             Pseudo_Alpha = pseudo_alpha(sim[ids, ids]),
             Real_Alpha   = real_alpha(resp[, ids]))
}))
write.csv(summary_df, con, row.names = FALSE)

writeLines("\nPearson and Spearman Correlations (Pseudo vs Human Alpha)", con)
write.csv(data.frame(r        = cor(summary_df$Pseudo_Alpha, summary_df$Real_Alpha, method = "pearson"),
                     rho      = cor(summary_df$Pseudo_Alpha, summary_df$Real_Alpha, method = "spearman"),
                     N_scales = nrow(summary_df)), con, row.names = FALSE)

for (pf in scales) {
  ids <- grep(paste0("^", pf), colnames(resp), value = TRUE)
  R   <- sim[ids, ids]; X <- resp[, ids]
  writeLines(paste0("\n", pf, " Item Statistics"), con)
  write.csv(data.frame(
    Item                    = ids,
    Pseudo_Alpha_if_Deleted = sapply(ids, function(i) pseudo_alpha(R[setdiff(ids,i), setdiff(ids,i)])),
    Real_Alpha_if_Deleted   = sapply(ids, function(i) real_alpha(X[, setdiff(ids,i)])),
    Item_Total_r            = sapply(ids, function(i) cor(X[,i], rowSums(X[,setdiff(ids,i)], na.rm=TRUE), use="pairwise.complete.obs")),
    Mean_Cosine_Sim         = sapply(ids, function(i) mean(R[i, setdiff(ids,i)]))
  ), con, row.names = FALSE)
}

close(con)
two_panel_plot("alpha_plots.png", summary_df$Pseudo_Alpha, summary_df$Real_Alpha, summary_df$Scale, "Alpha", c(0.6, 1))
