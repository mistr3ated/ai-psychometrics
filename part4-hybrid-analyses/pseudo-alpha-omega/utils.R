sim     <- as.matrix(read.csv("similarity_matrix.csv", row.names = 1))
resp    <- read.csv("responses.csv", row.names = 1)
scales  <- c("AN", "CO", "DE", "DI", "NE", "SC")
items   <- colnames(resp)
colours <- c("#E41A1C","#377EB8","#4DAF4A","#984EA3","#FF7F00","#A65628")

fit_row <- function(fit, source) {
  fm <- fitMeasures(fit, c("chisq","df","pvalue","cfi","tli","rmsea","srmr"))
  data.frame(Source = source, as.list(fm))
}

two_panel_plot <- function(file, pseudo, human, labels, stat, lims) {
  png(file, width = 1400, height = 650)
  par(mfrow = c(1, 2), mar = c(6, 6, 5, 3))
  plot(pseudo, human,
       xlab = paste("Pseudo", stat), ylab = paste("Human", stat),
       main = paste("Pseudo vs Human", stat),
       pch = 19, cex = 3, col = colours, xlim = lims, ylim = lims,
       cex.main = 1.8, cex.lab = 1.5, cex.axis = 1.3)
  abline(0, 1, lty = 2, col = "grey60")
  text(pseudo, human, labels = labels, pos = 3, cex = 1.3)
  y <- seq_along(labels)
  plot(NULL, xlim = lims, ylim = c(0.5, length(labels) + 0.5),
       xlab = paste0(stat, " (Pseudo, Human)"), ylab = "", yaxt = "n",
       main = paste("Pseudo vs Human", stat, "by Scale"),
       cex.main = 1.8, cex.lab = 1.5, cex.axis = 1.3)
  axis(2, at = y, labels = labels, las = 1, cex.axis = 1.4)
  segments(pseudo, y, human, y, col = colours, lwd = 3)
  points(pseudo, y, pch =  1, cex = 3, col = colours, lwd = 3)
  points(human,  y, pch = 19, cex = 3, col = colours)
  legend("bottomright", legend = c("Pseudo", "Human"), pch = c(1, 19),
         col = "grey40", pt.cex = 2.5, pt.lwd = 3, bty = "n", cex = 1.4)
  dev.off()
}
