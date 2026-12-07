# Cosine similarity matrix at each perturbation step (book style). Data: ../original/*.csv
args <- commandArgs(FALSE); fa <- args[grepl("^--file=", args)]
HERE <- if (length(fa)) dirname(normalizePath(sub("^--file=", "", fa[1]))) else getwd()
source(file.path(HERE, "..", "..", "..", "chart_theme.R"))
suppressPackageStartupMessages(library(reshape2))
ORIG <- file.path(HERE, "..")

symm <- function(m) { m[upper.tri(m)] <- t(m)[upper.tri(m)]; rownames(m) <- colnames(m); m }
var_order <- c("EX1","EX2","EX3","EX4","EX5","EX6R","EX7R","EX8R","EX9R","EX10R",
               "AG11","AG12","AG13","AG14","AG15","AG16","AG17R","AG18R","AG19R","AG20R",
               "CO21","CO22","CO23","CO24","CO25","CO26","CO27R","CO28R","CO29R","CO30R",
               "EM31","EM32","EM33R","EM34R","EM35R","EM36R","EM37R","EM38R","EM39R","EM40R",
               "IN41","IN42","IN43","IN44","IN45","IN46","IN47","IN48R","IN49R","IN50R")
step_labels <- c('Baseline', '+Noise EX', '+Noise EX+AG', '+Noise EX+AG+CO', '+Noise EX+AG+CO+EM', '+Noise All')
nfiles <- c('sim_matrix.csv', 'noisy_ex.csv', 'noisy_ex_ag.csv', 'noisy_ex_ag_co.csv', 'noisy_ex_ag_co_em.csv', 'noisy_ex_ag_co_em_in.csv')

sim_df <- do.call(rbind, mapply(function(f, lbl) {
  m <- symm(as.matrix(read.csv(file.path(ORIG, f), row.names = 1))[var_order, var_order])
  df <- melt(m, varnames = c('item1', 'item2'), value.name = 'similarity')
  df$item1 <- factor(df$item1, levels = rev(var_order)); df$item2 <- factor(df$item2, levels = var_order)
  df$step <- lbl; df
}, nfiles, step_labels, SIMPLIFY = FALSE))
sim_df$step <- factor(sim_df$step, levels = step_labels)
dividers <- c(10.5, 20.5, 30.5, 40.5)

p <- ggplot(sim_df, aes(item2, item1, fill = similarity)) +
  geom_tile() +
  facet_wrap(~step, nrow = 2) +
  # Scale as on the live page (white at 0, up to 1), not the .15-.35 squish in the repo script
  scale_fill_gradient2(low = "#7A9CC6", mid = "white", high = CORAL[["accent"]], midpoint = 0,
                       limits = c(-0.1, 1), oob = scales::squish, name = "Cosine\nsimilarity",
                       breaks = c(0, .25, .5, .75, 1), labels = nz_lab(2)) +
  geom_hline(yintercept = dividers, colour = "grey55", linewidth = 0.25) +
  geom_vline(xintercept = dividers, colour = "grey55", linewidth = 0.25) +
  coord_equal() +
  labs(x = NULL, y = NULL, title = "Cosine similarity matrix at each perturbation step",
       subtitle = "Items ordered EX → AG → CO → EM → IN; block structure visible at baseline") +
  theme_book() +
  theme(axis.text = element_blank(), axis.line.x = element_blank(), panel.grid = element_blank(),
        legend.position = "right", legend.title = element_text(size = 9, colour = INK),
        panel.spacing = unit(0.5, "lines"))
save_book(p, file.path(HERE, "simmatrix"), width = 7, height = 5.6)
