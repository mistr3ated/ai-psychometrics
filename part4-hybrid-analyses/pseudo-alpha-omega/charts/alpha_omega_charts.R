# Pseudo vs human alpha and omega (book style). Data: scale summaries in ../original/*_pseudo_human.csv
args <- commandArgs(FALSE); fa <- args[grepl("^--file=", args)]
HERE <- if (length(fa)) dirname(normalizePath(sub("^--file=", "", fa[1]))) else getwd()
source(file.path(HERE, "..", "..", "..", "chart_theme.R"))
suppressPackageStartupMessages({ library(patchwork) })
ORIG <- file.path(HERE, "..")

read_summary <- function(f) {
  L <- readLines(file.path(ORIG, f))
  s <- which(L == "Scale Summary") + 1
  e <- s + 6
  read.csv(text = L[s:e])
}

two_panel <- function(df, pseudo_col, human_col, stat, lims, stem) {
  d <- data.frame(Scale = df$Scale, Pseudo = df[[pseudo_col]], Human = df[[human_col]])
  cols <- setNames(SERIES, d$Scale)
  a <- ggplot(d, aes(Pseudo, Human, colour = Scale)) +
    geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey70") +
    geom_point(size = 3.4) +
    ggrepel::geom_text_repel(aes(label = Scale), size = 3.2, colour = INK, family = BOOK_FONT,
                             point.padding = 0.4, box.padding = 0.35, seed = 1, min.segment.length = Inf) +
    scale_colour_manual(values = cols, guide = "none") +
    scale_x_continuous(limits = lims, labels = nz_lab(1)) + scale_y_continuous(limits = lims, labels = nz_lab(1)) +
    coord_equal() +
    labs(title = paste("Pseudo vs human", tolower(stat)), x = paste("Pseudo", tolower(stat)), y = paste("Human", tolower(stat))) +
    theme_book()
  d$y <- factor(d$Scale, levels = d$Scale)  # AN at the bottom, as on the live page
  b <- ggplot(d, aes(y = y, colour = Scale)) +
    geom_segment(aes(x = Pseudo, xend = Human, yend = y), linewidth = 1.1) +
    geom_point(aes(x = Pseudo, shape = "Pseudo"), size = 3.2, fill = "white", stroke = 1.3) +
    geom_point(aes(x = Human, shape = "Human"), size = 3.2) +
    scale_shape_manual(values = c(Pseudo = 21, Human = 16), breaks = c("Pseudo", "Human")) +
    scale_colour_manual(values = cols, guide = "none") +
    scale_x_continuous(limits = lims, labels = nz_lab(1)) +
    labs(title = paste("Pseudo vs human", tolower(stat), "by scale"), x = paste0(stat, " (pseudo, human)"), y = NULL) +
    theme_book() + theme(panel.grid.major.y = element_blank())
  save_book(a + b + plot_layout(widths = c(1, 1.1)), file.path(HERE, stem), width = 8, height = 4)
}

al <- read_summary("alpha_pseudo_human.csv"); om <- read_summary("omega_pseudo_human.csv")
print(al); print(om)
two_panel(al, "Pseudo_Alpha", "Real_Alpha", "Alpha", c(.6, 1), "alpha_plots")
two_panel(om, "Pseudo_Omega", "Real_Omega", "Omega", c(.4, 1), "omega_plots")
