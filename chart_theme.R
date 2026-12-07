# Shared look for the book's data charts (ggplot2). Same palette and type as chart_style.py.
# source() this file, add theme_book() to a plot, and save with save_book().
suppressPackageStartupMessages(library(ggplot2))

CORAL  <- c(strong = "#F4A3A0", fill = "#FDE8E6", accent = "#DE5A52")
PEACH  <- c(strong = "#F8C18C", fill = "#FEF0E1", accent = "#E58A35")
YELLOW <- c(strong = "#F7DE7E", fill = "#FEF8DD", accent = "#C9A21C")
INK  <- "#222222"
GREY <- "#6B6B6B"
GRID <- "#E6E6E6"
SERIES <- c(CORAL[["accent"]], PEACH[["accent"]], YELLOW[["accent"]], "#7A9CC6", "#8DBF8B", "#B58DB6")
SEQ <- c("#FFFFFF", CORAL[["fill"]], CORAL[["strong"]], CORAL[["accent"]])
BOOK_FONT <- "Helvetica Neue"

# Numbers with no leading zero: .81, -.07
nz <- function(x, digits = 2) {
  s <- formatC(x, format = "f", digits = digits)
  s <- sub("^0\\.", ".", s)
  sub("^-0\\.", "-.", s)
}
nz_lab <- function(digits = 2) function(x) nz(x, digits)

theme_book <- function(base = 11) {
  theme_minimal(base_size = base, base_family = BOOK_FONT) %+replace%
    theme(
      plot.title = element_text(face = "bold", size = base + 2, hjust = 0, colour = INK, margin = margin(b = 4)),
      plot.subtitle = element_text(size = base - 1, hjust = 0, colour = GREY, margin = margin(b = 10)),
      plot.title.position = "plot",
      axis.title = element_text(colour = INK, size = base),
      axis.text = element_text(colour = GREY, size = base - 1),
      axis.line.x = element_line(colour = "#BBBBBB", linewidth = 0.4),
      panel.grid.major = element_line(colour = GRID, linewidth = 0.4),
      panel.grid.minor = element_blank(),
      strip.text = element_text(face = "bold", colour = INK, size = base, hjust = 0, margin = margin(b = 4, t = 4)),
      legend.position = "bottom",
      legend.title = element_blank(),
      legend.text = element_text(colour = INK, size = base - 1),
      plot.background = element_rect(fill = "white", colour = NA),
      panel.background = element_rect(fill = "white", colour = NA),
      plot.margin = margin(12, 14, 10, 10)
    )
}

# Writes <stem>.png (200 dpi). Width 7 in = the 700 px column at 2x.
# (No SVG from R: svglite isn't installed and the Cairo svg device fails on this font.)
save_book <- function(p, stem, width = 7, height = 4.2) {
  ggsave(paste0(stem, ".png"), p, width = width, height = height, dpi = 200, bg = "white", device = ragg_or_png())
}
ragg_or_png <- function() if (requireNamespace("ragg", quietly = TRUE)) ragg::agg_png else "png"
