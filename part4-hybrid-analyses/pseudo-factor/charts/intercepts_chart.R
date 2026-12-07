# Empirical vs pseudo-intercepts by domain (book style). Data: ../original/comparing_intercepts.csv
args <- commandArgs(FALSE); fa <- args[grepl("^--file=", args)]
HERE <- if (length(fa)) dirname(normalizePath(sub("^--file=", "", fa[1]))) else getwd()
source(file.path(HERE, "..", "..", "..", "chart_theme.R"))
suppressPackageStartupMessages(library(dplyr))

df <- read.csv(file.path(HERE, "..", "original", "comparing_intercepts.csv"))
names(df)[1] <- "lhs"
df <- df[, c("lhs", "Empirical", "Semantic")]
df <- df[complete.cases(df) & df$lhs != "", ]
df$domain <- substr(df$lhs, 1, 2)
domain_labels <- c(AN = "Antagonism", CO = "Compulsivity", DE = "Detachment",
                   DI = "Disinhibition", NE = "Neg Affect", SC = "Schizotypy")
df$domain_label <- domain_labels[df$domain]
stats <- df %>% group_by(domain_label) %>%
  summarise(r = cor.test(Semantic, Empirical, method = "pearson")$estimate) %>%
  mutate(label = paste0("r = ", nz(r, 2)))
print(stats)
fmt <- function(x) { s <- sprintf("%+.2f", x); s <- gsub("^\\+0\\.", ".", s); gsub("^-0\\.", "-.", s) }

p <- ggplot(df, aes(Semantic, Empirical)) +
  geom_smooth(method = "lm", se = TRUE, colour = INK, fill = GRID, linewidth = 0.7, formula = y ~ x) +
  geom_point(size = 2.4, colour = CORAL[["accent"]], alpha = 0.9) +
  geom_text(data = stats, aes(label = label), x = -Inf, y = Inf, hjust = -0.15, vjust = 1.6,
            size = 3.4, colour = INK, family = BOOK_FONT, fontface = "bold") +
  facet_wrap(~domain_label, scales = "free", ncol = 2) +
  scale_x_continuous(labels = nz_lab(2)) + scale_y_continuous(labels = nz_lab(2)) +
  labs(x = "Pseudo-intercept", y = "Empirical intercept") +
  theme_book()
save_book(p, file.path(HERE, "intercepts"), width = 7, height = 8.5)
