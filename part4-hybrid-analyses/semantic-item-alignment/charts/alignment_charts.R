# Semantic item alignment charts (book style). Data: ../original/plots.csv
args <- commandArgs(FALSE); fa <- args[grepl("^--file=", args)]
HERE <- if (length(fa)) dirname(normalizePath(sub("^--file=", "", fa[1]))) else getwd()
source(file.path(HERE, "..", "..", "..", "chart_theme.R"))
suppressPackageStartupMessages({ library(dplyr); library(tidyr); library(readr) })

F <- c("Care/Harm", "Fairness/Cheating", "Loyalty/Betrayal", "Authority/Subversion", "Sanctity/Degradation", "Liberty/Oppression")
df <- read_csv(file.path(HERE, "..", "original", "plots.csv"), show_col_types = FALSE)
df_long <- df %>% pivot_longer(cols = all_of(F), names_to = "Dimension", values_to = "Score") %>%
  mutate(Dimension = factor(Dimension, levels = F), Foundation = factor(Foundation, levels = F))

# 1. Density of scores by item foundation (same layout as moral_foundation_density_plot2.png)
p1 <- ggplot(df_long, aes(Score, fill = Dimension)) +
  geom_density(alpha = 0.55, colour = NA) +
  facet_wrap(~Foundation, ncol = 3, scales = "free_x") +
  scale_x_continuous(limits = c(-.1, .8), expand = expansion(mult = c(0, 0)), labels = nz_lab(1)) +
  scale_fill_manual(values = setNames(SERIES, F)) +
  labs(title = "Density of moral foundation scores by item foundation", x = "Score", y = "Density") +
  theme_book() + guides(fill = guide_legend(nrow = 2)) +
  theme(panel.spacing = unit(1, "lines"))
save_book(p1, file.path(HERE, "moral_foundation_density"), width = 7, height = 5.2)

# 2. Correlation between the foundation an item was written for and its score on each foundation
cors <- expand.grid(Belongs = F, Score = F, stringsAsFactors = FALSE)
cors$r <- mapply(function(b, s) cor(as.numeric(df$Foundation == b), df[[s]]), cors$Belongs, cors$Score)
print(xtabs(round(r, 2) ~ Belongs + Score, cors))
cors$Belongs <- factor(cors$Belongs, levels = rev(F)); cors$Score <- factor(cors$Score, levels = F)
p2 <- ggplot(cors, aes(Score, Belongs, fill = r)) +
  geom_tile(colour = "white", linewidth = 1) +
  geom_text(aes(label = nz(r, 2)), family = BOOK_FONT, size = 3.6, colour = INK,
            fontface = ifelse(as.character(cors$Belongs) == as.character(cors$Score), "bold", "plain")) +
  scale_fill_gradient2(low = "#7A9CC6", mid = "white", high = CORAL[["accent"]], midpoint = 0,
                       limits = c(-1, 1), labels = nz_lab(1), name = "r") +
  scale_x_discrete(position = "top", labels = function(x) sub("/", "/\n", x)) +
  labs(x = "Score on", y = "Item belongs to") +
  theme_book() +
  theme(panel.grid = element_blank(), axis.line.x = element_blank(), legend.position = "right",
        legend.title = element_text(colour = INK, size = 10), axis.text.x = element_text(colour = INK, lineheight = 0.9, size = 8.5),
        axis.text.y = element_text(colour = INK))
save_book(p2, file.path(HERE, "moral_foundation_correlation_heatmap"), width = 7, height = 5)
