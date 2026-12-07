
######## intercept comparisons

library(ggplot2)
library(dplyr)
df <- read.csv("comparing_intercepts.csv")
names(df)[1] <- "lhs"
df <- df[, c("lhs", "Empirical", "Semantic")]
df <- df[complete.cases(df) & df$lhs != "", ]
df$domain <- substr(df$lhs, 1, 2)
domain_labels <- c(
  AN   = "Antagonism",
  CO   = "Compulsivity",
  DE   = "Detachment",
  DI   = "Disinhibition",
  NE   = "Neg Affect",
  SC   = "Schizotypy"
)
df$domain_label <- domain_labels[df$domain]
stats <- df %>%
  group_by(domain_label) %>%
  summarise(
    r = cor.test(Semantic, Empirical, method = "pearson")$estimate,
    x_mid = mean(range(Semantic))
  ) %>%
  mutate(label = paste0("r = ", sub("^0\\.", ".", sub("^-0\\.", "-.", sprintf("%.2f", r)))))
df <- left_join(df, stats, by = "domain_label")
fmt_no_leading_zero <- function(x) sprintf("%+.2f", x) |> gsub("^\\+0\\.", ".", x = _) |> gsub("^-0\\.", "-.", x = _)
ggplot(df, aes(x = Semantic, y = Empirical)) +
  geom_point(size = 4, color = "blue") +
  geom_smooth(method = "lm", se = TRUE, color = "red") +
  geom_text(data = stats, aes(label = label, x = x_mid),
            y = Inf, hjust = 0.5, vjust = 1.5, size = 4.5) +
  facet_wrap(~ domain_label, scales = "free", ncol = 2) +
  scale_x_continuous(labels = fmt_no_leading_zero) +
  labs(
    x = "Pseudo-Intercept",
    y = "Empirical Intercept"
  ) +
  theme_minimal(base_size = 18) +
  theme(axis.text.x = element_text(size = 9))
ggsave("intercept_correlations_panel.png", width = 7, height = 10, dpi = 300)

#################

library(ggplot2)
library(dplyr)
library(tidyr)

df <- read.csv("compare_loadings.csv", check.names = FALSE)
names(df)[1] <- "item"

df_long <- df %>%
  pivot_longer(
    cols = -item,
    names_to = c("factor", "source"),
    names_pattern = "^(.*)-(E|S)$",
    values_to = "loading"
  ) %>%
  mutate(
    source = recode(source, E = "Empirical", S = "Semantic")
  ) %>%
  pivot_wider(
    names_from = source,
    values_from = loading
  )

domain_labels <- c(
  NE = "Neg Affect",
  DE = "Detachment",
  SC = "Schizotypy",
  DI = "Disinhibition",
  CO = "Compulsivity",
  AN = "Antagonism"
)

df_long <- df_long %>%
  mutate(
    factor_label = factor(
      domain_labels[factor],
      levels = domain_labels
    ),
    item_domain = substr(item, 1, 2),
    on_target = item_domain == factor
  )

fmt_no_leading_zero <- function(x) {
  s <- sprintf("%+.2f", x)
  s <- gsub("^\\+0\\.", ".", s)
  s <- gsub("^-0\\.", "-.", s)
  s
}

stats <- df_long %>%
  group_by(factor_label) %>%
  summarise(
    r = cor(Semantic, Empirical, use = "complete.obs"),
    x_mid = mean(range(Semantic, na.rm = TRUE)),
    .groups = "drop"
  ) %>%
  mutate(
    label = paste0(
      "r = ",
      sub("^0\\.", ".", sub("^-0\\.", "-.", sprintf("%.2f", r)))
    )
  )

p <- ggplot(df_long, aes(x = Semantic, y = Empirical)) +
  
  geom_point(aes(color = on_target), size = 4) +
  
  scale_color_manual(
    values = c(`TRUE` = "green3", `FALSE` = "blue"),
    labels = c(`TRUE` = "On target", `FALSE` = "Off target"),
    name = NULL
  ) +
  
  geom_smooth(method = "lm", se = TRUE, color = "red") +
  
  geom_text(
    data = stats,
    aes(x = x_mid, y = Inf, label = label),
    inherit.aes = FALSE,
    hjust = 0.5,
    vjust = 1.5,
    size = 4.5
  ) +
  
  facet_wrap(~ factor_label, scales = "free", ncol = 2) +
  
  scale_x_continuous(labels = fmt_no_leading_zero) +
  scale_y_continuous(labels = fmt_no_leading_zero) +
  
  labs(
    x = "Pseudo-Loading",
    y = "Empirical Loading"
  ) +
  
  theme_minimal(base_size = 18) +
  
  theme(
    axis.text.x = element_text(size = 9),
    legend.position = "bottom"
  )

p

ggsave(
  "loadings_correlations_panel.png",
  p,
  width = 7,
  height = 10,
  dpi = 300
)