library(ggplot2)
library(dplyr)
library(readr)

# Read CSV
df <- read_csv("custom_standard.csv")

# Extract model type columns (everything after the 'IRT used?' column)
model_cols <- names(df)[8:ncol(df)]

# Gather all model type values into a single vector
raw_values <- unlist(df[, model_cols], use.names = FALSE)
raw_values <- raw_values[!is.na(raw_values) & nchar(trimws(raw_values)) > 0]

# Standardize labels
standardize <- function(x) {
  x <- trimws(x)
  case_when(
    tolower(x) %in% c("1pl/rasch", "rasch/1pl", "1pl", "rasch") ~ "1PL/Rasch",
    tolower(x) %in% c("2pl", "2-pl")                             ~ "2PL",
    tolower(x) %in% c("3pl", "3-pl")                             ~ "3PL",
    tolower(x) %in% c("4pl", "4-pl")                             ~ "4PL",
    tolower(x) == "mirt"                                          ~ "MIRT",
    tolower(x) == "cdm"                                           ~ "CDM",
    tolower(x) == "custom"                                        ~ "Custom",
    tolower(x) == "gpcm"                                          ~ "GPCM",
    tolower(x) %in% c("unspecified", "unclear")                   ~ "Unspecified/\nUnclear",
    TRUE                                                          ~ x
  )
}

standardized <- standardize(raw_values)

# Count frequencies
counts <- as.data.frame(table(standardized), stringsAsFactors = FALSE)
names(counts) <- c("model", "count")

# Order by descending frequency
counts <- counts %>% arrange(desc(count))
counts$model <- factor(counts$model, levels = counts$model)

# Plot
p <- ggplot(counts, aes(x = model, y = count)) +
  geom_col(fill = "#FF69B4", width = 0.7) +
  geom_text(aes(label = count), vjust = -0.4, size = 4, fontface = "bold") +
  scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
  labs(
    title    = "How Is IRT Used in Modern AI Research?",
    subtitle = "Model frequency across 58 papers at 9 CS venues (2018–2026)",
    x        = "Model Type",
    y        = "Number of Papers"
  ) +
  theme_minimal(base_size = 13) +
  theme(
    plot.title       = element_text(face = "bold", hjust = 0.5, margin = margin(b = 4)),
    plot.subtitle    = element_text(hjust = 0.5, color = "grey40", margin = margin(b = 12)),
    axis.title.x     = element_text(margin = margin(t = 8)),
    axis.title.y     = element_text(margin = margin(r = 8)),
    panel.grid.major.x = element_blank(),
    panel.grid.minor   = element_blank()
  )

ggsave("model_type_barplot.png", plot = p, width = 8, height = 5.5, dpi = 300)
message("Saved: model_type_barplot.png")
