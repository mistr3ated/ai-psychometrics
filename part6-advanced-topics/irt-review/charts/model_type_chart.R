# IRT model types across reviewed papers (book style). Data: ../original/custom_standard.csv
args <- commandArgs(FALSE); fa <- args[grepl("^--file=", args)]
HERE <- if (length(fa)) dirname(normalizePath(sub("^--file=", "", fa[1]))) else getwd()
source(file.path(HERE, "..", "..", "..", "chart_theme.R"))
suppressPackageStartupMessages({ library(dplyr); library(readr) })

df <- read_csv(file.path(HERE, "..", "original", "custom_standard.csv"), show_col_types = FALSE)
model_cols <- names(df)[8:ncol(df)]
raw_values <- unlist(df[, model_cols], use.names = FALSE)
raw_values <- raw_values[!is.na(raw_values) & nchar(trimws(raw_values)) > 0]
standardize <- function(x) {
  x <- trimws(x)
  case_when(
    tolower(x) %in% c("1pl/rasch", "rasch/1pl", "1pl", "rasch") ~ "1PL/Rasch",
    tolower(x) %in% c("2pl", "2-pl") ~ "2PL", tolower(x) %in% c("3pl", "3-pl") ~ "3PL",
    tolower(x) %in% c("4pl", "4-pl") ~ "4PL", tolower(x) == "mirt" ~ "MIRT", tolower(x) == "cdm" ~ "CDM",
    tolower(x) == "custom" ~ "Custom", tolower(x) == "gpcm" ~ "GPCM",
    tolower(x) %in% c("unspecified", "unclear") ~ "Unspecified/\nunclear", TRUE ~ x)
}
counts <- as.data.frame(table(standardize(raw_values)), stringsAsFactors = FALSE)
names(counts) <- c("model", "count")
counts <- counts %>% arrange(desc(count))
print(counts)
counts$model <- factor(counts$model, levels = counts$model)

p <- ggplot(counts, aes(model, count)) +
  geom_col(fill = CORAL[["strong"]], width = 0.65) +
  geom_text(aes(label = count), vjust = -0.5, size = 3.6, fontface = "bold", colour = INK, family = BOOK_FONT) +
  scale_y_continuous(expand = expansion(mult = c(0, 0.12))) +
  labs(title = "How is IRT used in modern AI research?",
       subtitle = "Model frequency across 58 papers at 9 CS venues (2018–2026)",
       x = "Model type", y = "Number of papers") +
  theme_book() + theme(panel.grid.major.x = element_blank())
save_book(p, file.path(HERE, "model_type_barplot"), width = 7, height = 4.2)
