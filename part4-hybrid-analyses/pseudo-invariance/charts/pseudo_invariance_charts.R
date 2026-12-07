suppressPackageStartupMessages(library(lavaan))

# This mirrors fit.R's workaround for environments where lavaan caches
# an invalid default when parallel::detectCores() returns NA.
invisible(lavOptions())
lavaan_cache <- get("lavaan_cache_env", asNamespace("lavaan"))
lavaan_defaults <- get("opt.default", lavaan_cache)
lavaan_checks <- get("opt.check", lavaan_cache)
lavaan_defaults$ncpus <- 1L
lavaan_checks$ncpus$nm$bounds <- c(1, 1)
assign("opt.default", lavaan_defaults, lavaan_cache)
assign("opt.check", lavaan_checks, lavaan_cache)

args <- commandArgs(FALSE)
file_arg <- args[grepl("^--file=", args)]
HERE <- if (length(file_arg) > 0) dirname(normalizePath(sub("^--file=", "", file_arg[1]))) else getwd()
DIR <- file.path(HERE, "..")
source(file.path(HERE, "..", "..", "..", "chart_theme.R"))

PLOT_DIR <- HERE

IDS <- c("SCUP104","SCCD71","SCUB69","SCEC34","SCDS108","SCUP32","SCEC106","SCDS72")

load_cosim <- function(tag) {
  m <- as.matrix(read.csv(file.path(DIR, paste0("cosim_", tag, ".csv")), row.names=1))
  colnames(m) <- rownames(m) <- IDS
  m
}

pmeans <- read.csv(file.path(DIR, "pmeans.csv"))
translations <- read.csv(file.path(DIR, "item_translations.csv"), stringsAsFactors=FALSE)

build_data <- function(en_mat, es_mat, en_pm, es_pm) {
  list(en=list(cov=en_mat, mean=en_pm, nobs=length(IDS)),
       es=list(cov=es_mat, mean=es_pm, nobs=length(IDS)))
}

model <- paste("F =~", paste(IDS, collapse=" + "), "\nF ~ c(0,NA)*1\nF ~~ c(1,NA)*F")

fit_free <- function(en_mat, es_mat, es_pm) {
  fit_mg(en_mat, es_mat, es_pm, character(0))
}

fit_mg <- function(en_mat, es_mat, es_pm, equal) {
  data <- build_data(en_mat, es_mat, pmeans$en, es_pm)
  sem(model, sample.cov=lapply(data, `[[`, "cov"),
      sample.mean=lapply(data, `[[`, "mean"),
      sample.nobs=lapply(data, `[[`, "nobs"),
      group.equal=equal,
      std.lv=FALSE, meanstructure=TRUE, estimator="ML", ncpus=1)
}

params_for_group <- function(fit, group_id) {
  pe <- parameterEstimates(fit)
  loadings <- pe[pe$op == "=~" & pe$lhs == "F" & pe$group == group_id, c("rhs", "est")]
  intercepts <- pe[pe$op == "~1" & pe$lhs %in% IDS & pe$group == group_id, c("lhs", "est")]
  names(loadings) <- c("item", "loading")
  names(intercepts) <- c("item", "intercept")
  merge(loadings, intercepts, by="item", all=TRUE)
}


LANG_COL <- c(English = "#7A9CC6", Spanish = CORAL[["accent"]])

item_label <- function(item, spanish_col, width) {
  row <- translations[translations$item_id == item, ]
  paste0(item, "\n",
         paste(strwrap(paste("EN:", row$english), width), collapse = "\n"), "\n",
         paste(strwrap(paste("ES:", row[[spanish_col]]), width), collapse = "\n"))
}

plot_lines <- function(params, items, title, subtitle, path, layout = NULL, ylim = NULL,
                       spanish_col = "spanish_faithful", change_note = NULL) {
  theta <- seq(-2, 2, length.out = 101)
  en <- params_for_group(params, 1); es <- params_for_group(params, 2)
  en$language <- "English"; es$language <- "Spanish"
  both <- rbind(en, es)
  both <- both[both$item %in% items, ]
  wide <- !is.null(layout)
  lines <- do.call(rbind, lapply(seq_len(nrow(both)), function(i)
    data.frame(item = both$item[i], language = both$language[i], theta = theta,
               y = both$intercept[i] + both$loading[i] * theta)))
  labs_map <- setNames(sapply(items, item_label, spanish_col = spanish_col, width = if (wide) 52 else 90), items)
  lines$panel <- factor(labs_map[lines$item], levels = labs_map[items])
  p <- ggplot(lines, aes(theta, y, colour = language)) +
    geom_vline(xintercept = 0, colour = GRID, linetype = "dotted") +
    geom_line(linewidth = 1) +
    scale_colour_manual(values = LANG_COL) +
    labs(title = title, subtitle = subtitle, x = expression(theta), y = "Expected pseudo-response",
         caption = if (!is.null(change_note)) paste(strwrap(change_note, 105), collapse = "\n") else NULL) +
    theme_book() +
    theme(plot.caption = element_text(hjust = 0, colour = GREY, size = 9, margin = margin(t = 10)),
          strip.text = element_text(face = "plain", size = if (wide) 7.5 else 9, hjust = 0, colour = INK, lineheight = 1.1))
  if (!is.null(ylim)) p <- p + coord_cartesian(ylim = ylim)
  if (wide) {
    p <- p + facet_wrap(~panel, ncol = layout[2], scales = "fixed")
    save_book(p, path, width = 7, height = 9)
  } else {
    p <- p + facet_wrap(~panel)
    save_book(p, path, width = 7, height = 5)
  }
}

en <- load_cosim("en")
es <- load_cosim("es")
es_an <- load_cosim("es_an")
es_dial <- load_cosim("es_dial")

fit_correct <- fit_free(en, es, pmeans$es)
fit_loading <- fit_free(en, es_an, pmeans$es_an)
fit_intercept_metric <- fit_mg(en, es_dial, pmeans$es_dial, "loadings")

plot_lines(
  fit_correct,
  IDS,
  "Expected pseudo-response by item: faithful English and Spanish versions",
  "Lines are model-implied intercept + loading x theta from the freely estimated two-group CFA.",
  file.path(PLOT_DIR, "expected_response_all_items_correct"),
  layout=c(4, 2)
)

plot_lines(
  fit_loading,
  "SCUP32",
  "Metric/loading violation: SCUP32",
  "The Spanish item is a different construct; the non-parallel slope is the visual signal.",
  file.path(PLOT_DIR, "metric_violation_scup32"),
  spanish_col="spanish_loading_condition",
  change_note=paste(
    "Change made: replaced the faithful Spanish translation",
    "\"Tener experiencias extrañas.\" with the Spanish translation of",
    "\"See how far I can push people.\" Why: this deliberately changes the",
    "construct-to-item relation, so it should appear as a metric/loading problem."
  )
)

plot_lines(
  fit_intercept_metric,
  "SCEC34",
  "Scalar/intercept violation: SCEC34",
  "Using the metric-constrained model, equal slopes make the item-location shift visible as parallel lines.",
  file.path(PLOT_DIR, "scalar_violation_scec34"),
  spanish_col="spanish_intercept_condition",
  change_note=paste(
    "Change made: replaced the faithful Spanish translation",
    "\"Parece excéntrico a otras personas.\" with",
    "\"Parece original para otras personas.\" Why: this keeps the item broadly",
    "on the same construct but dials back intensity/location, so it should",
    "appear as a scalar/intercept problem."
  )
)

