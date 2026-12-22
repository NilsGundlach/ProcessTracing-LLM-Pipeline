# ==============================================================================
# r_analysis/run_analysis.R
# Generischer CLI-Einstiegspunkt für jedes beliebige Projekt der Pipeline.
# Aufruf:
#   Rscript r_analysis/run_analysis.R <config.json> <verified.json> [out_dir] [alpha] [mc_draws]
# ==============================================================================

args_cli <- commandArgs(trailingOnly = TRUE)
if (length(args_cli) < 2) {
  stop("Aufruf: Rscript r_analysis/run_analysis.R <config.json> <verified.json> [out_dir] [alpha] [mc_draws]", call. = FALSE)
}

cfg_path <- args_cli[1]
ev_path  <- args_cli[2]
out_dir  <- if (length(args_cli) >= 3) args_cli[3] else file.path(dirname(ev_path), "r_output")
alpha    <- if (length(args_cli) >= 4) as.numeric(args_cli[4]) else 0.7
n_draws  <- if (length(args_cli) >= 5) as.integer(args_cli[5]) else 10000L

cmd_args <- commandArgs(trailingOnly = FALSE)
farg <- grep("^--file=", cmd_args, value = TRUE)
r_dir <- if (length(farg) > 0) dirname(normalizePath(sub("^--file=", "", farg[1]), winslash = "/")) else getwd()
source(file.path(r_dir, "bayes_3h.R"), encoding = "UTF-8")

dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
cfg <- load_pipeline_config(cfg_path)
evs <- load_evidences(ev_path)

post <- compute_posteriors(cfg, evs, alpha = alpha)
rob  <- compute_robustness_matrix(cfg, evs, alpha = alpha)
dirs <- compute_directional_summary(cfg, evs)
mc   <- compute_mc_bayes(cfg, evs, n_draws = n_draws, kappa = 20, seed = 42L)
loso <- compute_loso(cfg, evs, alpha = alpha)

res <- list(
  parameters = list(config = cfg_path, input = ev_path, alpha = alpha, mc_draws = n_draws),
  posteriors = lapply(post, function(x) list(probs = as.list(x$probs), study_count = x$study_count)),
  directional = dirs,
  mc_summary = lapply(mc, function(x) if (is.null(x)) NULL else list(study_count = x$study_count, summary = x$summary))
)
jsonlite::write_json(res, file.path(out_dir, "r_analysis_results.json"), auto_unbox = TRUE, pretty = TRUE, digits = 12)
if (nrow(loso) > 0) {
  utils::write.csv(loso, file.path(out_dir, "r_loso.csv"), row.names = FALSE)
}
cat("Fertig! Ergebnisse in:", out_dir, "\n")
