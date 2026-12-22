# ==============================================================================
# r_analysis/run_sahel_v3_compare.R
# Läuft die themenunabhängige R-Analyse-Engine (bayes_3h.R) über ALLE 3 vollen
# sahel_v3-Korpi (319 Dokumente, 2.419 vorläufig regelbereinigte Belege),
# prüft numerische Parität gegen Python (report_verified.json) und ergänzt:
#   - 10.000x Monte-Carlo-Bayes (90%-CrI & P(Gewinner))
#   - Leave-One-Study-Out (LOSO) über alle 9 Korpus x Region-Zellen
#   - Publikationsreife ggplot2-Grafiken
# ==============================================================================

suppressPackageStartupMessages({
  library(jsonlite)
  library(ggplot2)
  library(patchwork)
  library(dplyr)
  library(scales)
})

# Pfade relativ zum Skript bestimmen
args <- commandArgs(trailingOnly = FALSE)
farg <- grep("^--file=", args, value = TRUE)
script_dir <- if (length(farg) > 0) dirname(normalizePath(sub("^--file=", "", farg[1]), winslash = "/")) else getwd()
repo_dir <- normalizePath(file.path(script_dir, "..", ".."), winslash = "/")
r_dir <- file.path(repo_dir, "r_analysis")
source(file.path(r_dir, "bayes_3h.R"), encoding = "UTF-8")

cfg_path <- file.path(repo_dir, "config", "sahel_study_symmetric.json")
run_dir  <- file.path(repo_dir, "runs", "sahel_v3")
out_dir  <- file.path(run_dir, "r_comparison")
dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)

cfg <- load_pipeline_config(cfg_path)
alpha <- 0.7
corpora <- c("01_peer_reviewed", "02_policy_thinktank", "03_humanitarian_primary")
hyps <- cfg$bayesian$hypotheses

cat("=== Starte themenunabhängige R-Analyse auf vollem sahel_v3-Korpus ===\n")
cat("Config:", cfg_path, "| alpha =", alpha, "| gamma =", cfg$bayesian$gamma_within_study, "\n\n")

# --- 1. Paritätscheck Python vs. R + MC-Bayes + LOSO -------------------------

parity_checks <- 0L
parity_passes <- 0L
max_abs_diff  <- 0.0

summary_rows <- list()
mc_rows      <- list()
loso_all     <- list()
mc_dens_list <- list()

for (corp in corpora) {
  cat(">> Korpus:", corp, "\n")
  ev_path <- file.path(run_dir, corp, "quorum2_verified.json")
  py_path <- file.path(run_dir, corp, "report_verified.json")
  evs <- load_evidences(ev_path)
  py_rep <- jsonlite::fromJSON(py_path, simplifyVector = FALSE)

  r_post <- compute_posteriors(cfg, evs, alpha = alpha)
  r_rob  <- compute_robustness_matrix(cfg, evs, alpha = alpha, max_per_study = 3L)
  r_dir  <- compute_directional_summary(cfg, evs)
  r_mc   <- compute_mc_bayes(cfg, evs, n_draws = 10000L, kappa = 20, seed = 42L)
  r_loso <- compute_loso(cfg, evs, alpha = alpha)
  if (nrow(r_loso) > 0) {
    r_loso$corpus <- corp
    loso_all[[corp]] <- r_loso
  }

  for (u in cfg$target_case_units) {
    # Paritätsprüfung Haupt-Posteriors
    for (h in hyps) {
      py_v <- as.numeric(py_rep$posteriors[[u]]$probs[[h]])
      r_v  <- as.numeric(r_post[[u]]$probs[[h]])
      diff <- abs(py_v - r_v)
      parity_checks <- parity_checks + 1L
      max_abs_diff <- max(max_abs_diff, diff)
      if (diff <= 1e-10) {
        parity_passes <- parity_passes + 1L
      } else {
        cat(sprintf("   [DIFF!] %s | %s | %s: Py=%.12f R=%.12f (diff=%.3e)\n", corp, u, h, py_v, r_v, diff))
      }
    }
    # Paritätsprüfung Robustheitsmatrix (equal_test_type, capped_per_study, capped_equal_test_type)
    for (m_name in c("equal_test_type", "capped_per_study", "capped_equal_test_type")) {
      for (h in hyps) {
        py_v <- as.numeric(py_rep$robustness[[m_name]][[u]]$probs[[h]])
        r_v  <- as.numeric(r_rob[[m_name]][[u]]$probs[[h]])
        diff <- abs(py_v - r_v)
        parity_checks <- parity_checks + 1L
        max_abs_diff <- max(max_abs_diff, diff)
        if (diff <= 1e-10) {
          parity_passes <- parity_passes + 1L
        } else {
          cat(sprintf("   [DIFF ROB!] %s | %s | %s | %s: Py=%.12f R=%.12f (diff=%.3e)\n", corp, u, m_name, h, py_v, r_v, diff))
        }
      }
    }

    # Richtungsanteile & Top-Werte
    d_info <- r_dir[[u]]
    n_h1 <- if (!is.null(d_info$counts$stuetzt_H1)) d_info$counts$stuetzt_H1 else 0L
    n_h2 <- if (!is.null(d_info$counts$stuetzt_H2)) d_info$counts$stuetzt_H2 else 0L
    sh_h1 <- if ((n_h1 + n_h2) > 0) n_h1 / (n_h1 + n_h2) else NA_real_

    # Max-Pooling gamma=0
    g0 <- r_rob$max_pooling_gamma0[[u]]$probs
    g0_top_h <- names(which.max(g0))
    g0_top_p <- as.numeric(g0[[g0_top_h]])

    summary_rows[[length(summary_rows) + 1L]] <- data.frame(
      corpus = corp,
      case_unit = u,
      studies = r_post[[u]]$study_count,
      n_h1 = n_h1, n_h2 = n_h2, n_amb = d_info$non_directional,
      share_h1 = sh_h1,
      py_h1 = as.numeric(py_rep$posteriors[[u]]$probs$H1_rein),
      py_h2 = as.numeric(py_rep$posteriors[[u]]$probs$H2_rein),
      py_int = as.numeric(py_rep$posteriors[[u]]$probs$H1xH2_interaktion),
      r_h1 = as.numeric(r_post[[u]]$probs[["H1_rein"]]),
      r_h2 = as.numeric(r_post[[u]]$probs[["H2_rein"]]),
      r_int = as.numeric(r_post[[u]]$probs[["H1xH2_interaktion"]]),
      gamma0_top = g0_top_h,
      gamma0_prob = g0_top_p,
      stringsAsFactors = FALSE
    )

    mc_u <- r_mc[[u]]
    top_mc_h <- names(which.max(vapply(mc_u$summary, `[[`, numeric(1), "p_win")))
    mc_rows[[length(mc_rows) + 1L]] <- data.frame(
      corpus = corp,
      case_unit = u,
      studies = mc_u$study_count,
      h1_med = mc_u$summary$H1_rein$median,
      h1_lo  = mc_u$summary$H1_rein$q05,
      h1_hi  = mc_u$summary$H1_rein$q95,
      h1_win = mc_u$summary$H1_rein$p_win,
      int_med = mc_u$summary$H1xH2_interaktion$median,
      int_lo  = mc_u$summary$H1xH2_interaktion$q05,
      int_hi  = mc_u$summary$H1xH2_interaktion$q95,
      int_win = mc_u$summary$H1xH2_interaktion$p_win,
      h2_med = mc_u$summary$H2_rein$median,
      h2_lo  = mc_u$summary$H2_rein$q05,
      h2_hi  = mc_u$summary$H2_rein$q95,
      h2_win = mc_u$summary$H2_rein$p_win,
      mc_winner = top_mc_h,
      stringsAsFactors = FALSE
    )

    # Für MC-Grafik ein schlankes Sample speichern (1.500 Punkte reicht für glatte Kurve)
    mc_dens_list[[paste(corp, u, sep = "|")]] <- data.frame(
      corpus = corp,
      case_unit = u,
      H1_rein = mc_u$post_mat[, "H1_rein"],
      H1xH2 = mc_u$post_mat[, "H1xH2_interaktion"],
      H2_rein = mc_u$post_mat[, "H2_rein"]
    )
  }
}

sum_df  <- do.call(rbind, summary_rows)
mc_df   <- do.call(rbind, mc_rows)
loso_df <- do.call(rbind, loso_all)

cat(sprintf("\n=== PARITÄTSERGEBNIS: %d / %d bestanden (max |Py - R| = %.3e) ===\n\n",
            parity_passes, parity_checks, max_abs_diff))

# Größte LOSO-Ausschläge je Korpus x Region
loso_worst <- loso_df |>
  group_by(corpus, case_unit, target_hyp, base_prob) |>
  slice_min(order_by = delta_pp, n = 1, with_ties = FALSE) |>
  ungroup() |>
  arrange(delta_pp)

# --- 2. Grafiken (ggplot2 + cairo_pdf) ---------------------------------------

corp_labels <- c(
  "01_peer_reviewed"        = "01 Fachstudien",
  "02_policy_thinktank"     = "02 Think-Tank",
  "03_humanitarian_primary" = "03 Humanitär"
)

mc_plot_df <- mc_df |>
  mutate(
    corp_lbl = factor(corp_labels[corpus], levels = corp_labels),
    cell_lbl = paste0(case_unit, " (n=", studies, ")")
  )

# Grafik 1: MC-Mediane + 90%-Glaubwürdigkeitsintervalle (dot-whisker!)
mc_long <- bind_rows(
  mc_plot_df |> transmute(corp_lbl, case_unit, Hyp = "H1_rein", med = h1_med, lo = h1_lo, hi = h1_hi),
  mc_plot_df |> transmute(corp_lbl, case_unit, Hyp = "H1×H2",   med = int_med, lo = int_lo, hi = int_hi),
  mc_plot_df |> transmute(corp_lbl, case_unit, Hyp = "H2_rein", med = h2_med, lo = h2_lo, hi = h2_hi)
) |>
  mutate(
    Hyp = factor(Hyp, levels = c("H1_rein", "H1×H2", "H2_rein")),
    case_unit = factor(case_unit, levels = c("Diffa", "Tillaberi", "Zentralmali"))
  )

p_mc <- ggplot(mc_long, aes(x = med * 100, y = case_unit, color = Hyp)) +
  geom_errorbar(aes(xmin = lo * 100, xmax = hi * 100), width = 0.22, linewidth = 0.85,
                orientation = "y", position = position_dodge(width = 0.55)) +
  geom_point(size = 2.4, position = position_dodge(width = 0.55)) +
  facet_wrap(~ corp_lbl, ncol = 3) +
  scale_color_manual(values = c("H1_rein" = "#1F4E79", "H1×H2" = "#D99B26", "H2_rein" = "#B84A4A")) +
  scale_x_continuous(limits = c(0, 100), labels = function(x) paste0(x, "%")) +
  labs(
    title = "10.000× Monte-Carlo-Bayes auf dem vollen sahel_v3-Korpus (Median & 90%-CrI)",
    subtitle = "Gleichzeitige Variation: Prior ~ Dirichlet(3,3,3), Likelihoods ~ Beta(κ=20), Pooling γ ∈ [0; 0,75], α ∈ [0,4; 1,0]",
    x = "Posterior-Wahrscheinlichkeit (%)", y = NULL, color = "Hypothese"
  ) +
  theme_minimal(base_size = 10) +
  theme(
    legend.position = "bottom",
    panel.grid.minor = element_blank(),
    strip.text = element_text(face = "bold", size = 10.5),
    plot.title = element_text(face = "bold", size = 12)
  )

ggsave(file.path(out_dir, "abb_R_sahel_v3_montecarlo_cri.png"), p_mc, width = 11.2, height = 4.4, dpi = 180, bg = "white")
ggsave(file.path(out_dir, "abb_R_sahel_v3_montecarlo_cri.pdf"), p_mc, width = 11.2, height = 4.4, device = cairo_pdf)

# Grafik 2: Max. Leave-One-Study-Out-Einfluss (worst drop per Corpus x Region)
clean_study_label <- function(sid) {
  s <- sub("^([A-Za-z]+_?[0-9]+[a-z]?)_.*$", "\\1", sid)
  s <- sub("_$", "", s)
  if (nchar(s) > 16) s <- substr(s, 1, 16)
  # Klare sprechende Namen für bekannte Top-Studien
  map <- c(
    "ISS_19"  = "ISS (2019)",
    "UNOW18"  = "UNOWAS (2018)",
    "PELL19"  = "Pellerin (2019)",
    "CLIN18"  = "Clingendael (2018)",
    "CLIN19"  = "Clingendael (2019)",
    "MOUS19"  = "Moussa Ibrahim (2019)",
    "CAR_16"  = "CAR (2016)",
    "UNHC19k" = "UNHCR (2019)",
    "MSF_16"  = "MSF (2016)"
  )
  if (s %in% names(map)) unname(map[[s]]) else s
}

loso_plot_df <- loso_worst |>
  mutate(
    corp_lbl = corp_labels[corpus],
    cell = paste0(corp_lbl, " | ", case_unit),
    short_study = vapply(excluded_study, clean_study_label, character(1)),
    lbl = sprintf("%.1f pp (%s)", delta_pp, short_study)
  ) |>
  arrange(delta_pp) |>
  mutate(cell = factor(cell, levels = cell))

p_loso <- ggplot(loso_plot_df, aes(x = delta_pp, y = cell)) +
  geom_vline(xintercept = 0, linetype = "dashed", color = "#333333") +
  geom_segment(aes(x = 0, xend = delta_pp, y = cell, yend = cell), linewidth = 1.2, color = "#B84A4A") +
  geom_point(size = 3.2, color = "#B84A4A") +
  geom_text(aes(label = lbl), hjust = 1.08, size = 3.0, color = "#222222") +
  scale_x_continuous(limits = c(min(loso_plot_df$delta_pp) - 16, 2)) +
  labs(
    title = "Größter Leave-One-Study-Out-Effekt (LOSO) im vollen sahel_v3-Korpus",
    subtitle = "Veränderung der jeweiligen Top-Hypothese (Prozentpunkte) beim Weglassen der einflussreichsten Einzelstudie (α = 0,7)",
    x = "Maximale Änderung Δ (Prozentpunkte)", y = NULL
  ) +
  theme_minimal(base_size = 10) +
  theme(
    panel.grid.minor = element_blank(),
    plot.title = element_text(face = "bold", size = 12)
  )

ggsave(file.path(out_dir, "abb_R_sahel_v3_loso_worst.png"), p_loso, width = 10.6, height = 4.6, dpi = 180, bg = "white")
ggsave(file.path(out_dir, "abb_R_sahel_v3_loso_worst.pdf"), p_loso, width = 10.6, height = 4.6, device = cairo_pdf)

# --- 3. Vergleichsbericht (Markdown + CSVs) -----------------------------------

write.csv(sum_df,  file.path(out_dir, "sahel_v3_r_vs_python_parity.csv"), row.names = FALSE)
write.csv(mc_df,   file.path(out_dir, "sahel_v3_r_montecarlo.csv"), row.names = FALSE)
write.csv(loso_df, file.path(out_dir, "sahel_v3_r_loso_all.csv"), row.names = FALSE)

fmt_pct <- function(x) sprintf("%.1f%%", x * 100)
md <- c(
  "# R vs. Python: Vollauswertung `sahel_v3` (3 Korpi, 319 Dokumente, 2.419 vorläufige Belege)",
  "",
  sprintf("> **Paritätscheck:** **`%d / %d`** Prüfungen bestanden (Toleranz `1e-10`; max. Differenz `|Python − R| = %.3e`).",
          parity_passes, parity_checks, max_abs_diff),
  "> **Wichtiger Status:** Beide Läufe nutzen exakt dieselbe `config/sahel_study_symmetric.json` (`α = 0,7`, `γ = 0,50`) und dieselben vorläufig regelbereinigten `quorum2_verified.json`-Dateien (*vor* abschließender manueller Originaltext-Prüfung).",
  "",
  "## 1. Exakter Vergleich Python vs. R (+ Max-Pooling `γ = 0`)",
  "| Korpus | Region (Studien) | `H1 / H2` *(+ amb.)* | Anteil `H1` | Python `H1 / H2 / H1×H2` | R `H1 / H2 / H1×H2` | Max-Pooling `γ=0` |",
  "|---|---|---:|---:|---|---|---|"
)
for (i in seq_len(nrow(sum_df))) {
  r <- sum_df[i, ]
  md <- c(md, sprintf(
    "| `%s` | **%s** (%d) | %d / %d *(+%d)* | **%.0f%%** | %s / %s / %s | %s / %s / %s | `%s` %s |",
    r$corpus, r$case_unit, r$studies, r$n_h1, r$n_h2, r$n_amb, r$share_h1 * 100,
    fmt_pct(r$py_h1), fmt_pct(r$py_h2), fmt_pct(r$py_int),
    fmt_pct(r$r_h1),  fmt_pct(r$r_h2),  fmt_pct(r$r_int),
    r$gamma0_top, fmt_pct(r$gamma0_prob)
  ))
}

md <- c(md, "",
  "## 2. R-Mehrwert: 10.000× Monte-Carlo-Bayes (`Median [90%-CrI]` & Siegquote)",
  "| Korpus | Region (Studien) | `H1_rein` | `H1×H2` | `H2_rein` | MC-Gewinner |",
  "|---|---|---|---|---|---|"
)
for (i in seq_len(nrow(mc_df))) {
  m <- mc_df[i, ]
  md <- c(md, sprintf(
    "| `%s` | **%s** (%d) | %s [%s–%s] *(%.0f%%)* | %s [%s–%s] *(%.0f%%)* | %s [%s–%s] *(%.0f%%)* | **`%s`** |",
    m$corpus, m$case_unit, m$studies,
    fmt_pct(m$h1_med), fmt_pct(m$h1_lo), fmt_pct(m$h1_hi), m$h1_win * 100,
    fmt_pct(m$int_med), fmt_pct(m$int_lo), fmt_pct(m$int_hi), m$int_win * 100,
    fmt_pct(m$h2_med), fmt_pct(m$h2_lo), fmt_pct(m$h2_hi), m$h2_win * 100,
    m$mc_winner
  ))
}

md <- c(md, "",
  "## 3. R-Mehrwert: Größter Leave-One-Study-Out-Einfluss (LOSO) je Zelle",
  "| Korpus | Region | Zielhypothese | Basiswert | Einflussreichste Studie | Ohne Studie | Δ (pp) |",
  "|---|---|---|---|---|---:|---:|"
)
for (i in seq_len(nrow(loso_worst))) {
  l <- loso_worst[i, ]
  md <- c(md, sprintf(
    "| `%s` | **%s** | `%s` | %s | `%s` | %s | **%+.1f** |",
    l$corpus, l$case_unit, l$target_hyp, fmt_pct(l$base_prob),
    substr(l$excluded_study, 1, 48), fmt_pct(l$without_prob), l$delta_pp
  ))
}

md <- c(md, "",
  "## 4. Erzeugte Abbildungen",
  "- `abb_R_sahel_v3_montecarlo_cri.{png,pdf}`",
  "- `abb_R_sahel_v3_loso_worst.{png,pdf}`"
)

writeLines(md, file.path(out_dir, "VERGLEICH_R_VS_PYTHON_SAHEL_V3.md"), useBytes = FALSE)
cat("BERICHT GESCHRIEBEN:", file.path(out_dir, "VERGLEICH_R_VS_PYTHON_SAHEL_V3.md"), "\n")
