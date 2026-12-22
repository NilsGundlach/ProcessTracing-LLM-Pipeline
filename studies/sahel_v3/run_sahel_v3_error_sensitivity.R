# ==============================================================================
# r_analysis/run_sahel_v3_error_sensitivity.R
# Quantifiziert die Auswirkung begrenzter Blind-Review-Stichproben (n = 30)
# auf die Gesamtauswertung (sahel_v3, 319 Dokumente, 2.419 Belege):
#   1. Exakte Clopper-Pearson-95%-Konfidenzintervalle (gesamt, Schicht, Korpus, Region)
#   2. Monte-Carlo-Label-Flip-Sensitivitaet ueber alle 9 Korpus x Region-Zellen:
#        - Baseline (0% Fehler)
#        - Punkt-Fehlerrate (sym. Rauschen: dir 10%, tt 6.7%, reg drop 10%)
#        - Obere 95%-KI-Grenze (dir 26.5%, tt 22.1%, reg drop 26.5%)
#        - Stress-Rauschen (dir 40%, tt 25%, reg drop 25%)
#        - Empirische Fehlermatrix aus blind_review_ausgefuellt_v1_20261220.csv
#   3. Gerichteter Bias / Tipping-Point (Worst-Case): Ab wie viel % einseitig
#      umgeklappter Sieger-Evidenzen kippt der Gewinner in jeder Zelle?
# ==============================================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(jsonlite)
})

args_f <- commandArgs(trailingOnly = FALSE)
farg <- grep("^--file=", args_f, value = TRUE)
SCRIPT_DIR <- if (length(farg) > 0L) dirname(normalizePath(sub("^--file=", "", farg[1]), winslash = "/")) else getwd()
REPO_DIR <- normalizePath(file.path(SCRIPT_DIR, "..", ".."), winslash = "/")
R_DIR    <- file.path(REPO_DIR, "r_analysis")
source(file.path(R_DIR, "bayes_3h.R"), encoding = "UTF-8")

CFG_PATH <- file.path(REPO_DIR, "config", "sahel_study_symmetric.json")
RUN_DIR  <- file.path(REPO_DIR, "runs", "sahel_v3")
OUT_DIR  <- file.path(RUN_DIR, "r_comparison")
REV_CSV  <- file.path(OUT_DIR, "blind_review_ausgefuellt_v1_20261220.csv")
KEY_CSV  <- file.path(OUT_DIR, "blind_review_schluessel.csv")

cfg <- load_pipeline_config(CFG_PATH)
alpha <- 0.7
gamma <- cfg$bayesian$gamma_within_study
hyps  <- cfg$bayesian$hypotheses
prior_vec <- setNames(rep(1 / length(hyps), length(hyps)), hyps)
corpora <- c("01_peer_reviewed", "02_policy_thinktank", "03_humanitarian_primary")
corp_pretty <- c(
  "01_peer_reviewed" = "01 Peer-Reviewed",
  "02_policy_thinktank" = "02 Policy/Think-Tank",
  "03_humanitarian_primary" = "03 Humanitär/Primär"
)
dirs_all <- c("stuetzt_H1", "stuetzt_H2", "ambivalent_oder_gegenbeleg")
tts_all  <- c("Hoop", "Smoking_Gun")

# --- 1. Clopper-Pearson 95%-KI fuer Blind-Review-Stichprobe -------------------
rev_df <- readr::read_delim(REV_CSV, delim = ";", show_col_types = FALSE,
                            locale = readr::locale(encoding = "UTF-8"), trim_ws = TRUE)
key_df <- readr::read_delim(KEY_CSV, delim = ";", show_col_types = FALSE,
                            locale = readr::locale(encoding = "UTF-8"), trim_ws = TRUE) |>
  select(review_nr, schicht)
rk <- rev_df |> left_join(key_df, by = "review_nr") |>
  mutate(
    diff_reg = human_region != llm_region,
    diff_pha = human_phase != llm_phase,
    diff_dir = human_richtung != llm_richtung,
    diff_tt  = human_testtyp != llm_testtyp,
    diff_any = diff_reg | diff_pha | diff_dir | diff_tt
  )

cp_row <- function(grp_type, grp_val, field_lbl, k_agree, n_tot) {
  bt <- stats::binom.test(k_agree, n_tot, conf.level = 0.95)
  data.frame(
    group_type = grp_type, group = grp_val, field = field_lbl,
    n = n_tot, n_agree = k_agree, n_err = n_tot - k_agree,
    agree_pct = k_agree / n_tot,
    agree_lo95 = bt$conf.int[1], agree_hi95 = bt$conf.int[2],
    err_hi95 = 1 - bt$conf.int[1],
    stringsAsFactors = FALSE
  )
}

ci_rows <- list(
  cp_row("Gesamt", "Alle (n=30)", "Region",   sum(!rk$diff_reg), nrow(rk)),
  cp_row("Gesamt", "Alle (n=30)", "Phase",    sum(!rk$diff_pha), nrow(rk)),
  cp_row("Gesamt", "Alle (n=30)", "Richtung", sum(!rk$diff_dir), nrow(rk)),
  cp_row("Gesamt", "Alle (n=30)", "Testtyp",  sum(!rk$diff_tt),  nrow(rk)),
  cp_row("Gesamt", "Alle (n=30)", "Alle 4 Felder exakt", sum(!rk$diff_any), nrow(rk))
)
for (gt in list(list(col = "schicht", lbl = "Schicht"), list(col = "korpus", lbl = "Korpus"), list(col = "llm_region", lbl = "Region"))) {
  for (gv in sort(unique(rk[[gt$col]]))) {
    sub <- rk[rk[[gt$col]] == gv, ]
    ci_rows[[length(ci_rows) + 1L]] <- cp_row(gt$lbl, gv, "Alle 4 Felder exakt", sum(!sub$diff_any), nrow(sub))
  }
}
ci_df <- dplyr::bind_rows(ci_rows)

# Empirische Fehler-Ubergangsmatrizen (LLM -> Mensch) fuer Richtung & Testtyp
dir_trans <- list()
for (d in dirs_all) {
  sub <- rk |> filter(llm_richtung == d)
  cnt <- table(factor(sub$human_richtung, levels = dirs_all))
  dir_trans[[d]] <- as.numeric(cnt) / sum(cnt)
}
tt_trans <- list()
for (t in tts_all) {
  sub <- rk |> filter(llm_testtyp == t)
  cnt <- table(factor(sub$human_testtyp, levels = tts_all))
  tt_trans[[t]] <- as.numeric(cnt) / sum(cnt)
}
reg_drop_emp <- mean(rk$diff_reg)

# --- 2. Schnelle Vektor-Bayes-Funktion auf vorbereiteten Items ----------------
lik_mat <- do.call(rbind, lapply(names(cfg$bayesian$likelihoods), function(k) {
  v <- vapply(hyps, function(h) log(as.numeric(cfg$bayesian$likelihoods[[k]][[h]])), numeric(1))
  v
}))
rownames(lik_mat) <- names(cfg$bayesian$likelihoods)
lik_keys <- rownames(lik_mat)
lik_span <- apply(lik_mat, 1, function(r) max(r) - min(r))

# Schnelle exakte Berechnung (identisch zu bayes_3h.R inkl. Tie-Averaging!)
eval_fast <- function(sids_int, dir_idx, tt_idx, keep) {
  if (!any(keep)) return(setNames(rep(1 / length(hyps), length(hyps)), hyps))
  si <- sids_int[keep]
  di <- dir_idx[keep]
  ti <- tt_idx[keep]
  lk <- paste0(tts_all[ti], "|", dirs_all[di])
  sp <- lik_span[lk]
  valid <- sp > 1e-12
  if (!any(valid)) return(setNames(rep(1 / length(hyps), length(hyps)), hyps))
  si <- si[valid]; lk <- lk[valid]; sp <- sp[valid]
  ll <- lik_mat[lk, , drop = FALSE]
  # Exaktes Tie-Averaging pro (study, span): Durchschnitt des Gewichts alpha * gamma^(rank-1)
  ord <- order(si, -sp)
  si <- si[ord]; sp <- sp[ord]; ll <- ll[ord, , drop = FALSE]
  rle_s <- rle(si)
  rk_in <- unlist(lapply(rle_s$lengths, seq_len), use.names = FALSE)
  w_raw <- alpha * (gamma ^ (rk_in - 1L))
  # Gruppen-ID pro (si, gerundetem span)
  grp <- paste(si, sprintf("%.10f", sp), sep = "_")
  w_avg <- stats::ave(w_raw, grp, FUN = mean)
  tot_ll <- colSums(ll * w_avg)
  lp <- log(prior_vec) + tot_ll
  lp <- lp - max(lp)
  pr <- exp(lp)
  setNames(pr / sum(pr), hyps)
}

# Lade alle 9 Korpus x Region-Zellen (vor-dedupliziert nach exact baseline key)
cell_data <- list()
for (corp in corpora) {
  evs <- load_evidences(file.path(RUN_DIR, corp, "quorum2_verified.json"))
  for (u in cfg$target_case_units) {
    # Roh-Evidenzen dieser Zelle in Zielphasen deduplizieren wie prepare_unit_items
    items <- prepare_unit_items(cfg, evs, u)
    if (length(items) == 0L) next
    sids <- vapply(items, `[[`, character(1), "study_id")
    lks  <- vapply(items, `[[`, character(1), "lik_key")
    parts <- strsplit(lks, "|", fixed = TRUE)
    tts <- vapply(parts, `[`, character(1), 1L)
    drs <- vapply(parts, `[`, character(1), 2L)
    cell_data[[paste(corp, u, sep = "||")]] <- list(
      corpus = corp, unit = u,
      n_ev = length(items),
      n_studies = length(unique(sids)),
      sids_int = as.integer(factor(sids)),
      dir_idx = match(drs, dirs_all),
      tt_idx = match(tts, tts_all)
    )
  }
}

# --- 3. Monte-Carlo-Szenarien fuer zufaellige / empirische Kodierfehler -------
set.seed(20261220)
N_DRAWS <- 300L

flip_random <- function(idx, n_cls, p) {
  if (p <= 0) return(idx)
  fl <- runif(length(idx)) < p
  if (!any(fl)) return(idx)
  # Gleichverteilt auf eine der *anderen* Klassen
  out <- idx
  for (j in which(fl)) {
    others <- setdiff(seq_len(n_cls), idx[j])
    out[j] <- others[sample.int(length(others), 1L)]
  }
  out
}

flip_matrix <- function(idx, trans_list, labels) {
  out <- integer(length(idx))
  for (k in seq_along(labels)) {
    pos <- which(idx == k)
    if (length(pos) == 0L) next
    probs <- trans_list[[labels[k]]]
    out[pos] <- sample.int(length(labels), length(pos), replace = TRUE, prob = probs)
  }
  out
}

scenarios <- list(
  list(name = "Punkt_10pct",    lbl = "Punkt-Fehlerrate (~10%)",     p_dir = 0.10,  p_tt = 0.067, p_reg = 0.10,  mode = "rand"),
  list(name = "Wilson95_26pct", lbl = "95%-KI-Obergrenze (~26,5%)",  p_dir = 0.265, p_tt = 0.221, p_reg = 0.265, mode = "rand"),
  list(name = "Stress_40pct",   lbl = "Stress-Rauschen (40% Dir.)",  p_dir = 0.40,  p_tt = 0.25,  p_reg = 0.25,  mode = "rand"),
  list(name = "Empirisch_BR",   lbl = "Empir. Blind-Review-Matrix",  p_dir = NA,    p_tt = NA,    p_reg = reg_drop_emp, mode = "emp")
)

base_rows <- list()
sim_rows  <- list()
tip_rows  <- list()

# Zusaetzlich: direkter Abgleich mit exaktem bayes_3h.R (Baseline-Paritaet)
max_parity_diff <- 0.0
for (ck in names(cell_data)) {
  cd <- cell_data[[ck]]
  pr_base <- eval_fast(cd$sids_int, cd$dir_idx, cd$tt_idx, rep(TRUE, cd$n_ev))
  # Exakter Parity-Check gegen compute_posteriors
  evs_tmp <- load_evidences(file.path(RUN_DIR, cd$corpus, "quorum2_verified.json"))
  pr_ref <- compute_posteriors(cfg, evs_tmp, alpha = alpha)[[cd$unit]]$probs
  ref_vec <- vapply(hyps, function(h) as.numeric(pr_ref[[h]]), numeric(1))
  max_parity_diff <- max(max_parity_diff, max(abs(pr_base - ref_vec)))
  win_h <- names(which.max(pr_base))
  win_p <- max(pr_base)
  runner_h <- names(sort(pr_base, decreasing = TRUE))[2]

  base_rows[[ck]] <- data.frame(
    corpus = cd$corpus, unit = cd$unit, n_ev = cd$n_ev, n_studies = cd$n_studies,
    p_H1 = pr_base["H1_rein"], p_H2 = pr_base["H2_rein"], p_Int = pr_base["H1xH2_interaktion"],
    winner = win_h, winner_p = win_p, runner_up = runner_h,
    stringsAsFactors = FALSE
  )

  # Monte-Carlo Szenarien
  for (sc in scenarios) {
    win_same <- 0L
    ps <- numeric(N_DRAWS)
    for (d in seq_len(N_DRAWS)) {
      keep <- runif(cd$n_ev) >= sc$p_reg
      if (sc$mode == "rand") {
        di <- flip_random(cd$dir_idx, 3L, sc$p_dir)
        ti <- flip_random(cd$tt_idx, 2L, sc$p_tt)
      } else {
        di <- flip_matrix(cd$dir_idx, dir_trans, dirs_all)
        ti <- flip_matrix(cd$tt_idx, tt_trans, tts_all)
      }
      pr <- eval_fast(cd$sids_int, di, ti, keep)
      if (names(which.max(pr)) == win_h) win_same <- win_same + 1L
      ps[d] <- pr[win_h]
    }
    sim_rows[[length(sim_rows) + 1L]] <- data.frame(
      corpus = cd$corpus, unit = cd$unit, n_ev = cd$n_ev,
      base_winner = win_h, base_p = win_p,
      scenario = sc$name, scenario_lbl = sc$lbl,
      p_winner_stable = win_same / N_DRAWS,
      med_p = stats::median(ps),
      q05_p = unname(stats::quantile(ps, 0.05)),
      q95_p = unname(stats::quantile(ps, 0.95)),
      stringsAsFactors = FALSE
    )
  }

  # Tipping-Point-Analyse (Worst-Case: einseitig gerichteter Bias!)
  # Falls Gewinner H1_rein -> klappe H1-Belege zu H2
  # Falls Gewinner H2_rein -> klappe H2-Belege zu H1
  # Falls Gewinner H1xH2_interaktion -> klappe die staerkere H1/H2-Seite zur schwaecheren
  n_h1 <- sum(cd$dir_idx == 1L)
  n_h2 <- sum(cd$dir_idx == 2L)
  if (win_h == "H1_rein") {
    src_d <- 1L; tgt_d <- 2L; bias_lbl <- "H1→H2"
  } else if (win_h == "H2_rein") {
    src_d <- 2L; tgt_d <- 1L; bias_lbl <- "H2→H1"
  } else {
    if (n_h1 >= n_h2) {
      src_d <- 1L; tgt_d <- 2L; bias_lbl <- "H1→H2 (kippt Balance)"
    } else {
      src_d <- 2L; tgt_d <- 1L; bias_lbl <- "H2→H1 (kippt Balance)"
    }
  }
  src_pos <- which(cd$dir_idx == src_d)
  tip_pct <- NA_real_
  p_grid <- seq(0.05, 0.90, by = 0.05)
  for (pg in p_grid) {
    # Erwartung ueber 80 zufaellige Ziehungen, welche Belege systematisch falsch sind
    flips <- 0L
    for (r in seq_len(80L)) {
      di <- cd$dir_idx
      k_flip <- max(1L, round(length(src_pos) * pg))
      if (length(src_pos) > 0L) {
        di[src_pos[sample.int(length(src_pos), min(k_flip, length(src_pos)))]] <- tgt_d
      }
      pr <- eval_fast(cd$sids_int, di, cd$tt_idx, rep(TRUE, cd$n_ev))
      if (names(which.max(pr)) != win_h) flips <- flips + 1L
    }
    if (flips / 80L >= 0.50) {
      tip_pct <- pg
      break
    }
  }
  tip_rows[[ck]] <- data.frame(
    corpus = cd$corpus, unit = cd$unit, n_ev = cd$n_ev,
    n_h1 = n_h1, n_h2 = n_h2, winner = win_h, winner_p = win_p,
    bias_dir = bias_lbl, tipping_pct = tip_pct,
    stringsAsFactors = FALSE
  )
}

base_df <- dplyr::bind_rows(base_rows)
sim_df  <- dplyr::bind_rows(sim_rows)
tip_df  <- dplyr::bind_rows(tip_rows)

# CSVs speichern
readr::write_csv(ci_df,   file.path(OUT_DIR, "sahel_v3_sens_clopper_pearson.csv"))
readr::write_csv(base_df, file.path(OUT_DIR, "sahel_v3_sens_baseline.csv"))
readr::write_csv(sim_df,  file.path(OUT_DIR, "sahel_v3_sens_labelflip.csv"))
readr::write_csv(tip_df,  file.path(OUT_DIR, "sahel_v3_sens_tipping.csv"))

# --- 4. Publikationsgrafik (2 Panels) -----------------------------------------
sim_plot <- sim_df |>
  mutate(
    cell = paste0(corp_pretty[corpus], "\n", unit, " (n=", n_ev, ")"),
    scenario_lbl = factor(scenario_lbl, levels = c(
      "Empir. Blind-Review-Matrix",
      "Punkt-Fehlerrate (~10%)",
      "95%-KI-Obergrenze (~26,5%)",
      "Stress-Rauschen (40% Dir.)"
    ))
  )

pa <- ggplot(sim_plot, aes(x = scenario_lbl, y = cell, fill = p_winner_stable * 100)) +
  geom_tile(color = "white", linewidth = 0.6) +
  geom_text(aes(label = sprintf("%.0f%%", p_winner_stable * 100)),
            color = ifelse(sim_plot$p_winner_stable >= 0.65, "white", "#1F2937"),
            fontface = "bold", size = 3.1) +
  scale_fill_gradient2(low = "#DC2626", mid = "#F59E0B", high = "#004C97",
                       midpoint = 65, limits = c(0, 100), name = "Sieger stabil (%)") +
  scale_x_discrete(labels = c("Empir.\nBR-Matrix", "Punkt\n(~10%)", "95%-KI\n(~26,5%)", "Stress\n(40%)")) +
  labs(
    title = "A. Stabilität unter zufälligen Kodierfehlern",
    subtitle = "Anteil von 300 Simulationen, in denen der Baseline-Sieger gewinnt",
    x = NULL, y = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", color = "#004C97"),
        panel.grid = element_blank(), legend.position = "bottom")

tip_plot <- tip_df |>
  mutate(
    cell = paste0(corp_pretty[corpus], " · ", unit),
    tip_plot_val = ifelse(is.na(tipping_pct), 95, tipping_pct * 100),
    lbl = ifelse(is.na(tipping_pct), ">90%", sprintf("%.0f%%", tipping_pct * 100)),
    robust_cat = case_when(
      is.na(tipping_pct) | tipping_pct >= 0.35 ~ "Hoch (>= 35%)",
      tipping_pct >= 0.20 ~ "Mittel (20–30%)",
      TRUE ~ "Sensibel (<= 15%)"
    )
  )

pb <- ggplot(tip_plot, aes(x = tip_plot_val, y = reorder(cell, tip_plot_val), fill = robust_cat)) +
  geom_col(width = 0.68) +
  geom_vline(xintercept = 26.5, linetype = "dashed", color = "#DC2626", linewidth = 0.7) +
  annotate("text", x = 28.0, y = 0.85, label = "95%-KI-OG (26,5%)",
           hjust = 0, vjust = 0.5, size = 2.6, color = "#DC2626", fontface = "bold") +
  geom_text(aes(label = paste0(lbl, " (", bias_dir, ")")), hjust = -0.05, size = 2.7, color = "#1F2937") +
  scale_x_continuous(limits = c(0, 128), breaks = seq(0, 90, 15)) +
  scale_fill_manual(values = c("Hoch (>= 35%)" = "#004C97", "Mittel (20–30%)" = "#D97706", "Sensibel (<= 15%)" = "#DC2626"),
                    name = "Kipp-Schwelle") +
  labs(
    title = "B. Worst-Case: Einseitig gerichteter Bias",
    subtitle = "Ab wie viel % systematischer Fehlcodierung kippt der Sieger?",
    x = "Anteil einseitig umgeklappter Sieger-Belege (%)", y = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", color = "#004C97"),
        legend.position = "bottom")

comb <- pa + pb + patchwork::plot_layout(widths = c(1.05, 1.15)) +
  patchwork::plot_annotation(
    title = "Fehler-Sensitivität des Gesamtkorpus (sahel_v3, 2.419 Belege) aus der n = 30 Blind-Review-Stichprobe",
    caption = "Engine: bayes_3h.R (alpha = 0,7; gamma = 0,5). Panel A: ungerichtete/empirische Flips (300 Draws). Panel B: gerichteter Bias auf Sieger-Evidenzen (50%-Kippschwelle)."
  )
ggsave(file.path(OUT_DIR, "abb_R_sahel_v3_error_sensitivity.pdf"), comb, width = 12.6, height = 5.6, device = grDevices::cairo_pdf)
ggsave(file.path(OUT_DIR, "abb_R_sahel_v3_error_sensitivity.png"), comb, width = 12.6, height = 5.6, dpi = 160, bg = "white")

# --- 5. Markdown-Bericht ------------------------------------------------------
fp <- function(x) ifelse(is.na(x), "–", sprintf("%.1f%%", x * 100))

md <- c(
  "# Fehler-Sensitivitätsanalyse: Von `n = 30` auf den Gesamtkorpus (`sahel_v3`, `2.419` Belege) [R]",
  "",
  "Beantwortet die methodische Kernfrage: *„Blind-Review war nur eine Stichprobe — was bedeutet die statistische Unsicherheit für die gesamte Auswertung?“*",
  "",
  "## 1. Exakte 95-%-Konfidenzintervalle (Clopper-Pearson) der `n = 30`-Stichprobe",
  "",
  "> **Wichtig:** Ein `n = 30` liefert **keine** Punktgarantie. Bei `27/30 = 90,0 %` liegt die wahre Übereinstimmung auf dem Gesamtkorpus mit 95 % Sicherheit zwischen **`73,5 %` und `97,9 %`** — die wahre Fehlerrate kann also im ungünstigen Fall bis zu **`26,5 %`** betragen.",
  "",
  "| Ebene | Gruppe | Feld | `n` | Gleich | Fehler | Übereinst. | 95-%-KI (Übereinst.) | Max. Fehlerrate (95-%-OG) |",
  "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
)
for (i in seq_len(nrow(ci_df))) {
  r <- ci_df[i, ]
  md <- c(md, sprintf("| %s | `%s` | %s | %d | %d | %d | **%s** | %s – %s | **%s** |",
                      r$group_type, r$group, r$field, r$n, r$n_agree, r$n_err,
                      fp(r$agree_pct), fp(r$agree_lo95), fp(r$agree_hi95), fp(r$err_hi95)))
}

md <- c(md, "",
  "### Was die Schichtung ehrlich zeigt",
  "- **Alle 3 Regionsfehler (`BR-08`, `BR-14`, `BR-22`)** liegen in einer einzigen Schicht (`LOSO_ISS19_Tillaberi`, `3/8 = 37,5 %`) und einer einzigen Quelle (`ISS19`).",
  "- **`01_peer_reviewed` (`n = 5`)** und **`Diffa` (`n = 3`)** sind im `n = 30`-Review stark unterrepräsentiert → dort sind die Konfidenzintervalle extrem breit (`Diffa: 0–70,8 %` mögliche Fehlerrate!).",
  "- **Konsequenz:** Für echte Aussagekraft über die Grundgesamtheit sind die Fehler **nicht** gleichmäßig — sie klumpen auf einzelne Quellen und Regionen.",
  "",
  "## 2. Wie stabil bleibt die Gesamtauswertung unter zufälligen Kodierfehlern? (`300` Simulationen)",
  "",
  "Getestet mit `bayes_3h.R` (`alpha = 0,7`, `gamma = 0,5`) auf allen `9` Korpus × Region-Zellen:",
  "",
  "| Korpus | Region | `n` | Baseline-Sieger (`P`) | Empir. BR-Matrix | Punkt (`~10%`) | 95-%-KI-OG (`~26,5%`) | Stress (`40%`) |",
  "| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |"
)
sim_wide <- sim_df |>
  select(corpus, unit, n_ev, base_winner, base_p, scenario, p_winner_stable) |>
  pivot_wider(names_from = scenario, values_from = p_winner_stable)
for (i in seq_len(nrow(sim_wide))) {
  r <- sim_wide[i, ]
  md <- c(md, sprintf("| `%s` | %s | %d | `%s` (%s) | **%s** | %s | %s | %s |",
                      r$corpus, r$unit, r$n_ev, r$base_winner, fp(r$base_p),
                      fp(r$Empirisch_BR), fp(r$Punkt_10pct), fp(r$Wilson95_26pct), fp(r$Stress_40pct)))
}

md <- c(md, "",
  "## 3. Worst-Case: Ab wie viel % *einseitig gerichtetem* Bias kippt das Ergebnis?",
  "",
  "Zufällige Fehler dämpfen das Signal nur ab — **gefährlich sind systematisch einseitige Fehler** (z. B. wenn die KI `H1` durchgängig als `H2` fehldeutet). Die Tabelle zeigt die **50-%-Kippschwelle** pro Zelle:",
  "",
  "| Korpus | Region | `n` | `H1` / `H2` | Baseline-Sieger (`P`) | Bias-Richtung | Kippt ab |",
  "| :--- | :--- | :---: | :---: | :--- | :--- | :---: |"
)
for (i in seq_len(nrow(tip_df))) {
  r <- tip_df[i, ]
  tp <- ifelse(is.na(r$tipping_pct), "> 90 %", sprintf("**%.0f %%**", r$tipping_pct * 100))
  md <- c(md, sprintf("| `%s` | %s | %d | %d / %d | `%s` (%s) | %s | %s |",
                      r$corpus, r$unit, r$n_ev, r$n_h1, r$n_h2, r$winner, fp(r$winner_p), r$bias_dir, tp))
}

md <- c(md, "",
  "Abbildung: `abb_R_sahel_v3_error_sensitivity.{png,pdf}`"
)
writeLines(md, file.path(OUT_DIR, "VERGLEICH_SENSITIVITAET_SAHEL_V3.md"), useBytes = FALSE)

cat(sprintf("FERTIG! (Baseline-Paritaet max|diff| = %.3e)\n", max_parity_diff))
print(ci_df |> filter(group_type == "Gesamt"))
cat("\n=== STABILITAET ===\n")
print(as.data.frame(sim_wide))
cat("\n=== TIPPING ===\n")
print(tip_df)
