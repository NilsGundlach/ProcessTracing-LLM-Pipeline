# ==============================================================================
# run_sahel_v3_irr.R — Formale Intercoder-Reliabilitaet (irrCAC) auf sahel_v3
# ==============================================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(ggplot2)
  library(readr)
})

args <- commandArgs(trailingOnly = FALSE)
farg <- grep("^--file=", args, value = TRUE)
SCRIPT_DIR <- if (length(farg) > 0L) dirname(normalizePath(sub("^--file=", "", farg[1]), winslash = "/")) else getwd()
ROOT_DIR <- normalizePath(file.path(SCRIPT_DIR, "..", ".."), winslash = "/")
R_DIR <- file.path(ROOT_DIR, "r_analysis")
source(file.path(R_DIR, "intercoder_irr.R"), encoding = "UTF-8")

RUN_DIR <- file.path(ROOT_DIR, "runs", "sahel_v3")
OUT_DIR <- file.path(RUN_DIR, "r_comparison")
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

CORPORA <- c("01_peer_reviewed", "02_policy_thinktank", "03_humanitarian_primary")
REPORT_FIELDS <- c("mechanism_direction", "test_type", "edge", "source_node", "target_node", "phase", "case_unit")

FIELD_LABELS <- c(
  mechanism_direction = "Erklaerungsrichtung (H1/H2/amb.)",
  test_type           = "Testtyp (Hoop / Smoking Gun)",
  edge                = "Gesamtkante (Start -> Ziel)",
  source_node         = "Startknoten",
  target_node         = "Zielknoten",
  phase               = "Zeitphase (2012-16 / 2017-20)",
  case_unit           = "Fallregion"
)

CODER_LABELS <- c(
  mistral_small4_combined = "Mistral Small 4",
  openai_oss_combined     = "OpenAI OSS",
  qwen38s_combined        = "Qwen38.S"
)

CORPUS_LABELS <- c(
  "01_peer_reviewed"        = "01 Fachstudien",
  "02_policy_thinktank"     = "02 Policy / Think-Tank",
  "03_humanitarian_primary" = "03 Humanitaer / Primaer",
  "GESAMT"                  = "Gesamt (sahel_v3)"
)

cat("Lese quorum2_verified.json aus allen 3 sahel_v3-Korpi...\n")
parsed_list <- list()
for (corp in CORPORA) {
  jp <- file.path(RUN_DIR, corp, "quorum2_verified.json")
  parsed_list[[corp]] <- parse_quorum_votes(jp)
  m <- parsed_list[[corp]]$meta
  cat(sprintf("  %s: n = %d | 2/3-Abdeckung = %d | 3/3-Abdeckung = %d\n",
              corp, nrow(m), sum(m$n_coders == 2L), sum(m$n_coders == 3L)))
}

# Gesamt-Korpus zusammenfuehren
all_coders <- sort(unique(unlist(lapply(parsed_list, `[[`, "coders"))))
all_meta <- dplyr::bind_rows(lapply(CORPORA, function(corp) {
  m <- parsed_list[[corp]]$meta
  m$corpus <- corp
  m
}))
all_mats <- list()
for (f in REPORT_FIELDS) {
  all_mats[[f]] <- dplyr::bind_rows(lapply(CORPORA, function(corp) {
    df <- parsed_list[[corp]]$matrices[[f]]
    for (cn in setdiff(all_coders, colnames(df))) df[[cn]] <- NA_character_
    df[, all_coders, drop = FALSE]
  }))
}
parsed_list[["GESAMT"]] <- list(meta = all_meta, coders = all_coders, matrices = all_mats)

# 1. Gesamt- & Korpus-Reliabilitaet (alle Quorum>=2 UND 3/3-Vollstaendige)
irr_rows <- list()
pair_rows <- list()
coverage_rows <- list()

for (corp in c(CORPORA, "GESAMT")) {
  obj <- parsed_list[[corp]]
  m <- obj$meta
  coverage_rows[[length(coverage_rows) + 1L]] <- data.frame(
    corpus = corp,
    n_total = nrow(m),
    n_2of3 = sum(m$n_coders == 2L),
    n_3of3 = sum(m$n_coders == 3L),
    share_3of3 = mean(m$n_coders == 3L),
    stringsAsFactors = FALSE
  )

  for (f in REPORT_FIELDS) {
    mat <- obj$matrices[[f]]
    # Alle Quorum>=2-Faelle (NA-tolerant)
    irr_rows[[length(irr_rows) + 1L]] <- compute_field_irr(mat, f, "alle_quorum2", corp)
    # Strikt 3/3-Vollstaendige
    idx3 <- obj$meta$n_coders == 3L
    irr_rows[[length(irr_rows) + 1L]] <- compute_field_irr(mat[idx3, , drop = FALSE], f, "nur_3von3", corp)
    # Paarweise (nur fuer Korpi und Gesamt)
    pw <- compute_pairwise_irr(mat, f, corp)
    if (nrow(pw) > 0L) pair_rows[[length(pair_rows) + 1L]] <- pw
  }
}

irr_df <- dplyr::bind_rows(irr_rows)
pair_df <- dplyr::bind_rows(pair_rows)
cov_df <- dplyr::bind_rows(coverage_rows)

readr::write_csv(irr_df, file.path(OUT_DIR, "sahel_v3_irr_summary.csv"))
readr::write_csv(pair_df, file.path(OUT_DIR, "sahel_v3_irr_pairwise.csv"))
readr::write_csv(cov_df, file.path(OUT_DIR, "sahel_v3_irr_coverage.csv"))

# 2. Grafik: Gwets AC1 vs. Krippendorffs Alpha (Gesamt & je Korpus, mit 95%-KI)
plot_df <- irr_df |>
  filter(subset == "alle_quorum2", corpus %in% c(CORPORA, "GESAMT"),
         field %in% c("mechanism_direction", "test_type", "edge", "source_node", "target_node", "phase", "case_unit")) |>
  mutate(
    field_label = factor(FIELD_LABELS[field], levels = rev(FIELD_LABELS[REPORT_FIELDS])),
    corpus_label = factor(CORPUS_LABELS[corpus], levels = CORPUS_LABELS[c(CORPORA, "GESAMT")])
  ) |>
  tidyr::pivot_longer(
    cols = c(gwet_ac1, kripp_alpha, fleiss_kappa),
    names_to = "metric", values_to = "value"
  ) |>
  mutate(
    metric_label = factor(dplyr::recode(metric,
      gwet_ac1 = "Gwets AC1 (robust gg. Schiefe)",
      kripp_alpha = "Krippendorffs Alpha",
      fleiss_kappa = "Fleiss' Kappa"
    ), levels = c("Gwets AC1 (robust gg. Schiefe)", "Krippendorffs Alpha", "Fleiss' Kappa"))
  )

p_irr <- ggplot(plot_df, aes(x = value, y = field_label, color = metric_label, shape = metric_label)) +
  geom_vline(xintercept = c(0.67, 0.80), linetype = "dashed", color = "grey60", linewidth = 0.45) +
  geom_point(size = 2.6, position = position_dodge(width = 0.45)) +
  facet_wrap(~ corpus_label, ncol = 2) +
  scale_x_continuous(limits = c(0, 1.02), breaks = seq(0, 1, 0.2)) +
  scale_color_manual(values = c(
    "Gwets AC1 (robust gg. Schiefe)" = "#004C97",
    "Krippendorffs Alpha"            = "#D95F02",
    "Fleiss' Kappa"                  = "#6B7280"
  )) +
  labs(
    title = "Intercoder-Reliabilitaet der 3 KI:Connect-NRW-Modelle (sahel_v3, n = 2.419)",
    subtitle = "Klassifikations-Reliabilitaet bedingt auf Quorum >= 2/3 (gestrichelt: Alpha = 0,67 vorlaeufig / 0,80 streng nach Krippendorff)",
    x = "Reliabilitaetskoeffizient",
    y = NULL,
    color = "Metrik",
    shape = "Metrik",
    caption = "Quelle: irrCAC (R 4.5.3) auf sahel_v3/*/quorum2_verified.json. Modelle: Mistral Small 4, Qwen38.S, OpenAI OSS."
  ) +
  theme_minimal(base_size = 10.5) +
  theme(
    legend.position = "bottom",
    plot.title = element_text(face = "bold", color = "#004C97"),
    strip.text = element_text(face = "bold"),
    panel.grid.minor = element_blank()
  )

ggsave(file.path(OUT_DIR, "abb_R_sahel_v3_irr.pdf"), p_irr, width = 10.8, height = 6.8, device = grDevices::cairo_pdf)
ggsave(file.path(OUT_DIR, "abb_R_sahel_v3_irr.png"), p_irr, width = 10.8, height = 6.8, dpi = 160, bg = "white")

# 3. Markdown-Bericht erzeugen
fmt_num <- function(x) ifelse(is.na(x), "–", sprintf("%.3f", x))
fmt_pct <- function(x) ifelse(is.na(x), "–", sprintf("%.1f%%", x * 100))

md <- c(
  "# Formale Intercoder-Reliabilitaet (`irrCAC`) – `sahel_v3` [R]",
  "",
  "> **Methodischer Hinweis (wichtig fuer die Einordnung):** Da `quorum2_verified.json` nur Textstellen enthaelt, die von mindestens **2 der 3 Modelle** erkannt wurden, messen diese Koeffizienten die **Klassifikations-Reliabilitaet bedingt auf Erkennung** (*nicht* den Detektions-Recall ueber den gesamten Rohtext). Die starke Mengen-Asymmetrie der Rohkandidaten (`OpenAI OSS` `1.454` vs. `Qwen38.S` `2.874` vs. `Mistral Small 4` `14.165`) muss stets daneben berichtet werden.",
  "",
  "## 1. Modell-Abdeckung im bereinigten Quorum-Bestand",
  "",
  "| Korpus | Gesamt (n) | 2 von 3 Modellen | 3 von 3 Modellen | Anteil 3/3 |",
  "| :--- | :---: | :---: | :---: | :---: |"
)
for (i in seq_len(nrow(cov_df))) {
  r <- cov_df[i, ]
  md <- c(md, sprintf("| %s | %d | %d | %d | %s |",
                      CORPUS_LABELS[r$corpus], r$n_total, r$n_2of3, r$n_3of3, fmt_pct(r$share_3of3)))
}

md <- c(md, "",
  "## 2. Gesamt-Reliabilitaet (`sahel_v3`, alle `n = 2.419` Quorum≥2-Belege)",
  "",
  "| Kodierfeld | n | Kat. | Exakt-Konsens | Gwets AC1 [95%-KI] | Krippendorffs α [95%-KI] | Fleiss' κ | Brennan-Prediger |",
  "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
)
sub_all <- irr_df |> filter(corpus == "GESAMT", subset == "alle_quorum2")
for (f in REPORT_FIELDS) {
  r <- sub_all[sub_all$field == f, ]
  md <- c(md, sprintf("| %s | %d | %d | %s | **%s** [%s–%s] | %s [%s–%s] | %s | %s |",
                      FIELD_LABELS[f], r$n_items, r$n_categories, fmt_pct(r$exact_agree_items),
                      fmt_num(r$gwet_ac1), fmt_num(r$ac1_ci_lo), fmt_num(r$ac1_ci_hi),
                      fmt_num(r$kripp_alpha), fmt_num(r$alpha_ci_lo), fmt_num(r$alpha_ci_hi),
                      fmt_num(r$fleiss_kappa), fmt_num(r$bp_coeff)))
}

n_3of3_total <- sum(parsed_list[["GESAMT"]]$meta$n_coders == 3L)
tt_vals <- unlist(parsed_list[["GESAMT"]]$matrices[["test_type"]])
tt_tab <- sort(table(stats::na.omit(tt_vals)), decreasing = TRUE)
tt_txt <- paste(sprintf("`%s`: %d (%.1f%%)", names(tt_tab), as.integer(tt_tab), 100 * as.numeric(tt_tab) / sum(tt_tab)), collapse = ", ")

md <- c(md, "",
  sprintf("## 3. Sensitivitaet: Strikt 3-von-3-vollstaendige Belege (`n = %d`)", n_3of3_total),
  "",
  sprintf("> **Hinweis zum Praevalenz-Paradoxon bei `test_type`:** Verteilung aller Modellstimmen: %s. Durch die starke Dominanz von `Hoop` brechen `Krippendorffs α` und `Fleiss' κ` trotz hoher roher Uebereinstimmung rechnerisch ein (klassisches Praevalenz-Paradoxon nach Gwet 2008). Deshalb ist **Gwets AC1** hier das zentrale Mass fuer die Beurteilung von `test_type`.", tt_txt),
  "",
  "| Kodierfeld | n | Exakt-Konsens (3/3) | Gwets AC1 | Krippendorffs α | Fleiss' κ |",
  "| :--- | :---: | :---: | :---: | :---: | :---: |"
)
sub_3 <- irr_df |> filter(corpus == "GESAMT", subset == "nur_3von3")
for (f in REPORT_FIELDS) {
  r <- sub_3[sub_3$field == f, ]
  md <- c(md, sprintf("| %s | %d | %s | **%s** | %s | %s |",
                      FIELD_LABELS[f], r$n_items, fmt_pct(r$exact_agree_items),
                      fmt_num(r$gwet_ac1), fmt_num(r$kripp_alpha), fmt_num(r$fleiss_kappa)))
}

md <- c(md, "",
  "## 4. Paarweise Modell-Reliabilitaet (`GESAMT`, Kernfelder)",
  "",
  "| Modellpaar | Feld | Gemeinsam (n) | Rohe Uebereinst. | Gwets AC1 | Krippendorffs α |",
  "| :--- | :--- | :---: | :---: | :---: | :---: |"
)
sub_pw <- pair_df |> filter(corpus == "GESAMT", field %in% c("mechanism_direction", "test_type", "edge", "phase", "case_unit"))
for (i in seq_len(nrow(sub_pw))) {
  r <- sub_pw[i, ]
  md <- c(md, sprintf("| %s vs. %s | %s | %d | %s | **%s** | %s |",
                      CODER_LABELS[r$coder_a], CODER_LABELS[r$coder_b],
                      FIELD_LABELS[r$field], r$n_shared, fmt_pct(r$pct_agree),
                      fmt_num(r$gwet_ac1), fmt_num(r$kripp_alpha)))
}

md <- c(md, "",
  "## 5. Korpus-Aufschluesselung (Gwets AC1 / Krippendorffs α, alle Quorum≥2)",
  "",
  "| Korpus | Richtung (AC1 / α) | Testtyp (AC1 / α) | Kante (AC1 / α) | Phase (AC1 / α) | Region (AC1 / α) |",
  "| :--- | :---: | :---: | :---: | :---: | :---: |"
)
for (corp in CORPORA) {
  get_pair <- function(f) {
    r <- irr_df |> filter(corpus == corp, subset == "alle_quorum2", field == f)
    sprintf("%s / %s", fmt_num(r$gwet_ac1), fmt_num(r$kripp_alpha))
  }
  md <- c(md, sprintf("| %s | %s | %s | %s | %s | %s |",
                      CORPUS_LABELS[corp], get_pair("mechanism_direction"), get_pair("test_type"),
                      get_pair("edge"), get_pair("phase"), get_pair("case_unit")))
}

md <- c(md, "",
  "Abbildung: `abb_R_sahel_v3_irr.{png,pdf}`"
)

writeLines(md, file.path(OUT_DIR, "VERGLEICH_IRR_SAHEL_V3.md"), useBytes = FALSE)
cat("\nFERTIG: Outputs in ", OUT_DIR, "\n", sep = "")
print(sub_all |> select(field, n_items, exact_agree_items, gwet_ac1, kripp_alpha, fleiss_kappa))
