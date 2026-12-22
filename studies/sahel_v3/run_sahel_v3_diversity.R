# ==============================================================================
# run_sahel_v3_diversity.R
# Paarweise Modell-Diversitaet nach Mitchell (2026, Kap. 15.5, Tab. 15.2)
# und Ensemble-Unabhaengigkeitspruefung nach Alpaydin (2022, Kap. 18.4)
# auf dem vollen sahel_v3-Quorum-Bestand (n = 2.419).
#
# Wichtiger methodischer Hinweis:
#   Ohne menschliche Ground-Truth lassen sich Disagreement (D = 1 - P_agree)
#   und paarweise Modell-Uebereinstimmung/Korrelation (Cramers V, Gwets AC1,
#   binaere Phi-Korrelation bei binaeren Kernentscheidungen) exakt berechnen.
#   Das echte Double-Fault-Mass (DF = beide liegen FALSCH) erfordert erst das
#   nachgelagerte menschliche Blind-Review (Ground Truth)!
# ==============================================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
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
FIELDS <- c("mechanism_direction", "test_type", "edge", "phase", "case_unit")
CODER_LABELS <- c(
  mistral_small4_combined = "Mistral Small 4",
  openai_oss_combined     = "OpenAI OSS",
  qwen38s_combined        = "Qwen38.S"
)
FIELD_LABELS <- c(
  mechanism_direction = "Richtung (H1/H2/amb.)",
  test_type           = "Testtyp (Hoop / SG)",
  edge                = "Gesamtkante",
  phase               = "Zeitphase",
  case_unit           = "Fallregion"
)

# Gesamt-Matrizen aus allen 3 Korpi zusammenfuehren
parsed_list <- lapply(CORPORA, function(corp) parse_quorum_votes(file.path(RUN_DIR, corp, "quorum2_verified.json")))
names(parsed_list) <- CORPORA
all_coders <- sort(unique(unlist(lapply(parsed_list, `[[`, "coders"))))

all_mats <- list()
for (f in FIELDS) {
  all_mats[[f]] <- dplyr::bind_rows(lapply(CORPORA, function(corp) {
    df <- parsed_list[[corp]]$matrices[[f]]
    for (cn in setdiff(all_coders, colnames(df))) df[[cn]] <- NA_character_
    df[, all_coders, drop = FALSE]
  }))
}

# Binaeres Phi / Cramers V / Disagreement D (Mitchell 2026)
cramers_v <- function(a, b) {
  tab <- table(a, b)
  if (nrow(tab) < 2L || ncol(tab) < 2L) return(NA_real_)
  chi <- suppressWarnings(stats::chisq.test(tab, correct = FALSE)$statistic)
  n <- sum(tab)
  k <- min(nrow(tab), ncol(tab))
  as.numeric(sqrt(chi / (n * (k - 1))))
}

phi_binary <- function(a, b, target_val) {
  xa <- as.integer(a == target_val)
  xb <- as.integer(b == target_val)
  if (length(unique(xa)) < 2L || length(unique(xb)) < 2L) return(NA_real_)
  suppressWarnings(as.numeric(stats::cor(xa, xb)))
}

pairs <- utils::combn(all_coders, 2L, simplify = FALSE)
rows <- list()
for (f in FIELDS) {
  mat <- all_mats[[f]]
  for (pr in pairs) {
    sub <- mat[, pr, drop = FALSE]
    sub <- sub[stats::complete.cases(sub), , drop = FALSE]
    n_sh <- nrow(sub)
    if (n_sh < 2L) next
    agree <- mean(sub[[1]] == sub[[2]])
    disagree_D <- 1.0 - agree
    cv <- cramers_v(sub[[1]], sub[[2]])
    gwet <- safe_irr_val(suppressWarnings(irrCAC::gwet.ac1.raw(sub)))$coeff
    # Binaere Entscheidungskorrelation (fuer H1- und Smoking-Gun-Erkennung)
    phi_val <- NA_real_
    phi_label <- NA_character_
    if (f == "mechanism_direction") {
      phi_val <- phi_binary(sub[[1]], sub[[2]], "stuetzt_H1")
      phi_label <- "stuetzt_H1"
    } else if (f == "test_type") {
      phi_val <- phi_binary(sub[[1]], sub[[2]], "Smoking_Gun")
      phi_label <- "Smoking_Gun"
    }
    rows[[length(rows) + 1L]] <- data.frame(
      field = f,
      field_label = FIELD_LABELS[f],
      coder_a = CODER_LABELS[pr[1]],
      coder_b = CODER_LABELS[pr[2]],
      pair_label = paste0(CODER_LABELS[pr[1]], " vs. ", CODER_LABELS[pr[2]]),
      n_shared = n_sh,
      agree_rate = agree,
      disagreement_D = disagree_D,
      cramers_v = cv,
      phi_binary = phi_val,
      phi_target = phi_label,
      gwet_ac1 = gwet,
      stringsAsFactors = FALSE
    )
  }
}
div_df <- dplyr::bind_rows(rows)
readr::write_csv(div_df, file.path(OUT_DIR, "sahel_v3_diversity_mitchell.csv"))

# Zusaetzlich: Quote an Faellen, in denen ALLE 3 Modelle exakt dasselbe sagen (3/3-Einstimmigkeit)
unanim_rows <- list()
for (f in FIELDS) {
  mat <- all_mats[[f]]
  idx3 <- rowSums(!is.na(mat)) == 3L
  sub3 <- mat[idx3, , drop = FALSE]
  n3 <- nrow(sub3)
  eq3 <- apply(sub3, 1L, function(r) length(unique(r)) == 1L)
  split_2_1 <- apply(sub3, 1L, function(r) max(table(r)) == 2L)
  split_1_1_1 <- apply(sub3, 1L, function(r) length(unique(r)) == 3L)
  # Wer ist am haeufigsten der Abweichler bei 2:1-Splits?
  diss <- c("Mistral Small 4" = 0L, "OpenAI OSS" = 0L, "Qwen38.S" = 0L)
  for (r_i in which(split_2_1)) {
    vals <- as.character(unlist(sub3[r_i, ]))
    tb <- table(vals)
    odd_val <- names(tb)[tb == 1L]
    odd_idx <- which(vals == odd_val)
    odd_lbl <- CODER_LABELS[colnames(sub3)[odd_idx]]
    diss[odd_lbl] <- diss[odd_lbl] + 1L
  }
  unanim_rows[[length(unanim_rows) + 1L]] <- data.frame(
    field = f,
    field_label = FIELD_LABELS[f],
    n_3of3 = n3,
    share_3_0 = mean(eq3),
    share_2_1 = mean(split_2_1),
    share_1_1_1 = mean(split_1_1_1),
    dissenter_mistral = diss["Mistral Small 4"],
    dissenter_oss     = diss["OpenAI OSS"],
    dissenter_qwen    = diss["Qwen38.S"],
    stringsAsFactors = FALSE
  )
}
un_df <- dplyr::bind_rows(unanim_rows)
readr::write_csv(un_df, file.path(OUT_DIR, "sahel_v3_split_diagnostics.csv"))

# Grafik: Disagreement D (Diversitaet) & 2:1-Abweichler
p1 <- ggplot(div_df, aes(x = disagreement_D * 100, y = factor(field_label, levels = rev(FIELD_LABELS[FIELDS])), color = pair_label, shape = pair_label)) +
  geom_point(size = 3.0, position = position_dodge(width = 0.48)) +
  scale_x_continuous(limits = c(0, 58), breaks = seq(0, 50, 10)) +
  scale_color_manual(values = c("#004C97", "#D95F02", "#2E7D32")) +
  labs(
    title = "A. Paarweises Disagreement D (Mitchell 2026)",
    subtitle = "Hoeher = mehr Diversitaet (weniger Gleichklang) | Niedriger = aehnlicher",
    x = "Disagreement D = 1 − Uebereinstimmung (%)", y = NULL, color = NULL, shape = NULL
  ) +
  theme_minimal(base_size = 9.5) +
  theme(plot.title = element_text(face = "bold", color = "#004C97"), legend.position = "bottom")

diss_long <- un_df |>
  select(field_label, dissenter_mistral, dissenter_oss, dissenter_qwen) |>
  tidyr::pivot_longer(-field_label, names_to = "model", values_to = "count") |>
  mutate(model = dplyr::recode(model,
    dissenter_mistral = "Mistral Small 4",
    dissenter_oss     = "OpenAI OSS",
    dissenter_qwen    = "Qwen38.S"
  ))

p2 <- ggplot(diss_long, aes(x = count, y = factor(field_label, levels = rev(FIELD_LABELS[FIELDS])), fill = model)) +
  geom_col(position = "stack", width = 0.65, color = "white", linewidth = 0.3) +
  scale_fill_manual(values = c("Mistral Small 4" = "#D95F02", "OpenAI OSS" = "#2E7D32", "Qwen38.S" = "#004C97")) +
  labs(
    title = "B. Wer weicht bei 2:1-Splits ab? (n = 717 3/3-Belege)",
    subtitle = "Anzahl der Faelle, in denen genau 1 Modell gegen die 2er-Mehrheit stimmt",
    x = "Anzahl 2:1-Einzelabweichungen", y = NULL, fill = NULL
  ) +
  theme_minimal(base_size = 9.5) +
  theme(plot.title = element_text(face = "bold", color = "#004C97"), legend.position = "bottom")

comb <- p1 + p2
ggsave(file.path(OUT_DIR, "abb_R_sahel_v3_diversity.pdf"), comb, width = 11.4, height = 4.6, device = grDevices::cairo_pdf)
ggsave(file.path(OUT_DIR, "abb_R_sahel_v3_diversity.png"), comb, width = 11.4, height = 4.6, dpi = 160, bg = "white")

# Markdown-Bericht
md <- c(
  "# Modell-Diversitaet & 2:1-Abweichler-Diagnose (`sahel_v3`) [R]",
  "",
  "> **Theoretischer Rahmen:** `Mitchell (2026, Kap. 15.5, Tab. 15.2)` (*Disagreement Measure* `D`), `Alpaydin (2022, Kap. 18.4)` (Voting senkt Varianz nur bei hinreichender Fehlerdiversitaet) & `Li & Xiao (2019)` (Konflikt-Diskontierung bei stark widerspruechlichen Quellen).",
  "> *Hinweis:* Das echte **Double-Fault-Mass (`DF` = beide Modelle liegen falsch)** kann erst nach dem manuellen **Blind-Review** (Ground Truth) berechnet werden!",
  "",
  "## 1. Paarweises Disagreement `D`, Zusammenhang (`Cramers V` / binaeres `φ`) & `AC1`",
  "",
  "| Kodierfeld | Modellpaar | n | Disagreement `D` | Cramérs `V` | Binaeres `φ` | Gwets `AC1` |",
  "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
)
for (i in seq_len(nrow(div_df))) {
  r <- div_df[i, ]
  phi_txt <- if (is.na(r$phi_binary)) "–" else sprintf("%.3f (`%s`)", r$phi_binary, r$phi_target)
  md <- c(md, sprintf("| %s | %s | %d | **%.1f%%** | %.3f | %s | %.3f |",
                      r$field_label, r$pair_label, r$n_shared, 100 * r$disagreement_D, r$cramers_v, phi_txt, r$gwet_ac1))
}

md <- c(md, "",
  "## 2. 2:1-Split-Diagnose: Wer ist im `3/3`-Bestand (`n = 717`) der Ausreisser?",
  "",
  "| Kodierfeld | Einstimmig (`3:0`) | Mehrheit (`2:1`) | Totaldissens (`1:1:1`) | Abweichler: Mistral | OpenAI OSS | Qwen38.S |",
  "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
)
for (i in seq_len(nrow(un_df))) {
  r <- un_df[i, ]
  vals_d <- c(r$dissenter_mistral, r$dissenter_oss, r$dissenter_qwen)
  mx <- max(vals_d)
  fmtd <- function(v) if (v == mx) sprintf("**%d**", v) else sprintf("%d", v)
  md <- c(md, sprintf("| %s | %.1f%% | %.1f%% | %.1f%% | %s | %s | %s |",
                      r$field_label, 100 * r$share_3_0, 100 * r$share_2_1, 100 * r$share_1_1_1,
                      fmtd(r$dissenter_mistral), fmtd(r$dissenter_oss), fmtd(r$dissenter_qwen)))
}
md <- c(md, "", "Abbildung: `abb_R_sahel_v3_diversity.{png,pdf}`")
writeLines(md, file.path(OUT_DIR, "VERGLEICH_DIVERSITY_SAHEL_V3.md"), useBytes = FALSE)

cat("FERTIG! Outputs in", OUT_DIR, "\n")
print(un_df)
