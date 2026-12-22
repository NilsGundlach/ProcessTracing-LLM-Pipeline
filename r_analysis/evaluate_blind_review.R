# ==============================================================================
# evaluate_blind_review.R — Themenunabhaengige Auswertung des Blind-Reviews [R]
# ==============================================================================
# Berechnet den symmetrischen Intercoder-Abgleich (Mensch vs. LLM-Quorum):
#   1. Gesamt-Quorum vs. Mensch: Exakte Uebereinstimmung, Gwets AC1, Kripp. Alpha
#   2. Klassenspezifische Precision, Recall & F1 (Referenz = menschl. Erstbewertung, Szepannek 2026; Hilbert et al. 2025)
#   3. Einzelmodell-Uebereinstimmung (Mistral / OpenAI OSS / Qwen38.S) mit Mensch
#   4. ECHTES gemeinsames Abweichungsmass DF (Double Fault, Mitchell 2026)
#   5. Kompakte Abweichungsliste zur nachfolgenden Adjudikation am Originaltext
#
# Standardmaessig auf runs/sahel_v3/r_comparison/ ausfuehrbar, oder per CLI-Args:
#   Rscript evaluate_blind_review.R <review.csv> <run_dir> <out_dir> [method_note]
# ==============================================================================

suppressPackageStartupMessages({
  library(dplyr)
  library(tidyr)
  library(readr)
  library(ggplot2)
  library(patchwork)
  library(irrCAC)
  library(jsonlite)
})

args_cli <- commandArgs(trailingOnly = TRUE)
args_f <- commandArgs(trailingOnly = FALSE)
farg <- grep("^--file=", args_f, value = TRUE)
SCRIPT_DIR <- if (length(farg) > 0L) dirname(normalizePath(sub("^--file=", "", farg[1]), winslash = "/")) else getwd()
ROOT_DIR <- normalizePath(file.path(SCRIPT_DIR, ".."), winslash = "/")
source(file.path(SCRIPT_DIR, "intercoder_irr.R"), encoding = "UTF-8")

RUN_DIR <- if (length(args_cli) >= 2L) normalizePath(args_cli[2], winslash = "/") else file.path(ROOT_DIR, "runs", "sahel_v3")
OUT_DIR <- if (length(args_cli) >= 3L) normalizePath(args_cli[3], winslash = "/", mustWork = FALSE) else file.path(RUN_DIR, "r_comparison")
RUN_LABEL <- basename(RUN_DIR)
METHOD_NOTE <- if (length(args_cli) >= 4L && nzchar(args_cli[4])) {
  args_cli[4]
} else {
  "Zweistufiges Blind-Review-Verfahren (Kontext + PDF-Quelle + verdeckte KI-Begruendung zur Begrenzung von Automation Bias / Ankereffekt, Wanderwitz 2026, S. 389)."
}
REVIEW_CSV <- if (length(args_cli) >= 1L) args_cli[1] else {
  cand_new <- file.path(OUT_DIR, "blind_review_ausgefuellt.csv")
  cand_bak <- file.path(OUT_DIR, "blind_review_ausgefuellt_v1_20261220.csv")
  if (file.exists(cand_new)) cand_new else cand_bak
}
dir.create(OUT_DIR, recursive = TRUE, showWarnings = FALSE)

cat("Lese Review-CSV:", REVIEW_CSV, "\n")
rev_df <- readr::read_delim(REVIEW_CSV, delim = ";", show_col_types = FALSE,
                            locale = readr::locale(encoding = "UTF-8"), trim_ws = TRUE)
# Zeilen mit ausgefuellter menschlicher Bewertung
rev_df <- rev_df |> filter(!is.na(human_richtung) & nzchar(human_richtung))
n_rev <- nrow(rev_df)
cat(sprintf("Bewertete Faelle: %d\n", n_rev))

# Einzelmodell-Stimmen aus quorum2_verified.json dazu laden
corpora <- unique(rev_df$korpus)
vote_lookup <- list()
for (corp in corpora) {
  jp <- file.path(RUN_DIR, corp, "quorum2_verified.json")
  if (!file.exists(jp)) next
  pv <- parse_quorum_votes(jp)
  for (i in seq_len(nrow(pv$meta))) {
    eid <- pv$meta$evidence_id[i]
    vote_lookup[[paste(corp, eid, sep = "||")]] <- list(
      case_unit           = pv$matrices$case_unit[i, , drop = FALSE],
      phase               = pv$matrices$phase[i, , drop = FALSE],
      mechanism_direction = pv$matrices$mechanism_direction[i, , drop = FALSE],
      test_type           = pv$matrices$test_type[i, , drop = FALSE]
    )
  }
}

# 1. Quorum vs. Mensch (pro Feld)
field_map <- list(
  list(key = "case_unit",           lbl = "Region",   h = "human_region",   l = "llm_region"),
  list(key = "phase",               lbl = "Phase",    h = "human_phase",    l = "llm_phase"),
  list(key = "mechanism_direction", lbl = "Richtung", h = "human_richtung", l = "llm_richtung"),
  list(key = "test_type",           lbl = "Testtyp",  h = "human_testtyp",  l = "llm_testtyp")
)

quorum_rows <- list()
for (fm in field_map) {
  hv <- as.character(rev_df[[fm$h]])
  lv <- as.character(rev_df[[fm$l]])
  ok <- !is.na(hv) & nzchar(hv) & hv != "AUSSCHLIESSEN" & !is.na(lv) & nzchar(lv)
  sub <- data.frame(human = hv[ok], llm = lv[ok], stringsAsFactors = FALSE)
  n_k <- nrow(sub)
  acc <- mean(sub$human == sub$llm)
  gw <- safe_irr_val(suppressWarnings(irrCAC::gwet.ac1.raw(sub)))$coeff
  kr <- safe_irr_val(suppressWarnings(irrCAC::krippen.alpha.raw(sub)))$coeff
  quorum_rows[[length(quorum_rows) + 1L]] <- data.frame(
    field = fm$key, label = fm$lbl, n = n_k,
    n_agree = sum(sub$human == sub$llm),
    n_diff  = sum(sub$human != sub$llm),
    exact_agree = acc, gwet_ac1 = gw, kripp_alpha = kr,
    stringsAsFactors = FALSE
  )
}
quorum_df <- dplyr::bind_rows(quorum_rows)

# 2. Klassenspezifische Precision / Recall / F1 (Richtung & Testtyp)
prf_rows <- list()
for (fm in field_map[3:4]) {
  hv <- as.character(rev_df[[fm$h]])
  lv <- as.character(rev_df[[fm$l]])
  ok <- !is.na(hv) & nzchar(hv) & hv != "AUSSCHLIESSEN"
  hv <- hv[ok]; lv <- lv[ok]
  classes <- sort(unique(c(hv, lv)))
  for (cl in classes) {
    tp <- sum(hv == cl & lv == cl)
    fp <- sum(hv != cl & lv == cl)
    fn <- sum(hv == cl & lv != cl)
    prec <- if ((tp + fp) > 0) tp / (tp + fp) else NA_real_
    rec  <- if ((tp + fn) > 0) tp / (tp + fn) else NA_real_
    f1   <- if (!is.na(prec) && !is.na(rec) && (prec + rec) > 0) 2 * prec * rec / (prec + rec) else NA_real_
    prf_rows[[length(prf_rows) + 1L]] <- data.frame(
      field = fm$lbl, class = cl, support_human = tp + fn, pred_llm = tp + fp,
      tp = tp, fp = fp, fn = fn, precision = prec, recall = rec, f1 = f1,
      stringsAsFactors = FALSE
    )
  }
}
prf_df <- dplyr::bind_rows(prf_rows)

# 3. Einzelmodell-Accuracy vs. Mensch & ECHTES Double-Fault (Mitchell 2026)
coders <- c("mistral_small4_combined", "openai_oss_combined", "qwen38s_combined")
coder_lbl <- c(
  mistral_small4_combined = "Mistral Small 4",
  openai_oss_combined     = "OpenAI OSS",
  qwen38s_combined        = "Qwen38.S"
)

model_rows <- list()
df_rows <- list()
for (fm in field_map) {
  hv <- as.character(rev_df[[fm$h]])
  # Matrix [n_rev x 3] mit korrektem Vote (1/0/NA)
  corr_mat <- matrix(NA_integer_, nrow = n_rev, ncol = length(coders), dimnames = list(NULL, coders))
  for (i in seq_len(n_rev)) {
    if (is.na(hv[i]) || !nzchar(hv[i]) || hv[i] == "AUSSCHLIESSEN") next
    lk <- vote_lookup[[paste(rev_df$korpus[i], rev_df$evidence_id[i], sep = "||")]]
    if (is.null(lk)) next
    vrow <- lk[[fm$key]]
    for (cn in coders) {
      if (cn %in% colnames(vrow)) {
        val <- as.character(vrow[[cn]][1])
        if (!is.na(val) && nzchar(val)) {
          corr_mat[i, cn] <- as.integer(val == hv[i])
        }
      }
    }
  }
  for (cn in coders) {
    v <- corr_mat[, cn]
    ok <- !is.na(v)
    if (sum(ok) == 0L) next
    model_rows[[length(model_rows) + 1L]] <- data.frame(
      field = fm$lbl, model = coder_lbl[cn], n_voted = sum(ok),
      n_correct = sum(v[ok] == 1L), accuracy = mean(v[ok] == 1L),
      stringsAsFactors = FALSE
    )
  }
  # Paarweises ECHTES Double Fault DF = beide liegen FALSCH!
  pairs <- utils::combn(coders, 2L, simplify = FALSE)
  for (pr in pairs) {
    a <- corr_mat[, pr[1]]; b <- corr_mat[, pr[2]]
    ok <- !is.na(a) & !is.na(b)
    if (sum(ok) < 2L) next
    n_sh <- sum(ok)
    both_wrong <- sum(a[ok] == 0L & b[ok] == 0L)
    both_right <- sum(a[ok] == 1L & b[ok] == 1L)
    disagree   <- sum(a[ok] != b[ok])
    df_rows[[length(df_rows) + 1L]] <- data.frame(
      field = fm$lbl,
      pair = paste0(coder_lbl[pr[1]], " vs. ", coder_lbl[pr[2]]),
      n_shared = n_sh,
      both_right = both_right,
      both_wrong = both_wrong,
      double_fault_DF = both_wrong / n_sh,
      disagreement_D  = disagree / n_sh,
      stringsAsFactors = FALSE
    )
  }
}
model_df <- dplyr::bind_rows(model_rows)
double_fault_df <- dplyr::bind_rows(df_rows)

# 4. Abweichungsliste (alle Faelle mit >= 1 Unterschied)
diffs <- rev_df |>
  mutate(
    diff_reg = human_region   != llm_region,
    diff_pha = human_phase    != llm_phase,
    diff_dir = human_richtung != llm_richtung,
    diff_tt  = human_testtyp  != llm_testtyp,
    any_diff = diff_reg | diff_pha | diff_dir | diff_tt
  ) |>
  filter(any_diff)

# CSVs speichern
readr::write_csv(quorum_df, file.path(OUT_DIR, "blind_review_eval_quorum.csv"))
readr::write_csv(prf_df, file.path(OUT_DIR, "blind_review_eval_prf.csv"))
readr::write_csv(model_df, file.path(OUT_DIR, "blind_review_eval_models.csv"))
readr::write_csv(double_fault_df, file.path(OUT_DIR, "blind_review_eval_double_fault.csv"))

# Grafik (3-Panel)
p_mod <- model_df |>
  dplyr::bind_rows(quorum_df |> transmute(field = label, model = "Quorum (>=2/3)", n_voted = n, n_correct = n_agree, accuracy = exact_agree)) |>
  mutate(
    field = factor(field, levels = rev(c("Phase", "Region", "Richtung", "Testtyp"))),
    model = factor(model, levels = c("Quorum (>=2/3)", "Qwen38.S", "OpenAI OSS", "Mistral Small 4"))
  )

pa <- ggplot(p_mod, aes(x = accuracy * 100, y = field, color = model, shape = model)) +
  geom_point(size = 3.1, position = position_dodge(width = 0.5)) +
  scale_x_continuous(limits = c(40, 103), breaks = seq(40, 100, 10)) +
  scale_color_manual(values = c("Quorum (>=2/3)" = "#004C97", "Qwen38.S" = "#2563EB", "OpenAI OSS" = "#16A34A", "Mistral Small 4" = "#D95F02")) +
  labs(
    title = sprintf("A. Uebereinstimmung mit menschl. Erstcodierung (n = %d)", n_rev),
    subtitle = "Einzelmodelle vs. Quorum (>= 2/3) – Intercoder-Abgleich, keine unfehlbare Ground Truth",
    x = "Uebereinstimmung (%)", y = NULL, color = NULL, shape = NULL
  ) +
  theme_minimal(base_size = 9.2) +
  theme(plot.title = element_text(face = "bold", color = "#004C97"), legend.position = "bottom")

pb <- ggplot(double_fault_df, aes(x = double_fault_DF * 100, y = factor(field, levels = rev(c("Phase", "Region", "Richtung", "Testtyp"))), fill = pair)) +
  geom_col(position = position_dodge(width = 0.72), width = 0.65) +
  scale_x_continuous(limits = c(0, max(15, max(double_fault_df$double_fault_DF * 100, na.rm = TRUE) + 4))) +
  scale_fill_manual(values = c("#004C97", "#D95F02", "#16A34A")) +
  labs(
    title = "B. Echtes Double-Fault-Mass DF (Mitchell 2026)",
    subtitle = "Anteil Faelle, in denen BEIDE Modelle gemeinsam falsch liegen",
    x = "Double Fault DF (%)", y = NULL, fill = NULL
  ) +
  theme_minimal(base_size = 9.2) +
  theme(plot.title = element_text(face = "bold", color = "#004C97"), legend.position = "bottom") +
  guides(fill = guide_legend(ncol = 1))

comb <- pa + pb + patchwork::plot_annotation(
  title = sprintf("Auswertung des menschlichen Blind-Reviews (%s, n = %d Faelle)", RUN_LABEL, n_rev),
  caption = sprintf("Quelle: %s. %s", basename(REVIEW_CSV), METHOD_NOTE)
)
ggsave(file.path(OUT_DIR, sprintf("abb_R_%s_blind_review.pdf", RUN_LABEL)), comb, width = 11.4, height = 4.9, device = grDevices::cairo_pdf)
ggsave(file.path(OUT_DIR, sprintf("abb_R_%s_blind_review.png", RUN_LABEL)), comb, width = 11.4, height = 4.9, dpi = 160, bg = "white")

# Markdown-Bericht
fmt_pct <- function(x) ifelse(is.na(x), "–", sprintf("%.1f%%", x * 100))
fmt_num <- function(x) ifelse(is.na(x), "–", sprintf("%.3f", x))

md <- c(
  sprintf("# Auswertung des menschlichen Blind-Reviews (`%s`, `n = %d`) [R]", RUN_LABEL, n_rev),
  "",
  sprintf("> **Eingabedatei:** `%s` (`%d` vollstaendig bewertete Faelle).", basename(REVIEW_CSV), n_rev),
  sprintf("> **Methoden-Hinweis (`Wanderwitz 2026, S. 389`):** %s", METHOD_NOTE),
  "",
  "## 1. Quorum (`>= 2/3`) vs. menschliche Erstcodierung (Intercoder-Abgleich)",
  "",
  "| Kodierfeld | n | Gleich | Abweich. | Uebereinst. | Gwets `AC1` | Krippendorffs `α` |",
  "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |"
)
for (i in seq_len(nrow(quorum_df))) {
  r <- quorum_df[i, ]
  md <- c(md, sprintf("| %s | %d | %d | %d | **%s** | **%s** | %s |",
                      r$label, r$n, r$n_agree, r$n_diff, fmt_pct(r$exact_agree), fmt_num(r$gwet_ac1), fmt_num(r$kripp_alpha)))
}

md <- c(md, "",
  "## 2. Klassenspezifische Precision, Recall & F1 (Referenz: Mensch; `Szepannek 2026`; `Hilbert et al. 2025`)",
  "",
  "| Feld | Klasse | Mensch (`n`) | KI (`n`) | TP | FP | FN | Precision | Recall | F1 |",
  "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"
)
for (i in seq_len(nrow(prf_df))) {
  r <- prf_df[i, ]
  md <- c(md, sprintf("| %s | `%s` | %d | %d | %d | %d | %d | %s | %s | **%s** |",
                      r$field, r$class, r$support_human, r$pred_llm, r$tp, r$fp, r$fn,
                      fmt_pct(r$precision), fmt_pct(r$recall), fmt_pct(r$f1)))
}

md <- c(md, "",
  "## 3. Einzelmodelle vs. menschliche Erstcodierung (auf jeweils mitcodierten Faellen)",
  "",
  "| Feld | Modell | Mitcodiert (`n`) | Gleich (`n`) | Uebereinst. |",
  "| :--- | :--- | :---: | :---: | :---: |"
)
for (i in seq_len(nrow(model_df))) {
  r <- model_df[i, ]
  md <- c(md, sprintf("| %s | %s | %d | %d | **%s** |", r$field, r$model, r$n_voted, r$n_correct, fmt_pct(r$accuracy)))
}

md <- c(md, "",
  "## 4. Gemeinsames Abweichungsmass `DF` (*Double Fault*, `Mitchell 2026, Kap. 15.5, Tab. 15.2`)",
  "",
  "> **Epistemologischer Hinweis:** `DF` misst hier, wie oft beide Modelle **gemeinsam von der menschlichen Erstcodierung abweichen** — ob tatsächlich ein Modellfehler oder ein menschlicher Bias / Grenzfall vorliegt, entscheidet erst die **Adjudikation** in Abschnitt 5.",
  "",
  "| Feld | Modellpaar | Gemeinsam (`n`) | Beide gleich | Beide abw. | **`DF` (gem. Abw.)** | Disagreement `D` |",
  "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |"
)
for (i in seq_len(nrow(double_fault_df))) {
  r <- double_fault_df[i, ]
  md <- c(md, sprintf("| %s | %s | %d | %d | %d | **%s** | %s |",
                      r$field, r$pair, r$n_shared, r$both_right, r$both_wrong, fmt_pct(r$double_fault_DF), fmt_pct(r$disagreement_D)))
}

md <- c(md, "",
  sprintf("## 5. Alle Abweichungen zwischen Mensch und Quorum (`%d` Faelle)", nrow(diffs)),
  "",
  "| Review-Nr | ID | Schicht | Geaenderte Felder | Mensch | KI-Quorum |",
  "| :--- | :--- | :--- | :--- | :--- | :--- |"
)
for (i in seq_len(nrow(diffs))) {
  r <- diffs[i, ]
  ch <- c()
  hm <- c(); lm <- c()
  if (isTRUE(r$diff_reg)) { ch <- c(ch, "Region"); hm <- c(hm, r$human_region); lm <- c(lm, r$llm_region) }
  if (isTRUE(r$diff_pha)) { ch <- c(ch, "Phase");  hm <- c(hm, r$human_phase);  lm <- c(lm, r$llm_phase) }
  if (isTRUE(r$diff_dir)) { ch <- c(ch, "Richtung"); hm <- c(hm, r$human_richtung); lm <- c(lm, r$llm_richtung) }
  if (isTRUE(r$diff_tt))  { ch <- c(ch, "Testtyp"); hm <- c(hm, r$human_testtyp); lm <- c(lm, r$llm_testtyp) }
  md <- c(md, sprintf("| `%s` | `%s` | `%s` | %s | `%s` | `%s` |",
                      r$review_nr, r$evidence_id, r$schicht, paste(ch, collapse = ", "),
                      paste(hm, collapse = " / "), paste(lm, collapse = " / ")))
}
md <- c(md, "", sprintf("Abbildung: `abb_R_%s_blind_review.{png,pdf}`", RUN_LABEL))
writeLines(md, file.path(OUT_DIR, sprintf("AUSWERTUNG_BLIND_REVIEW_%s.md", toupper(RUN_LABEL))), useBytes = FALSE)

cat("FERTIG! Outputs in", OUT_DIR, "\n")
print(quorum_df)
cat("\n=== EINZELMODELLE ===\n")
print(model_df)
cat("\n=== DOUBLE FAULT ===\n")
print(double_fault_df)
