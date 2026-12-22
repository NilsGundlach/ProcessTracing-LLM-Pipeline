# ==============================================================================
# r_analysis/plot_sahel_v3_cluster_check.R
# Erzeugt eine 2-Panel-Publikationsgrafik fuer den unueberwachten
# Cluster-Gegencheck (Vorher/Nachher Sprachzentrierung + HDBSCAN-Kerncluster).
# ==============================================================================

suppressPackageStartupMessages({
  library(readr)
  library(dplyr)
  library(ggplot2)
  library(patchwork)
})

args_f <- commandArgs(trailingOnly = FALSE)
farg <- grep("^--file=", args_f, value = TRUE)
SCRIPT_DIR <- if (length(farg) > 0L) dirname(normalizePath(sub("^--file=", "", farg[1]), winslash = "/")) else getwd()
REPO_DIR <- normalizePath(file.path(SCRIPT_DIR, "..", ".."), winslash = "/")
R_DIR    <- file.path(REPO_DIR, "r_analysis")
OUT_DIR  <- file.path(REPO_DIR, "runs", "sahel_v3", "r_comparison")

conf_df <- read_delim(file.path(OUT_DIR, "cluster_check_confounders.csv"), delim = ";", show_col_types = FALSE, locale = locale(encoding = "UTF-8"))
pts_df  <- read_delim(file.path(OUT_DIR, "cluster_check_2d.csv"), delim = ";", show_col_types = FALSE, locale = locale(encoding = "UTF-8"))
prof_hd <- read_delim(file.path(OUT_DIR, "cluster_check_profiles_hdbscan.csv"), delim = ";", show_col_types = FALSE, locale = locale(encoding = "UTF-8")) |>
  filter(scope == "GLOBAL")

# Panel A: NMI Vorher (roh) vs. Nachher (lang_centered) fuer language vs. direction_only
scope_lbl <- c(
  "GLOBAL" = "Global\n(n=2.419)",
  "UNIT:Zentralmali" = "Zentralmali\n(n=1.372)",
  "UNIT:Tillaberi" = "Tillaberi\n(n=617)",
  "UNIT:Diffa" = "Diffa\n(n=430)"
)

pa_df <- conf_df |>
  filter(variable %in% c("language", "direction_only")) |>
  mutate(
    serie = case_when(
      preprocessing == "raw" & grepl("^kmeans", algorithm) & variable == "language" ~ "Sprache (roh, k-Means)",
      preprocessing == "lang_centered" & grepl("^kmeans", algorithm) & variable == "language" ~ "Sprache (zentriert, k-Means)",
      preprocessing == "lang_centered" & grepl("^kmeans", algorithm) & variable == "direction_only" ~ "Richtung H1/H2 (zentriert, k-Means)",
      preprocessing == "lang_centered" & algorithm == "hdbscan" & subset == "exkl_noise" & variable == "direction_only" ~ "Richtung H1/H2 (HDBSCAN-Kerne)",
      TRUE ~ NA_character_
    )
  ) |>
  filter(!is.na(serie)) |>
  mutate(
    scope_f = factor(scope_lbl[scope], levels = unname(scope_lbl)),
    serie = factor(serie, levels = c(
      "Sprache (roh, k-Means)",
      "Sprache (zentriert, k-Means)",
      "Richtung H1/H2 (zentriert, k-Means)",
      "Richtung H1/H2 (HDBSCAN-Kerne)"
    ))
  )

pa <- ggplot(pa_df, aes(x = scope_f, y = nmi, fill = serie)) +
  geom_col(position = position_dodge(width = 0.78), width = 0.70) +
  geom_text(aes(label = sprintf("%.2f", nmi)), position = position_dodge(width = 0.78),
            vjust = -0.35, size = 2.45, color = "#1F2937") +
  scale_y_continuous(limits = c(0, 0.62), breaks = seq(0, 0.6, 0.1)) +
  scale_fill_manual(values = c(
    "Sprache (roh, k-Means)" = "#DC2626",
    "Sprache (zentriert, k-Means)" = "#94A3B8",
    "Richtung H1/H2 (zentriert, k-Means)" = "#004C97",
    "Richtung H1/H2 (HDBSCAN-Kerne)" = "#16A34A"
  )) +
  labs(
    title = "A. Confounder-Check: Sprach-Bias vs. Kausalrichtung",
    subtitle = "NMI (0 = unabhängig, 1 = identisch) vor/nach Per-Language Mean-Centering",
    x = NULL, y = "Normalized Mutual Information (NMI)", fill = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", color = "#004C97"),
        legend.position = "bottom",
        legend.text = element_text(size = 7.4)) +
  guides(fill = guide_legend(ncol = 2))

# Panel B: 2D-PCA (sprachzentriert) mit grauem Noise und farbigen HDBSCAN-Kernen
short_lbl_map <- c(
  "0" = "C0: Korruption/Netzwerke (25H1/1H2)",
  "1" = "C1: Lokale Autorität (165H1/21H2)",
  "2" = "C2: Liptako/Tillabéri (2H1/39H2)",
  "3" = "C3: Tuareg/AQIM-Spill. (6H1/35H2)",
  "4" = "C4: Milizen/Gewalt (ECHO, 15/18)*",
  "5" = "C5: Diffa/Boko Haram (0H1/66H2)"
)
# Dynamischer Fallback falls Cluster-IDs anders sind
present_cls <- sort(unique(pts_df$hdbscan_cluster[pts_df$hdbscan_cluster >= 0]))
cls_labels <- setNames(sapply(present_cls, function(cid) {
  key <- as.character(cid)
  pr <- prof_hd |> filter(cluster_id == cid)
  if (key %in% names(short_lbl_map) && nrow(pr) == 1L) {
    short_lbl_map[[key]]
  } else if (nrow(pr) == 1L) {
    kws <- paste(head(strsplit(pr$keywords_ctfidf[1], ", ")[[1]], 2), collapse = "/")
    sprintf("C%d: %s (n=%d)", cid, kws, pr$n_ev[1])
  } else {
    sprintf("C%d", cid)
  }
}), as.character(present_cls))

noise_df <- pts_df |> filter(hdbscan_cluster == -1)
core_df  <- pts_df |> filter(hdbscan_cluster >= 0) |>
  mutate(cl_lbl = factor(cls_labels[as.character(hdbscan_cluster)], levels = unname(cls_labels)))

centroids_df <- core_df |>
  group_by(hdbscan_cluster, cl_lbl) |>
  summarise(cx = mean(pc1), cy = mean(pc2), .groups = "drop") |>
  mutate(
    short_c = paste0("C", hdbscan_cluster),
    cy = case_when(
      hdbscan_cluster == 2 ~ cy - 0.05,
      hdbscan_cluster == 5 ~ cy + 0.03,
      TRUE ~ cy
    )
  )

pal_core <- c("#004C97", "#2563EB", "#D97706", "#7C3AED", "#DC2626", "#059669", "#0891B2", "#65A30D")
pal_use  <- setNames(pal_core[seq_along(present_cls)], unname(cls_labels))

pb <- ggplot() +
  geom_point(data = noise_df, aes(x = pc1, y = pc2), color = "#CBD5E1", alpha = 0.30, size = 1.0) +
  geom_point(data = core_df, aes(x = pc1, y = pc2, color = cl_lbl), alpha = 0.85, size = 1.65) +
  geom_label(data = centroids_df, aes(x = cx, y = cy, label = short_c, color = cl_lbl),
             fill = "white", alpha = 0.88, fontface = "bold", size = 2.6, label.padding = unit(0.14, "lines"),
             show.legend = FALSE) +
  scale_color_manual(values = pal_use) +
  labs(
    title = "B. Sprachzentrierter Embedding-Raum (HDBSCAN-Kerne)",
    subtitle = sprintf("Grau = Noise (%d / %d = %.1f%%) · Farbig = 6 dichte Kerncluster", nrow(noise_df), nrow(pts_df), nrow(noise_df)/nrow(pts_df)*100),
    x = "PC1 (sprachzentrierte 768d-Embeddings)", y = "PC2", color = NULL
  ) +
  theme_minimal(base_size = 9.0) +
  theme(plot.title = element_text(face = "bold", color = "#004C97"),
        legend.position = "bottom",
        legend.text = element_text(size = 7.0)) +
  guides(color = guide_legend(ncol = 2, override.aes = list(size = 2.6, alpha = 1)))

comb <- pa + pb + plot_layout(widths = c(1.02, 1.08)) +
  plot_annotation(
    title = "Unsupervised Cluster-Gegencheck (sahel_v3, n = 2.419 Belege, embeddinggemma-2:440m)",
    caption = "Keine Hypothesen- oder Regions-Labels beim Clustering verwendet. *C4: Top-2-Studienanteil 57% (ECHO_RISK, inkl. 43 ambivalente Belege). PCA-2D dient nur der Visualisierung; HDBSCAN lief auf PCA(10)."
  )

ggsave(file.path(OUT_DIR, "abb_R_sahel_v3_cluster_check.pdf"), comb, width = 12.6, height = 5.7, device = grDevices::cairo_pdf)
ggsave(file.path(OUT_DIR, "abb_R_sahel_v3_cluster_check.png"), comb, width = 12.6, height = 5.7, dpi = 160, bg = "white")
cat("OK: abb_R_sahel_v3_cluster_check.{png,pdf}\n")
