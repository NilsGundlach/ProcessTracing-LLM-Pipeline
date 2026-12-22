# ==============================================================================
# intercoder_irr.R — Themenunabhaengige Intercoder-Reliabilitaet (irrCAC / irr)
# ==============================================================================
# Berechnet formale Reliabilitaetskoeffizienten (Gwets AC1, Krippendorffs Alpha,
# Fleiss' Kappa, Brennan-Prediger, rohe Uebereinstimmung) aus quorum2*.json-
# Dateien der ProcessTracing-LLM-Pipeline.
#
# Erwartetes Format in `ambiguity_note`:
#   - [Konsens: coderA, coderB] ...
#   - [Konflikt (coderA, coderB, ...): feld: coderA=wertA vs. coderB=wertB; ... | Coder=...]
#
# Wichtiger methodischer Hinweis:
#   Da quorum2*.json nur Fundstellen enthaelt, die von mindestens 2 Modellen
#   extrahierbar waren, misst diese Auswertung die KLASSIFIKATIONS-Reliabilitaet
#   bedingt auf Erkennung (nicht den Detektions-Recall).
# ==============================================================================

suppressPackageStartupMessages({
  library(jsonlite)
  library(irrCAC)
  library(dplyr)
})

DEFAULT_IRR_FIELDS <- c(
  "case_unit",
  "phase",
  "source_node",
  "target_node",
  "test_type",
  "mechanism_direction"
)

parse_quorum_votes <- function(json_path, fields = DEFAULT_IRR_FIELDS) {
  raw <- jsonlite::fromJSON(json_path, simplifyVector = FALSE)
  evs <- raw$evidences
  if (is.null(evs) || length(evs) == 0L) {
    stop("Keine Eintraege in `evidences` gefunden: ", json_path)
  }

  # Alle vorkommenden Coder-Namen automatisch erkennen
  all_coders <- character(0)
  parsed <- vector("list", length(evs))

  for (i in seq_along(evs)) {
    ev <- evs[[i]]
    note <- if (is.null(ev$ambiguity_note)) "" else as.character(ev$ambiguity_note)
    # Erstes eckiges Klammerpaar extrahieren
    m_brk <- regexpr("^\\[[^\\]]+\\]", note, perl = TRUE)
    if (m_brk == -1L) {
      stop(sprintf("Zeile %d (%s): unerwartetes ambiguity_note-Format: %s",
                   i, ev$evidence_id, substr(note, 1, 80)))
    }
    hdr <- substr(note, 2L, attr(m_brk, "match.length") - 1L)
    # Metadaten-Suffix hinter "|" entfernen
    hdr <- trimws(sub("\\|.*$", "", hdr))

    coders_i <- character(0)
    conflict_map <- list()

    if (grepl("^Konsens:", hdr)) {
      who_str <- trimws(sub("^Konsens:\\s*", "", hdr))
      coders_i <- trimws(strsplit(who_str, ",")[[1]])
      coders_i <- coders_i[nzchar(coders_i)]
    } else if (grepl("^Konflikt\\s*\\(", hdr)) {
      m_who <- regmatches(hdr, regexpr("^Konflikt\\s*\\([^)]+\\)", hdr, perl = TRUE))
      who_str <- sub("^Konflikt\\s*\\(", "", sub("\\)$", "", m_who))
      coders_i <- trimws(strsplit(who_str, ",")[[1]])
      coders_i <- coders_i[nzchar(coders_i)]

      body <- trimws(sub("^Konflikt\\s*\\([^)]+\\)\\s*:\\s*", "", hdr))
      if (nzchar(body)) {
        parts <- trimws(strsplit(body, ";")[[1]])
        for (pt in parts) {
          if (!nzchar(pt)) next
          colon_pos <- regexpr(":", pt, fixed = TRUE)
          if (colon_pos == -1L) next
          fname <- trimws(substr(pt, 1L, colon_pos - 1L))
          val_str <- trimws(substr(pt, colon_pos + 1L, nchar(pt)))
          votes_raw <- trimws(strsplit(val_str, "\\s+vs\\.\\s+", perl = TRUE)[[1]])
          fmap <- character(0)
          for (vr in votes_raw) {
            eq_pos <- regexpr("=", vr, fixed = TRUE)
            if (eq_pos == -1L) next
            cname <- trimws(substr(vr, 1L, eq_pos - 1L))
            cval  <- trimws(substr(vr, eq_pos + 1L, nchar(vr)))
            fmap[cname] <- cval
          }
          conflict_map[[fname]] <- fmap
        }
      }
    } else {
      stop(sprintf("Zeile %d (%s): weder Konsens noch Konflikt: %s",
                   i, ev$evidence_id, substr(hdr, 1, 80)))
    }

    all_coders <- union(all_coders, coders_i)

    # Basiswerte (Konsenswert) fuer jedes Feld
    base_vals <- vapply(fields, function(f) {
      v <- ev[[f]]
      if (is.null(v)) NA_character_ else as.character(v)
    }, character(1))

    parsed[[i]] <- list(
      evidence_id = as.character(ev$evidence_id),
      source_id   = if (is.null(ev$source_id)) NA_character_ else as.character(ev$source_id),
      case_unit   = base_vals["case_unit"],
      phase       = base_vals["phase"],
      coders      = coders_i,
      base_vals   = base_vals,
      conflicts   = conflict_map
    )
  }

  all_coders <- sort(all_coders)
  n_items <- length(parsed)
  n_coders <- length(all_coders)

  # Rating-Matrizen je Feld (plus zusammengesetzte Kante source_node -> target_node)
  field_mats <- list()
  for (f in fields) {
    mat <- matrix(NA_character_, nrow = n_items, ncol = n_coders,
                  dimnames = list(NULL, all_coders))
    for (i in seq_len(n_items)) {
      it <- parsed[[i]]
      for (c_nm in it$coders) {
        if (!is.null(it$conflicts[[f]]) && c_nm %in% names(it$conflicts[[f]])) {
          mat[i, c_nm] <- it$conflicts[[f]][[c_nm]]
        } else {
          mat[i, c_nm] <- it$base_vals[[f]]
        }
      }
    }
    field_mats[[f]] <- as.data.frame(mat, stringsAsFactors = FALSE)
  }

  if (all(c("source_node", "target_node") %in% fields)) {
    edge_mat <- matrix(NA_character_, nrow = n_items, ncol = n_coders,
                       dimnames = list(NULL, all_coders))
    sn <- field_mats[["source_node"]]
    tn <- field_mats[["target_node"]]
    for (c_nm in all_coders) {
      both_ok <- !is.na(sn[[c_nm]]) & !is.na(tn[[c_nm]])
      edge_mat[both_ok, c_nm] <- paste0(sn[[c_nm]][both_ok], " -> ", tn[[c_nm]][both_ok])
    }
    field_mats[["edge"]] <- as.data.frame(edge_mat, stringsAsFactors = FALSE)
  }

  meta <- data.frame(
    evidence_id = vapply(parsed, `[[`, character(1), "evidence_id"),
    source_id   = vapply(parsed, `[[`, character(1), "source_id"),
    case_unit   = vapply(parsed, `[[`, character(1), "case_unit"),
    phase       = vapply(parsed, `[[`, character(1), "phase"),
    n_coders    = vapply(parsed, function(x) length(x$coders), integer(1)),
    stringsAsFactors = FALSE
  )

  list(meta = meta, coders = all_coders, matrices = field_mats)
}

safe_irr_val <- function(expr) {
  res <- tryCatch(expr, error = function(e) NULL)
  if (is.null(res) || is.null(res$est)) {
    return(list(coeff = NA_real_, se = NA_real_, ci_lo = NA_real_, ci_hi = NA_real_, pa = NA_real_))
  }
  est <- res$est
  ci <- c(NA_real_, NA_real_)
  if (!is.null(est$conf.int) && is.character(est$conf.int)) {
    nums <- as.numeric(regmatches(est$conf.int, gregexpr("-?[0-9]+\\.?[0-9]*", est$conf.int))[[1]])
    if (length(nums) >= 2L) ci <- nums[1:2]
  }
  list(
    coeff = suppressWarnings(as.numeric(est$coeff.val)),
    se    = suppressWarnings(as.numeric(est$coeff.se)),
    ci_lo = ci[1],
    ci_hi = ci[2],
    pa    = suppressWarnings(as.numeric(est$pa))
  )
}

compute_field_irr <- function(df_ratings, field_name, subset_label, corpus_label) {
  # Nur Zeilen mit mindestens 2 Bewertungen
  valid <- rowSums(!is.na(df_ratings)) >= 2L
  sub <- df_ratings[valid, , drop = FALSE]
  n_items <- nrow(sub)
  if (n_items < 2L) {
    return(data.frame(
      corpus = corpus_label, subset = subset_label, field = field_name,
      n_items = n_items, n_categories = 0L,
      pct_agree = NA_real_, exact_agree_items = NA_real_,
      gwet_ac1 = NA_real_, ac1_ci_lo = NA_real_, ac1_ci_hi = NA_real_,
      kripp_alpha = NA_real_, alpha_ci_lo = NA_real_, alpha_ci_hi = NA_real_,
      fleiss_kappa = NA_real_, bp_coeff = NA_real_,
      stringsAsFactors = FALSE
    ))
  }

  # Zeilenweiser exakter Konsensanteil (alle vorhandenen Coder stimmen ueberein)
  exact_vec <- apply(sub, 1L, function(r) {
    vals <- unique(stats::na.omit(r))
    length(vals) == 1L
  })
  exact_share <- mean(exact_vec)
  n_cats <- length(unique(stats::na.omit(unlist(sub))))

  # Bei genau 1 Kategorie (100% Einigkeit) liefern manche Koeffizienten NaN -> explizit 1.0 setzen
  if (n_cats <= 1L) {
    return(data.frame(
      corpus = corpus_label, subset = subset_label, field = field_name,
      n_items = n_items, n_categories = n_cats,
      pct_agree = 1.0, exact_agree_items = 1.0,
      gwet_ac1 = 1.0, ac1_ci_lo = 1.0, ac1_ci_hi = 1.0,
      kripp_alpha = NA_real_, alpha_ci_lo = NA_real_, alpha_ci_hi = NA_real_,
      fleiss_kappa = NA_real_, bp_coeff = 1.0,
      stringsAsFactors = FALSE
    ))
  }

  gwet <- safe_irr_val(suppressWarnings(irrCAC::gwet.ac1.raw(sub)))
  krip <- safe_irr_val(suppressWarnings(irrCAC::krippen.alpha.raw(sub)))
  flei <- safe_irr_val(suppressWarnings(irrCAC::fleiss.kappa.raw(sub)))
  bp   <- safe_irr_val(suppressWarnings(irrCAC::bp.coeff.raw(sub)))

  data.frame(
    corpus = corpus_label,
    subset = subset_label,
    field = field_name,
    n_items = n_items,
    n_categories = n_cats,
    pct_agree = gwet$pa,
    exact_agree_items = exact_share,
    gwet_ac1 = gwet$coeff,
    ac1_ci_lo = gwet$ci_lo,
    ac1_ci_hi = gwet$ci_hi,
    kripp_alpha = krip$coeff,
    alpha_ci_lo = krip$ci_lo,
    alpha_ci_hi = krip$ci_hi,
    fleiss_kappa = flei$coeff,
    bp_coeff = bp$coeff,
    stringsAsFactors = FALSE
  )
}

compute_pairwise_irr <- function(df_ratings, field_name, corpus_label) {
  coders <- colnames(df_ratings)
  pairs <- utils::combn(coders, 2L, simplify = FALSE)
  out <- list()
  for (pr in pairs) {
    sub <- df_ratings[, pr, drop = FALSE]
    keep <- stats::complete.cases(sub)
    sub <- sub[keep, , drop = FALSE]
    n_items <- nrow(sub)
    if (n_items < 2L) next
    raw_agree <- mean(sub[[1]] == sub[[2]])
    gwet <- safe_irr_val(suppressWarnings(irrCAC::gwet.ac1.raw(sub)))
    krip <- safe_irr_val(suppressWarnings(irrCAC::krippen.alpha.raw(sub)))
    out[[length(out) + 1L]] <- data.frame(
      corpus = corpus_label,
      coder_a = pr[1],
      coder_b = pr[2],
      field = field_name,
      n_shared = n_items,
      pct_agree = raw_agree,
      gwet_ac1 = gwet$coeff,
      kripp_alpha = krip$coeff,
      stringsAsFactors = FALSE
    )
  }
  if (length(out) == 0L) return(data.frame())
  dplyr::bind_rows(out)
}
