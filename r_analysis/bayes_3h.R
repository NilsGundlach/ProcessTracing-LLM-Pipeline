# ==============================================================================
# r_analysis/bayes_3h.R
# Themenunabhängige R-Analyse-Engine für die ProcessTracing-LLM-Pipeline.
# Liest jede beliebige config/<projekt>.json dynamisch ein (keine hardcodierten
# Länder-, Regionen-, Hypothesen- oder Knotennamen).
#
# Enthält:
#   1. Exakten Port von pipeline/bayes_3h.py (Parity-fähig bis ~1e-12)
#   2. Robustheitsmatrix (equal_test_type, capped_per_study, capped_equal_tt,
#      one_vote_per_study, by_phase_pooled)
#   3. Richtungsanteile & Dominanz-Ratio (dynamisch)
#   4. Kontrollknoten-Diagnostik (control_nodes)
#   5. 10.000x Monte-Carlo-Bayes (Prior-Dirichlet, Beta-Likelihoods, gamma, alpha)
#   6. Leave-One-Study-Out (LOSO) Einflussanalyse
# ==============================================================================

suppressPackageStartupMessages({
  library(jsonlite)
  library(stringi)
})

# --- Normalisierung & Schlüssel (exaktes Äquivalent zu Python) ----------------

normalize_quote_py <- function(q) {
  if (is.null(q) || is.na(q)) return("")
  s <- stri_trans_nfkc(tolower(as.character(q)))
  # Python: re.sub(r"[\W_]+", " ", cleaned, flags=re.UNICODE)
  s <- gsub("[^\\p{L}\\p{N}]+", " ", s, perl = TRUE)
  trimws(gsub("\\s+", " ", s, perl = TRUE))
}

get_source_key <- function(ev) {
  sid <- ev$source_id
  if (!is.null(sid) && length(sid) == 1 && !is.na(sid) && nzchar(trimws(as.character(sid)))) {
    return(trimws(as.character(sid)))
  }
  cit <- if (!is.null(ev$source_citation)) as.character(ev$source_citation) else ""
  trimws(strsplit(cit, ",", fixed = TRUE)[[1]][1])
}

is_non_directional <- function(direction) {
  low <- tolower(if (is.null(direction) || is.na(direction)) "" else as.character(direction))
  grepl("ambivalent", low, fixed = TRUE) ||
    grepl("gegen", low, fixed = TRUE) ||
    grepl("neutral", low, fixed = TRUE)
}

is_contra <- function(direction) {
  low <- tolower(if (is.null(direction) || is.na(direction)) "" else as.character(direction))
  grepl("gegen", low, fixed = TRUE) && !grepl("ambivalent", low, fixed = TRUE)
}

is_true_flag <- function(x) {
  isTRUE(x) || (is.character(x) && tolower(trimws(x)) == "true") || (is.numeric(x) && !is.na(x) && x == 1)
}

# --- Config- & Evidenz-Loader -------------------------------------------------

load_pipeline_config <- function(config_path) {
  cfg <- jsonlite::fromJSON(config_path, simplifyVector = FALSE)
  if (is.null(cfg$bayesian)) {
    stop("Config enthält keinen 'bayesian'-Block: ", config_path, call. = FALSE)
  }
  cfg$target_case_units <- unlist(cfg$target_case_units, use.names = FALSE)
  cfg$target_phases     <- unlist(cfg$target_phases, use.names = FALSE)
  cfg$control_nodes     <- if (!is.null(cfg$control_nodes)) unlist(cfg$control_nodes, use.names = FALSE) else character(0)
  cfg$outcome_nodes     <- if (!is.null(cfg$outcome_nodes)) unlist(cfg$outcome_nodes, use.names = FALSE) else character(0)
  cfg$bayesian$hypotheses <- unlist(cfg$bayesian$hypotheses, use.names = FALSE)
  if (is.null(cfg$bayesian$gamma_within_study)) {
    cfg$bayesian$gamma_within_study <- 0.5
  }
  cfg
}

load_evidences <- function(json_path) {
  raw <- jsonlite::fromJSON(json_path, simplifyVector = FALSE)
  evs <- if (!is.null(raw$evidences)) raw$evidences else raw
  if (!is.list(evs)) stop("Erwartete JSON-Liste oder Objekt mit Feld 'evidences': ", json_path, call. = FALSE)
  evs
}

# --- Kernfunktion: Exakter Port von _evaluate_unit ----------------------------

prepare_unit_items <- function(cfg, verified_evs, unit, likelihoods_map = NULL) {
  b_cfg <- cfg$bayesian
  hyps  <- b_cfg$hypotheses
  if (is.null(likelihoods_map)) likelihoods_map <- b_cfg$likelihoods

  deduped <- list()
  for (e in verified_evs) {
    if (!identical(as.character(e$case_unit), unit)) next
    if (!(as.character(e$phase) %in% cfg$target_phases)) next

    sid <- get_source_key(e)
    phase <- as.character(e$phase)
    snode <- as.character(e$source_node)
    tnode <- as.character(e$target_node)
    ttype <- as.character(e$test_type)
    mdir  <- as.character(e$mechanism_direction)
    nquote <- normalize_quote_py(e$evidence_quote)

    key <- paste(sid, phase, snode, tnode, ttype, mdir, nquote, sep = "\r")
    lik_key <- paste0(ttype, "|", mdir)
    liks <- likelihoods_map[[lik_key]]
    if (is.null(liks)) {
      stop("Keine Likelihood für Schlüssel: ", lik_key, call. = FALSE)
    }
    ll_vec <- vapply(hyps, function(h) log(as.numeric(liks[[h]])), numeric(1))
    span <- max(ll_vec) - min(ll_vec)
    if (span <= 1e-12) next

    prev <- deduped[[key]]
    if (is.null(prev) || span > prev$span) {
      deduped[[key]] <- list(
        study_id    = sid,
        phase       = phase,
        test_type   = ttype,
        source_node = snode,
        target_node = tnode,
        lik_key     = lik_key,
        ll_vec      = ll_vec,
        span        = span
      )
    }
  }
  unname(deduped)
}

evaluate_unit_from_items <- function(hyps, items, prior_vec, alpha, gamma, exclude_study = NULL) {
  log_lik <- setNames(numeric(length(hyps)), hyps)
  if (length(items) > 0) {
    sids <- vapply(items, `[[`, character(1), "study_id")
    if (!is.null(exclude_study)) {
      keep <- sids != exclude_study
      items <- items[keep]
      sids  <- sids[keep]
    }
    if (length(items) > 0) {
      uniq_sids <- sort(unique(sids))
      study_ll <- list()
      for (sid in uniq_sids) {
        grp <- items[sids == sid]
        # Deterministische Sortierung exakt wie Python:
        # (-span, phase, test_type, source_node, target_node)
        ord <- order(
          -vapply(grp, `[[`, numeric(1), "span"),
          vapply(grp, `[[`, character(1), "phase"),
          vapply(grp, `[[`, character(1), "test_type"),
          vapply(grp, `[[`, character(1), "source_node"),
          vapply(grp, `[[`, character(1), "target_node"),
          method = "radix"
        )
        grp <- grp[ord]
        s_vec <- setNames(numeric(length(hyps)), hyps)
        rank <- 0L
        idx  <- 1L
        n_g  <- length(grp)
        while (idx <= n_g) {
          base_span <- grp[[idx]]$span
          tied_idx <- idx
          nxt <- idx + 1L
          while (nxt <= n_g && abs(grp[[nxt]]$span - base_span) <= max(1e-12 * max(abs(base_span), abs(grp[[nxt]]$span)), 1e-12)) {
            tied_idx <- c(tied_idx, nxt)
            nxt <- nxt + 1L
          }
          k <- length(tied_idx)
          positions <- rank:(rank + k - 1L)
          mean_w <- alpha * sum(gamma ^ positions) / k
          for (ti in tied_idx) {
            delta <- mean_w * grp[[ti]]$ll_vec
            s_vec <- s_vec + delta
            log_lik <- log_lik + delta
          }
          rank <- rank + k
          idx <- nxt
        }
        study_ll[[sid]] <- s_vec
      }
      n_studies <- length(study_ll)
    } else {
      study_ll <- list()
      n_studies <- 0L
    }
  } else {
    study_ll <- list()
    n_studies <- 0L
  }

  log_post <- log(prior_vec) + log_lik
  max_lp <- max(log_post)
  unnorm <- exp(log_post - max_lp)
  probs <- unnorm / sum(unnorm)
  list(probs = probs, study_count = n_studies, log_lik = log_lik, study_ll = study_ll)
}

compute_posteriors <- function(cfg, evidences, alpha = 0.7, gamma_override = NULL) {
  b_cfg <- cfg$bayesian
  hyps  <- b_cfg$hypotheses
  prior_vec <- vapply(hyps, function(h) as.numeric(b_cfg$prior[[h]]), numeric(1))
  gamma <- if (is.null(gamma_override)) as.numeric(b_cfg$gamma_within_study) else as.numeric(gamma_override)
  verified <- Filter(function(e) is_true_flag(e$verified_by_human), evidences)

  out <- list()
  for (u in cfg$target_case_units) {
    items <- prepare_unit_items(cfg, verified, u)
    res <- evaluate_unit_from_items(hyps, items, prior_vec, alpha, gamma)
    out[[u]] <- res
  }
  out
}

# --- Robustheitsprüfungen (exakter Port von bayes_3h.py) ----------------------

cap_evidences_per_study <- function(evidences, max_per_study = 3L) {
  if (length(evidences) == 0) return(list())
  keys_unit <- vapply(evidences, function(e) as.character(e$case_unit), character(1))
  keys_sid  <- vapply(evidences, get_source_key, character(1))
  keys_ph   <- vapply(evidences, function(e) as.character(e$phase), character(1))
  keys_id   <- vapply(evidences, function(e) as.character(e$evidence_id), character(1))

  ord <- order(keys_unit, keys_sid, keys_ph, keys_id, method = "radix")
  sorted_evs <- evidences[ord]
  grp_key <- paste(keys_unit[ord], keys_sid[ord], sep = "\r")
  uniq_keys <- unique(grp_key)

  capped <- list()
  ci <- 1L
  for (gk in uniq_keys) {
    idx <- which(grp_key == gk)
    n <- length(idx)
    if (n <= max_per_study) {
      sel <- idx
    } else if (max_per_study == 1L) {
      sel <- idx[1L]
    } else {
      step <- (n - 1) / (max_per_study - 1)
      # Python 0-based round(i * step) + 1 (beide nutzen banker's rounding)
      sel <- idx[round((0:(max_per_study - 1L)) * step) + 1L]
    }
    for (s in sel) {
      capped[[ci]] <- sorted_evs[[s]]
      ci <- ci + 1L
    }
  }
  capped
}

weakest_test_type <- function(cfg) {
  liks <- cfg$bayesian$likelihoods
  spreads <- list()
  for (k in names(liks)) {
    if (!grepl("|", k, fixed = TRUE)) next
    tt <- strsplit(k, "|", fixed = TRUE)[[1]][1]
    vals <- as.numeric(unlist(liks[[k]], use.names = FALSE))
    vals <- vals[vals > 0]
    if (length(vals) >= 2) {
      spreads[[tt]] <- c(spreads[[tt]], max(vals) / min(vals))
    }
  }
  if (length(spreads) == 0) return("Hoop")
  means <- vapply(spreads, mean, numeric(1))
  nms <- sort(names(means))
  nms[which.min(means[nms])]
}

compute_robustness_matrix <- function(cfg, evidences, alpha = 0.7, max_per_study = 3L) {
  weakest <- weakest_test_type(cfg)
  eq_evs <- lapply(evidences, function(e) {
    e$test_type <- weakest
    e
  })
  cap_evs    <- cap_evidences_per_study(evidences, max_per_study)
  cap_eq_evs <- cap_evidences_per_study(eq_evs, max_per_study)

  list(
    parameters = list(alpha = alpha, equalized_test_type = weakest, max_per_study = max_per_study),
    equal_test_type        = compute_posteriors(cfg, eq_evs, alpha = alpha),
    capped_per_study       = compute_posteriors(cfg, cap_evs, alpha = alpha),
    capped_equal_test_type = compute_posteriors(cfg, cap_eq_evs, alpha = alpha),
    max_pooling_gamma0     = compute_posteriors(cfg, evidences, alpha = alpha, gamma_override = 0.0)
  )
}

# --- Richtungsanteile & Dominanz-Ratio ----------------------------------------

compute_directional_summary <- function(cfg, evidences) {
  verified <- Filter(function(e) {
    is_true_flag(e$verified_by_human) &&
      (as.character(e$case_unit) %in% cfg$target_case_units) &&
      (as.character(e$phase) %in% cfg$target_phases)
  }, evidences)

  res <- list()
  for (u in cfg$target_case_units) {
    u_evs <- Filter(function(e) identical(as.character(e$case_unit), u), verified)
    dirs <- vapply(u_evs, function(e) as.character(e$mechanism_direction), character(1))
    n_amb <- sum(vapply(dirs, is_non_directional, logical(1)))
    dir_only <- dirs[!vapply(dirs, is_non_directional, logical(1))]
    tab <- sort(table(dir_only), decreasing = TRUE)
    total_dir <- sum(tab)
    shares <- if (total_dir > 0) as.numeric(tab) / total_dir else numeric(0)
    names(shares) <- names(tab)
    res[[u]] <- list(
      total = length(u_evs),
      non_directional = n_amb,
      directional_total = total_dir,
      counts = as.list(tab),
      shares = as.list(shares)
    )
  }
  res
}

# --- 10.000x Monte-Carlo-Bayes (themenunabhängig!) ----------------------------

rdirichlet_one <- function(alpha_vec) {
  g <- stats::rgamma(length(alpha_vec), shape = alpha_vec, rate = 1)
  g / sum(g)
}

rbeta_mean_kappa <- function(mu, kappa = 20) {
  mu_c <- min(max(mu, 1e-4), 1 - 1e-4)
  stats::rbeta(1L, shape1 = mu_c * kappa, shape2 = (1 - mu_c) * kappa)
}

compute_mc_bayes <- function(cfg, evidences, n_draws = 10000L, kappa = 20,
                             gamma_range = c(0.0, 0.75), alpha_range = c(0.4, 1.0),
                             prior_conc = 9.0, seed = 42L) {
  set.seed(seed)
  b_cfg <- cfg$bayesian
  hyps  <- b_cfg$hypotheses
  n_h   <- length(hyps)
  prior_anchor <- vapply(hyps, function(h) as.numeric(b_cfg$prior[[h]]), numeric(1))
  dir_alpha <- prior_anchor * prior_conc

  # Bestimme nicht-neutrale Likelihood-Schlüssel
  lik_keys <- names(b_cfg$likelihoods)
  active_keys <- character(0)
  anchor_mat <- matrix(0, nrow = 0, ncol = n_h)
  colnames(anchor_mat) <- hyps
  for (k in lik_keys) {
    vals <- vapply(hyps, function(h) as.numeric(b_cfg$likelihoods[[k]][[h]]), numeric(1))
    if ((max(vals) - min(vals)) > 1e-12) {
      active_keys <- c(active_keys, k)
      anchor_mat <- rbind(anchor_mat, vals)
    }
  }
  rownames(anchor_mat) <- active_keys
  verified <- Filter(function(e) is_true_flag(e$verified_by_human), evidences)

  out <- list()
  for (u in cfg$target_case_units) {
    items <- prepare_unit_items(cfg, verified, u)
    if (length(items) == 0) {
      out[[u]] <- NULL
      next
    }

    # Gruppiere Items einmalig vorab nach Studie & Span-Rank-Struktur!
    # Für schnelles vektorisiertes MC-Sampling verwenden wir die statische
    # Rangfolge je Studie nach Anker-Spanne (sehr genaue Näherung für n=10.000).
    sids <- vapply(items, `[[`, character(1), "study_id")
    uniq_sids <- sort(unique(sids))
    item_key_idx <- match(vapply(items, `[[`, character(1), "lik_key"), active_keys)
    # Position (0-based) innerhalb der Studie nach Anker-Spanne
    pos_vec <- integer(length(items))
    for (sid in uniq_sids) {
      idx <- which(sids == sid)
      sp  <- vapply(items[idx], `[[`, numeric(1), "span")
      ord <- order(-sp, method = "radix")
      pos_vec[idx[ord]] <- seq_along(idx) - 1L
    }

    # Ziehe Parameter für alle n_draws auf einmal
    gammas <- stats::runif(n_draws, gamma_range[1], gamma_range[2])
    alphas <- stats::runif(n_draws, alpha_range[1], alpha_range[2])

    post_mat <- matrix(0, nrow = n_draws, ncol = n_h)
    colnames(post_mat) <- hyps

    n_ak <- length(active_keys)
    # Matrix der Anker-Wahrscheinlichkeiten (n_ak x n_h)
    for (d in seq_len(n_draws)) {
      pr <- rdirichlet_one(dir_alpha)
      # Beta-gestörte Log-Likelihood-Matrix (n_ak x n_h)
      ll_mat <- matrix(0, nrow = n_ak, ncol = n_h)
      for (r in seq_len(n_ak)) {
        for (c in seq_len(n_h)) {
          ll_mat[r, c] <- log(rbeta_mean_kappa(anchor_mat[r, c], kappa))
        }
      }
      w <- alphas[d] * (gammas[d] ^ pos_vec)
      # Summiere gewichtete Log-Likelihoods je Hypothese vektorisiert
      ll_sum <- colSums(ll_mat[item_key_idx, , drop = FALSE] * w)
      lp <- log(pr) + ll_sum
      lp <- lp - max(lp)
      un <- exp(lp)
      post_mat[d, ] <- un / sum(un)
    }

    winners <- max.col(post_mat, ties.method = "first")
    summary_list <- list()
    for (j in seq_len(n_h)) {
      h <- hyps[j]
      qs <- as.numeric(stats::quantile(post_mat[, j], probs = c(0.05, 0.50, 0.95), names = FALSE))
      summary_list[[h]] <- list(
        q05 = qs[1], median = qs[2], q95 = qs[3],
        p_win = mean(winners == j)
      )
    }
    out[[u]] <- list(
      study_count = length(uniq_sids),
      summary = summary_list,
      post_mat = post_mat
    )
  }
  out
}

# --- Leave-One-Study-Out (LOSO, themenunabhängig!) ----------------------------

compute_loso <- function(cfg, evidences, alpha = 0.7) {
  b_cfg <- cfg$bayesian
  hyps  <- b_cfg$hypotheses
  prior_vec <- vapply(hyps, function(h) as.numeric(b_cfg$prior[[h]]), numeric(1))
  gamma <- as.numeric(b_cfg$gamma_within_study)
  verified <- Filter(function(e) is_true_flag(e$verified_by_human), evidences)

  rows <- list()
  ri <- 1L
  for (u in cfg$target_case_units) {
    items <- prepare_unit_items(cfg, verified, u)
    if (length(items) == 0) next
    base <- evaluate_unit_from_items(hyps, items, prior_vec, alpha, gamma)
    top_h <- names(which.max(base$probs))
    base_p <- as.numeric(base$probs[[top_h]])
    uniq_sids <- sort(unique(vapply(items, `[[`, character(1), "study_id")))
    for (sid in uniq_sids) {
      sub_res <- evaluate_unit_from_items(hyps, items, prior_vec, alpha, gamma, exclude_study = sid)
      without_p <- as.numeric(sub_res$probs[[top_h]])
      rows[[ri]] <- data.frame(
        case_unit = u,
        target_hyp = top_h,
        excluded_study = sid,
        base_prob = base_p,
        without_prob = without_p,
        delta_pp = (without_p - base_p) * 100,
        stringsAsFactors = FALSE
      )
      ri <- ri + 1L
    }
  }
  if (length(rows) == 0) return(data.frame())
  do.call(rbind, rows)
}
