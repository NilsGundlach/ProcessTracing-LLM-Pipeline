"""Themenunabhängiges Multi-Hypothesen-Bayesian-Process-Tracing auf Basis von PipelineConfig."""

import collections
import math
from typing import Dict, Iterable

from pipeline.config_loader import PipelineConfig
from pipeline.models import ProcessEvidence
from pipeline.text_utils import normalize_quote


def _evaluate_unit(
    cfg: PipelineConfig,
    verified: list[ProcessEvidence],
    unit: str,
    prior: Dict[str, float],
    conservatism: float,
) -> dict:
    b_cfg = cfg.bayesian
    hyps = b_cfg.hypotheses
    gamma = b_cfg.gamma_within_study
    deduped = {}

    for e in verified:
        if e.case_unit != unit or e.phase not in cfg.target_phases:
            continue
        study_id = e.source_id or e.source_citation.split(",", 1)[0].strip()
        key = (
            study_id,
            e.phase,
            e.source_node,
            e.target_node,
            e.test_type,
            e.mechanism_direction,
            normalize_quote(e.evidence_quote),
        )
        lik_key = f"{e.test_type}|{e.mechanism_direction}"
        liks = b_cfg.likelihoods[lik_key]
        ll_vec = {h: math.log(liks[h]) for h in hyps}
        span = max(ll_vec.values()) - min(ll_vec.values())
        if key not in deduped or span > deduped[key]["span"]:
            deduped[key] = {
                "study_id": study_id,
                "phase": e.phase,
                "test_type": e.test_type,
                "ll_vec": ll_vec,
                "span": span,
            }

    by_stratum = collections.defaultdict(list)
    for item in deduped.values():
        stratum = (item["study_id"], item["phase"], item["test_type"])
        by_stratum[stratum].append((item["span"], item["ll_vec"]))

    log_lik = {h: 0.0 for h in hyps}
    study_ll = {}
    for (study_id, _, _), items in sorted(by_stratum.items()):
        items_sorted = sorted(items, key=lambda x: x[0], reverse=True)
        study_vec = study_ll.setdefault(study_id, {h: 0.0 for h in hyps})
        for k, (_, ll_vec) in enumerate(items_sorted):
            weight = conservatism * (gamma ** k)
            for h in hyps:
                delta = weight * ll_vec[h]
                study_vec[h] += delta
                log_lik[h] += delta

    absence_flags = []
    unit_evidences = [
        e for e in verified
        if e.case_unit == unit and e.phase in cfg.target_phases
    ]
    if b_cfg.absence_rules:
        for rule in b_cfg.absence_rules:
            is_present = any(
                all(
                    getattr(e, field) in (values if isinstance(values, list) else [values])
                    for field, values in selector.items()
                )
                for e in unit_evidences
                for selector in rule.match_any
            )
            if not is_present:
                absence_flags.append(rule.name)
                for h in hyps:
                    log_lik[h] += conservatism * math.log(rule.likelihoods[h])
    else:
        has_gov_node = cfg.governance_node and any(
            e.mechanism_direction == "stuetzt_H1"
            and (e.source_node == cfg.governance_node or e.target_node == cfg.governance_node)
            for e in unit_evidences
        )
        has_h2 = any(e.mechanism_direction == "stuetzt_H2" for e in unit_evidences)
        legacy_absence = [
            ("missing_governance_substitution", bool(has_gov_node)),
            ("missing_h2_spillover", has_h2),
        ]
        for name, is_present in legacy_absence:
            if not is_present and name in b_cfg.absence_penalties:
                absence_flags.append(name)
                for h in hyps:
                    log_lik[h] += conservatism * math.log(b_cfg.absence_penalties[name][h])

    log_post = {h: math.log(prior[h]) + log_lik[h] for h in hyps}
    max_lp = max(log_post.values())
    unnorm = {h: math.exp(log_post[h] - max_lp) for h in hyps}
    total = sum(unnorm.values())
    return {
        "probs": {h: unnorm[h] / total for h in hyps},
        "study_count": len(study_ll),
        "absence": absence_flags,
        "log_lik": log_lik,
        "study_ll": study_ll,
    }


def compute_multi_hypothesis_posteriors(
    cfg: PipelineConfig,
    evidences: Iterable[ProcessEvidence],
    conservatism: float = 1.0,
) -> Dict[str, dict]:
    """
    Berechnet normierte Posteriors über alle in cfg.bayesian.hypotheses definierten
    Hypothesen mit Within-Study-Pooling (gamma), Faktor alpha und Absence-of-Evidence.
    """
    if not 0.0 < conservatism <= 1.0:
        raise ValueError("conservatism (alpha) muss in (0, 1] liegen")

    verified = [e for e in evidences if e.verified_by_human]
    results = {}
    for unit in cfg.target_case_units:
        res = _evaluate_unit(cfg, verified, unit, cfg.bayesian.prior, conservatism)
        results[unit] = {
            "probs": res["probs"],
            "study_count": res["study_count"],
            "absence": res["absence"],
        }
    return results


def compute_sensitivity_and_woe(
    cfg: PipelineConfig,
    evidences: Iterable[ProcessEvidence],
    alphas: tuple[float, ...] = (1.0, 0.7, 0.5),
    skeptic_prior_weight: float = 0.60,
) -> Dict[str, dict]:
    """
    Berechnet Weight of Evidence (dB) sowie Alpha- und Prior-Sensitivitätsanalysen
    gemäß Fairfield & Charman (2022, Kap. 4 & 7).
    """
    verified = [e for e in evidences if e.verified_by_human]
    hyps = cfg.bayesian.hypotheses
    scale_db = 10.0 / math.log(10.0)
    diagnostics = {}

    for unit in cfg.target_case_units:
        base = _evaluate_unit(cfg, verified, unit, cfg.bayesian.prior, 1.0)
        ref = hyps[0]
        net_woe_db = {
            f"{ref}_vs_{other}": round(scale_db * (base["log_lik"][ref] - base["log_lik"][other]), 2)
            for other in hyps[1:]
        }
        study_woe_db = {
            sid: {
                f"{ref}_vs_{other}": round(scale_db * (s_vec[ref] - s_vec[other]), 2)
                for other in hyps[1:]
            }
            for sid, s_vec in base["study_ll"].items()
        }
        alpha_sens = {}
        for a in alphas:
            res_a = _evaluate_unit(cfg, verified, unit, cfg.bayesian.prior, a)
            alpha_sens[str(a)] = res_a["probs"]

        prior_sens = {}
        if len(hyps) >= 2:
            rest = (1.0 - skeptic_prior_weight) / (len(hyps) - 1)
            for favored in hyps:
                skewed = {h: (skeptic_prior_weight if h == favored else rest) for h in hyps}
                res_p = _evaluate_unit(cfg, verified, unit, skewed, 1.0)
                prior_sens[f"prior_favoring_{favored}"] = res_p["probs"]

        leaders = {
            max(probs.items(), key=lambda kv: kv[1])[0]
            for probs in list(alpha_sens.values()) + list(prior_sens.values())
        }
        diagnostics[unit] = {
            "net_woe_db": net_woe_db,
            "study_woe_db": study_woe_db,
            "alpha_sensitivity": alpha_sens,
            "prior_sensitivity": prior_sens,
            "top_hypothesis_stable": len(leaders) == 1,
        }
    return diagnostics
