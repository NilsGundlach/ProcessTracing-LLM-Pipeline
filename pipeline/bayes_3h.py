"""Themenunabhängiges Multi-Hypothesen-Bayesian-Process-Tracing auf Basis von PipelineConfig."""

import collections
import math
from typing import Dict, Iterable

from pipeline.config_loader import PipelineConfig
from pipeline.constants import DEFAULT_MAX_PER_STUDY
from pipeline.helpers import (
    infer_outcome_nodes,
    is_contra,
    is_non_directional,
    source_key,
    tally_majority_votes,
    test_type_mean_spreads,
)
from pipeline.models import ProcessEvidence
from pipeline.text_utils import normalize_quote


def _evaluate_unit(
    cfg: PipelineConfig,
    verified: list[ProcessEvidence],
    unit: str,
    prior: Dict[str, float],
    conservatism: float,
    coverage: set[tuple[str, str]] | None = None,
    gamma_override: float | None = None,
) -> dict:
    if cfg.analysis_mode != "bayesian" or cfg.bayesian is None:
        raise ValueError("Bayesianisches Updating ist für diese Config nicht aktiviert.")
    b_cfg = cfg.bayesian
    hyps = b_cfg.hypotheses
    gamma = b_cfg.gamma_within_study if gamma_override is None else gamma_override
    deduped = {}

    for e in verified:
        if e.case_unit != unit or e.phase not in cfg.target_phases:
            continue
        study_id = source_key(e)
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
        if span <= 1e-12:
            continue
        if key not in deduped or span > deduped[key]["span"]:
            deduped[key] = {
                "study_id": study_id,
                "phase": e.phase,
                "test_type": e.test_type,
                "source_node": e.source_node,
                "target_node": e.target_node,
                "ll_vec": ll_vec,
                "span": span,
            }

    by_study = collections.defaultdict(list)
    for item in deduped.values():
        by_study[item["study_id"]].append(item)

    log_lik = {h: 0.0 for h in hyps}
    study_ll = {}
    for study_id, items in sorted(by_study.items()):
        items_sorted = sorted(
            items,
            key=lambda item: (
                -item["span"],
                item["phase"],
                item["test_type"],
                item["source_node"],
                item["target_node"],
                tuple(sorted(item["ll_vec"].items())),
            ),
        )
        study_vec = study_ll.setdefault(study_id, {h: 0.0 for h in hyps})
        rank = 0
        index = 0
        while index < len(items_sorted):
            tied = [items_sorted[index]]
            next_index = index + 1
            while next_index < len(items_sorted) and math.isclose(
                items_sorted[next_index]["span"],
                items_sorted[index]["span"],
                rel_tol=1e-12,
                abs_tol=1e-12,
            ):
                tied.append(items_sorted[next_index])
                next_index += 1
            mean_weight = conservatism * sum(
                gamma ** position for position in range(rank, rank + len(tied))
            ) / len(tied)
            for item in tied:
                for h in hyps:
                    delta = mean_weight * item["ll_vec"][h]
                    study_vec[h] += delta
                    log_lik[h] += delta
            rank += len(tied)
            index = next_index

    absence_flags = []
    absence_not_assessed = []
    unit_evidences = [
        e for e in verified
        if e.case_unit == unit and e.phase in cfg.target_phases
    ]
    missing_coverage_phases = [
        phase for phase in cfg.target_phases
        if coverage is None or (unit, phase) not in coverage
    ]
    if b_cfg.absence_rules:
        if missing_coverage_phases:
            absence_not_assessed = [
                {"rule": rule.name, "missing_phases": missing_coverage_phases}
                for rule in b_cfg.absence_rules
            ]
        else:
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
        if missing_coverage_phases:
            absence_not_assessed = [
                {"rule": name, "missing_phases": missing_coverage_phases}
                for name in b_cfg.absence_penalties
            ]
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
        "absence_not_assessed": absence_not_assessed,
        "log_lik": log_lik,
        "study_ll": study_ll,
    }


def compute_multi_hypothesis_posteriors(
    cfg: PipelineConfig,
    evidences: Iterable[ProcessEvidence],
    conservatism: float = 1.0,
    coverage: set[tuple[str, str]] | None = None,
) -> Dict[str, dict]:
    """
    Berechnet normierte Posteriors mit fallübergreifend konsistentem Within-Study-Pooling,
    Faktor alpha und nur bei vollständig dokumentierter Quellenabdeckung mit Absence-Updates.
    """
    if cfg.analysis_mode != "bayesian" or cfg.bayesian is None:
        raise ValueError("Bayesianisches Updating ist für diese Config nicht aktiviert.")
    if not 0.0 < conservatism <= 1.0:
        raise ValueError("conservatism (alpha) muss in (0, 1] liegen")

    verified = [e for e in evidences if e.verified_by_human]
    results = {}
    for unit in cfg.target_case_units:
        res = _evaluate_unit(
            cfg,
            verified,
            unit,
            cfg.bayesian.prior,
            conservatism,
            coverage,
        )
        results[unit] = {
            "probs": res["probs"],
            "study_count": res["study_count"],
            "absence": res["absence"],
            "absence_not_assessed": res["absence_not_assessed"],
        }
    return results


def compute_sensitivity_and_woe(
    cfg: PipelineConfig,
    evidences: Iterable[ProcessEvidence],
    alphas: tuple[float, ...] = (1.0, 0.7, 0.5),
    skeptic_prior_weight: float = 0.60,
    coverage: set[tuple[str, str]] | None = None,
) -> Dict[str, dict]:
    """
    Berechnet Weight of Evidence (dB) sowie Alpha- und Prior-Sensitivitätsanalysen
    gemäß Fairfield & Charman (2022, Kap. 4 & 7).
    """
    if cfg.analysis_mode != "bayesian" or cfg.bayesian is None:
        raise ValueError("Bayesianische Sensitivitätsanalyse ist für diese Config nicht aktiviert.")
    verified = [e for e in evidences if e.verified_by_human]
    hyps = cfg.bayesian.hypotheses
    scale_db = 10.0 / math.log(10.0)
    diagnostics = {}

    for unit in cfg.target_case_units:
        base = _evaluate_unit(cfg, verified, unit, cfg.bayesian.prior, 1.0, coverage)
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
            res_a = _evaluate_unit(cfg, verified, unit, cfg.bayesian.prior, a, coverage)
            alpha_sens[str(a)] = res_a["probs"]

        gamma_sens = {}
        gamma_values = sorted({0.0, 0.25, 0.5, 0.75, 1.0, cfg.bayesian.gamma_within_study})
        for gamma in gamma_values:
            res_gamma = _evaluate_unit(
                cfg,
                verified,
                unit,
                cfg.bayesian.prior,
                1.0,
                coverage,
                gamma_override=gamma,
            )
            gamma_sens[str(gamma)] = res_gamma["probs"]

        prior_sens = {}
        if len(hyps) >= 2:
            rest = (1.0 - skeptic_prior_weight) / (len(hyps) - 1)
            for favored in hyps:
                skewed = {h: (skeptic_prior_weight if h == favored else rest) for h in hyps}
                res_p = _evaluate_unit(cfg, verified, unit, skewed, 1.0, coverage)
                prior_sens[f"prior_favoring_{favored}"] = res_p["probs"]

        leaders = {
            max(probs.items(), key=lambda kv: kv[1])[0]
            for probs in list(alpha_sens.values())
            + list(gamma_sens.values())
            + list(prior_sens.values())
        }
        diagnostics[unit] = {
            "net_woe_db": net_woe_db,
            "study_woe_db": study_woe_db,
            "alpha_sensitivity": alpha_sens,
            "gamma_sensitivity": gamma_sens,
            "prior_sensitivity": prior_sens,
            "top_hypothesis_stable": len(leaders) == 1,
            "absence_not_assessed": base["absence_not_assessed"],
        }
    return diagnostics


def compute_descriptive_summary(
    cfg: PipelineConfig,
    evidences: Iterable[ProcessEvidence],
) -> dict:
    """Fasst verifizierte Evidenz zusammen, ohne Hypothesen-Posteriors zu berechnen."""
    if cfg.analysis_mode != "descriptive":
        raise ValueError("Deskriptive Zusammenfassung erfordert analysis_mode='descriptive'.")

    all_evidences = list(evidences)
    verified = [
        evidence for evidence in all_evidences
        if evidence.verified_by_human
        and evidence.case_unit in cfg.target_case_units
        and evidence.phase in cfg.target_phases
    ]
    units = {}
    for unit in cfg.target_case_units:
        unit_evidences = [evidence for evidence in verified if evidence.case_unit == unit]
        phases = {}
        for phase in cfg.target_phases:
            phase_evidences = [evidence for evidence in unit_evidences if evidence.phase == phase]
            source_ids = {source_key(evidence) for evidence in phase_evidences}
            by_type_and_direction = collections.Counter(
                (evidence.test_type, evidence.mechanism_direction)
                for evidence in phase_evidences
            )
            phases[phase] = {
                "evidence_count": len(phase_evidences),
                "source_count": len(source_ids),
                "by_test_and_direction": {
                    f"{test_type}|{direction}": count
                    for (test_type, direction), count in sorted(by_type_and_direction.items())
                },
            }
        source_ids = {source_key(evidence) for evidence in unit_evidences}
        units[unit] = {
            "evidence_count": len(unit_evidences),
            "source_count": len(source_ids),
            "phases": phases,
        }

    return {
        "mode": "descriptive",
        "verified_evidence_count": len(verified),
        "unverified_evidence_count": len(all_evidences) - sum(
            evidence.verified_by_human for evidence in all_evidences
        ),
        "case_units": units,
    }


def compute_control_node_diagnostics(
    cfg: PipelineConfig,
    evidences: Iterable[ProcessEvidence],
) -> dict:
    """
    Diagnostiziert empirisch Rolle und Kookkurrenz konfigurierter control_nodes
    (kein Einfluss vs. Kontextvariable/Moderator vs. Mediator-Kandidat).
    """
    if not cfg.control_nodes:
        return {}

    verified = [
        e for e in evidences
        if e.verified_by_human
        and e.case_unit in cfg.target_case_units
        and e.phase in cfg.target_phases
    ]
    control_set = set(cfg.control_nodes)
    outcome_set = infer_outcome_nodes(cfg)

    diagnostics = {}
    for cnode in cfg.control_nodes:
        per_unit = {}
        active_units = []
        for unit in cfg.target_case_units:
            unit_evs = [e for e in verified if e.case_unit == unit]
            total_studies = len({source_key(e) for e in unit_evs})
            c_evs = [
                e for e in unit_evs
                if e.source_node == cnode or e.target_node == cnode
            ]
            c_sources = {source_key(e) for e in c_evs}
            cov_share = round(len(c_sources) / total_studies, 4) if total_studies else 0.0

            phases = {}
            for phase in cfg.target_phases:
                p_evs = [e for e in c_evs if e.phase == phase]
                phases[phase] = {
                    "evidence_count": len(p_evs),
                    "source_count": len({source_key(e) for e in p_evs}),
                }

            directions = collections.Counter(e.mechanism_direction for e in c_evs)
            incoming_edges = collections.Counter()
            outgoing_outcome_edges = collections.Counter()
            outgoing_bridge_edges = collections.Counter()

            for e in c_evs:
                edge_lbl = f"{e.source_node}->{e.target_node}"
                if e.target_node == cnode and e.source_node != cnode:
                    incoming_edges[edge_lbl] += 1
                elif e.source_node == cnode and e.target_node != cnode:
                    if e.target_node in outcome_set:
                        outgoing_outcome_edges[edge_lbl] += 1
                    else:
                        outgoing_bridge_edges[edge_lbl] += 1

            # Kookkurrenz mit Haupt-Evidenz auf (source_id, phase)-Ebene
            pairs_with_c = {(source_key(e), e.phase) for e in c_evs}
            main_evs = [
                e for e in unit_evs
                if e.source_node not in control_set
                and e.target_node not in control_set
                and not is_non_directional(e.mechanism_direction)
            ]
            pairs_by_dir = collections.defaultdict(set)
            all_main_pairs = set()
            for e in main_evs:
                pair = (source_key(e), e.phase)
                pairs_by_dir[e.mechanism_direction].add(pair)
                all_main_pairs.add(pair)

            co_with_any = len(pairs_with_c & all_main_pairs)
            co_rate = round(co_with_any / len(pairs_with_c), 4) if pairs_with_c else 0.0
            co_by_dir = {
                mdir: len(pairs_with_c & m_pairs)
                for mdir, m_pairs in sorted(pairs_by_dir.items())
            }

            inc_cnt = sum(incoming_edges.values())
            out_cnt = sum(outgoing_outcome_edges.values())
            br_cnt = sum(outgoing_bridge_edges.values())
            contra_cnt = sum(cnt for d_name, cnt in directions.items() if is_contra(d_name))
            support_cnt = sum(
                cnt for d_name, cnt in directions.items()
                if "stuetzt" in d_name.lower() or "support" in d_name.lower()
            )

            if len(c_evs) == 0 or (contra_cnt > support_cnt and len(c_evs) > 0) or (cov_share < 0.15 and len(c_evs) < 2):
                role = "no_clear_influence"
            elif inc_cnt > 0 and (br_cnt > 0 or out_cnt > 0):
                role = "mediator_candidate"
            elif br_cnt > 0:
                role = "bridge_moderator_candidate"
            else:
                role = "context_moderator_candidate"

            if len(c_evs) > 0:
                active_units.append(unit)

            per_unit[unit] = {
                "evidence_count": len(c_evs),
                "source_count": len(c_sources),
                "total_unit_studies": total_studies,
                "source_coverage_share": cov_share,
                "phases": phases,
                "directions": dict(sorted(directions.items())),
                "edge_roles": {
                    "incoming": dict(sorted(incoming_edges.items())),
                    "outgoing_outcome": dict(sorted(outgoing_outcome_edges.items())),
                    "outgoing_bridge": dict(sorted(outgoing_bridge_edges.items())),
                },
                "cooccurrence_with_main": {
                    "pairs_with_control": len(pairs_with_c),
                    "pairs_with_control_and_main": co_with_any,
                    "cooccurrence_rate_given_control": co_rate,
                    "by_main_direction": co_by_dir,
                },
                "role_assessment": role,
            }

        diagnostics[cnode] = {
            "case_units": per_unit,
            "cross_case_summary": {
                "active_units": active_units,
                "cross_case_presence_count": len(active_units),
            },
        }
    return diagnostics


def cap_evidences_per_study(
    evidences: Iterable[ProcessEvidence],
    max_per_study: int,
) -> list[ProcessEvidence]:
    """
    Begrenzt die Anzahl der Belege deterministisch und gleichmäßig verteilt pro
    (case_unit, source_id), damit umfangreiche Einzelstudien kleine Studien
    nicht unverhältnismäßig dominieren (vgl. Fairfield & Charman 2022, Kap. 3.6.3 & 7.2).
    """
    if max_per_study < 1:
        raise ValueError("max_per_study muss >= 1 sein")

    grouped: dict[tuple[str, str], list[ProcessEvidence]] = collections.defaultdict(list)
    for e in sorted(
        evidences,
        key=lambda x: (x.case_unit, source_key(x), x.phase, x.evidence_id),
    ):
        grouped[(e.case_unit, source_key(e))].append(e)

    capped: list[ProcessEvidence] = []
    for key in sorted(grouped):
        grp = grouped[key]
        if len(grp) <= max_per_study:
            capped.extend(grp)
        elif max_per_study == 1:
            capped.append(grp[0])
        else:
            step = (len(grp) - 1) / (max_per_study - 1)
            idxs = [round(i * step) for i in range(max_per_study)]
            capped.extend(grp[i] for i in idxs)
    return capped


def _weakest_test_type(cfg: PipelineConfig) -> str:
    """Bestimmt den diskriminierend schwächsten Testtyp aus bayesian.likelihoods."""
    means = test_type_mean_spreads(cfg)
    if not means:
        return "Hoop"
    return min(means, key=lambda t: (means[t], t))


def compute_robustness_matrix(
    cfg: PipelineConfig,
    evidences: Iterable[ProcessEvidence],
    conservatism: float = 0.7,
    max_per_study: int = DEFAULT_MAX_PER_STUDY,
    coverage: set[tuple[str, str]] | None = None,
) -> dict:
    """
    Berechnet domänenagnostische Robustheitsprüfungen gegen Testtyp-Inflation
    (z. B. Smoking_Gun-Überschuss) und Einzelstudien-Dominanz:
      - equal_test_type: alle Belege auf den schwächsten Testtyp (z. B. Hoop) gesetzt
      - capped_per_study: max. max_per_study Belege je (case_unit, source_id)
      - capped_equal_test_type: Kombination beider Prüfungen
      - one_vote_per_study: gleichgewichtete 1-Stimme-pro-Studie-Mehrheitsbilanz
    """
    ev_list = list(evidences)
    weakest = _weakest_test_type(cfg)
    eq_evs = [e.model_copy(update={"test_type": weakest}) for e in ev_list]
    cap_evs = cap_evidences_per_study(ev_list, max_per_study)
    cap_eq_evs = cap_evidences_per_study(eq_evs, max_per_study)

    verified = [
        e for e in ev_list
        if e.verified_by_human
        and e.case_unit in cfg.target_case_units
        and e.phase in cfg.target_phases
    ]
    one_vote: dict[str, dict] = {}
    by_phase_pooled: dict[str, dict] = {}
    for unit in cfg.target_case_units:
        by_study: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
        by_sp: dict[tuple[str, str], collections.Counter] = collections.defaultdict(collections.Counter)
        for e in verified:
            if e.case_unit != unit or is_non_directional(e.mechanism_direction):
                continue
            sid = source_key(e)
            by_study[sid][e.mechanism_direction] += 1
            by_sp[(sid, e.phase)][e.mechanism_direction] += 1
        one_vote[unit] = {
            "study_count": len(by_study),
            "votes": tally_majority_votes(by_study),
        }
        by_phase_pooled[unit] = {
            "study_phase_pairs": len(by_sp),
            "votes": tally_majority_votes(by_sp),
        }

    return {
        "parameters": {
            "conservatism": conservatism,
            "equalized_test_type": weakest,
            "max_per_study": max_per_study,
        },
        "equal_test_type": compute_multi_hypothesis_posteriors(
            cfg, eq_evs, conservatism=conservatism, coverage=coverage
        ),
        "capped_per_study": compute_multi_hypothesis_posteriors(
            cfg, cap_evs, conservatism=conservatism, coverage=coverage
        ),
        "capped_equal_test_type": compute_multi_hypothesis_posteriors(
            cfg, cap_eq_evs, conservatism=conservatism, coverage=coverage
        ),
        "one_vote_per_study": one_vote,
        "by_phase_pooled": by_phase_pooled,
    }
