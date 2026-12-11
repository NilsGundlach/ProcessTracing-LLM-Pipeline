from __future__ import annotations

import collections
import re
from typing import Iterable

from .config_loader import PipelineConfig
from .constants import (
    MAX_SOURCE_SHARE_THRESHOLD,
    MIN_DUP_QUOTE_LEN,
    MIN_GROUP_SIZE_FOR_WARNING,
    MODEL_FIT_NON_DIR_THRESHOLD,
    PHASE_SKEW_THRESHOLD,
    TEST_TYPE_INFLATION_RATIO,
)
from .helpers import is_non_directional, source_key, test_type_mean_spreads
from .models import ProcessEvidence

_FR_MARKERS = {"les", "des", "une", "dans", "pour", "avec", "est", "sont", "sur", "par", "qui", "pas", "aux"}
_EN_MARKERS = {"the", "and", "that", "with", "from", "were", "have", "this", "their", "which", "been", "into"}
_DE_MARKERS = {"der", "die", "das", "und", "mit", "von", "ist", "sind", "auf", "für", "nicht", "eine", "einem"}


def _detect_quote_language(quote: str) -> str:
    toks = set(re.findall(r"[a-zA-ZäöüÄÖÜßéèêàùçîïô]{3,}", (quote or "").lower()))
    scores = {
        "EN": len(toks & _EN_MARKERS),
        "FR": len(toks & _FR_MARKERS),
        "DE": len(toks & _DE_MARKERS),
    }
    best_lang, best_score = max(scores.items(), key=lambda x: x[1])
    if best_score == 0:
        return "OTHER"
    return best_lang


def _strongest_test_type(cfg: PipelineConfig) -> str | None:
    means = test_type_mean_spreads(cfg)
    if not means:
        return None
    return max(means, key=lambda t: (means[t], t))


def audit_corpus(cfg: PipelineConfig, evidences: Iterable[ProcessEvidence]) -> dict:
    """
    Domänenagnostisches Bias- und Qualitäts-Audit für verifizierte Evidenz-Korpora
    (Phasenschiefe, Einzelquellen-Konzentration, Testtyp-Inflation, quellenübergreifende
    Zitat-Dubletten, Sprach-Richtungs-Kreuztabelle).
    Vgl. Humphreys & Jacobs (2023, Kap. 9.4.2 & S. 47) sowie Fairfield & Charman (2022, Kap. 3.6.3 & 7.2).
    """
    verified = [
        e for e in evidences
        if e.verified_by_human
        and e.case_unit in cfg.target_case_units
        and e.phase in cfg.target_phases
    ]
    warnings: list[str] = []

    phase_skew: dict[str, dict] = {}
    source_concentration: dict[str, dict] = {}
    for unit in cfg.target_case_units:
        sub = [e for e in verified if e.case_unit == unit]
        n = len(sub)
        p_counts = collections.Counter(e.phase for e in sub)
        p_shares = {p: round(p_counts.get(p, 0) / n, 4) if n else 0.0 for p in cfg.target_phases}
        phase_skew[unit] = {
            "evidence_count": n,
            "by_phase": {p: p_counts.get(p, 0) for p in cfg.target_phases},
            "phase_shares": p_shares,
        }
        if n >= MIN_GROUP_SIZE_FOR_WARNING:
            for p, sh in p_shares.items():
                if sh > PHASE_SKEW_THRESHOLD:
                    warnings.append(
                        f"Phasenschiefe in '{unit}': {sh*100:.1f}% der Belege stammen aus Phase '{p}'."
                    )

        s_counts = collections.Counter(source_key(e) for e in sub)
        top3 = s_counts.most_common(3)
        max_share = round(top3[0][1] / n, 4) if (n and top3) else 0.0
        top3_share = round(sum(c for _, c in top3) / n, 4) if n else 0.0
        vals = sorted(s_counts.values())
        median_val = vals[len(vals) // 2] if vals else 0
        source_concentration[unit] = {
            "unique_sources": len(s_counts),
            "max_source_share": max_share,
            "top3_share": top3_share,
            "top3": [{"source_id": sid, "count": cnt} for sid, cnt in top3],
            "evidences_per_study": {
                "min": vals[0] if vals else 0,
                "median": median_val,
                "max": vals[-1] if vals else 0,
            },
        }
        if n >= MIN_GROUP_SIZE_FOR_WARNING and max_share > MAX_SOURCE_SHARE_THRESHOLD:
            warnings.append(
                f"Einzelquellen-Konzentration in '{unit}': '{top3[0][0]}' stellt "
                f"{max_share*100:.1f}% ({top3[0][1]}/{n}) aller Belege."
            )

    # Testtyp-Inflation zwischen nicht-ambivalenten Richtungen
    by_dir: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for e in verified:
        d = e.mechanism_direction
        if is_non_directional(d):
            continue
        by_dir[d][e.test_type] += 1

    strongest_tt = _strongest_test_type(cfg)
    test_type_dist: dict[str, dict] = {}
    strong_rates: dict[str, float] = {}
    for d, cnt in sorted(by_dir.items()):
        tot = sum(cnt.values())
        test_type_dist[d] = {"total": tot, "by_test_type": dict(sorted(cnt.items()))}
        if strongest_tt and tot >= MIN_GROUP_SIZE_FOR_WARNING:
            strong_rates[d] = cnt.get(strongest_tt, 0) / tot

    if strongest_tt and len(strong_rates) >= 2:
        max_d, max_r = max(strong_rates.items(), key=lambda x: x[1])
        min_d, min_r = min(strong_rates.items(), key=lambda x: x[1])
        if max_r > 0 and min_r == 0:
            warnings.append(
                f"Testtyp-Inflation ({strongest_tt}): '{max_d}'={max_r*100:.1f}% vs. '{min_d}'=0.0%."
            )
        elif min_r > 0 and (max_r / min_r) > TEST_TYPE_INFLATION_RATIO:
            warnings.append(
                f"Testtyp-Inflation ({strongest_tt}): '{max_d}'={max_r*100:.1f}% vs. "
                f"'{min_d}'={min_r*100:.1f}% (Faktor {max_r/min_r:.2f}x)."
            )

    # Quellenübergreifende exakte Zitat-Dubletten
    q_to_sids: dict[str, set[str]] = collections.defaultdict(set)
    for e in verified:
        norm_q = re.sub(r"\W+", " ", (e.evidence_quote or "").lower()).strip()[:120]
        if len(norm_q) > MIN_DUP_QUOTE_LEN:
            q_to_sids[norm_q].add(source_key(e))
    cross_dups = [
        {"sources": sorted(sids), "quote_prefix": q[:100]}
        for q, sids in sorted(q_to_sids.items())
        if len(sids) > 1
    ]
    if cross_dups:
        warnings.append(
            f"Quellenübergreifende Zitat-Dubletten erkannt: {len(cross_dups)} Stelle(n) in mehreren source_id."
        )

    # Sprach-Richtungs-Kreuztabelle (Confounding-Frühwarnung)
    lang_dir: dict[str, collections.Counter] = collections.defaultdict(collections.Counter)
    for e in verified:
        lg = _detect_quote_language(e.evidence_quote)
        lang_dir[lg][e.mechanism_direction] += 1

    # Absoluter Model-Fit-/Residual-Check je case_unit (Humphreys & Jacobs 2023, Kap. 16, PDF S. 389)
    model_fit_check: dict[str, dict] = {}
    for unit in cfg.target_case_units:
        sub = [e for e in verified if e.case_unit == unit]
        n = len(sub)
        non_dir = sum(1 for e in sub if is_non_directional(e.mechanism_direction))
        share = round(non_dir / n, 4) if n else 0.0
        model_fit_check[unit] = {
            "evidence_count": n,
            "non_directional_count": non_dir,
            "non_directional_share": share,
        }
        if n >= MIN_GROUP_SIZE_FOR_WARNING and share > MODEL_FIT_NON_DIR_THRESHOLD:
            warnings.append(
                f"Model-Fit-/Residual-Hinweis in '{unit}' (Humphreys & Jacobs 2023, Kap. 16): "
                f"{share*100:.1f}% ({non_dir}/{n}) der Belege sind ambivalent oder gegenläufig; "
                "prüfe, ob eine alternative Hypothese im Modellraum fehlt."
            )

    return {
        "verified_evidence_count": len(verified),
        "phase_skew": phase_skew,
        "source_concentration": source_concentration,
        "test_type_inflation": {
            "strongest_test_type": strongest_tt,
            "by_direction": test_type_dist,
        },
        "cross_source_duplicate_quotes": cross_dups,
        "language_direction_table": {
            lg: dict(sorted(cnt.items())) for lg, cnt in sorted(lang_dir.items())
        },
        "model_fit_check": model_fit_check,
        "warnings": warnings,
    }


def build_coverage_template(cfg: PipelineConfig, evidences: Iterable[ProcessEvidence]) -> dict:
    """
    Erzeugt ein vorbefülltes Coverage-Manifest-Gerüst (complete=False als Sicherheitsriegel),
    damit Suchabdeckung für Abwesenheitstests (evidence of absence, Fairfield & Charman 2022, S. 108)
    explizit durch Menschen geprüft und freigegeben werden kann.
    """
    reviewed_by_scope: dict[tuple[str, str], set[str]] = collections.defaultdict(set)
    for e in evidences:
        if e.case_unit in cfg.target_case_units and e.phase in cfg.target_phases:
            reviewed_by_scope[(e.case_unit, e.phase)].add(source_key(e))

    records = []
    missing_scopes = []
    for unit in cfg.target_case_units:
        for phase in cfg.target_phases:
            sids = sorted(reviewed_by_scope.get((unit, phase), set()))
            if not sids:
                missing_scopes.append({"case_unit": unit, "phase": phase})
                continue
            records.append(
                {
                    "case_unit": unit,
                    "phase": phase,
                    "reviewed_source_ids": sids,
                    "complete": False,
                }
            )
    payload = {
        "project_name": cfg.project_name,
        "records": records,
    }
    if missing_scopes:
        payload["unreviewed_scopes"] = missing_scopes
    return payload
