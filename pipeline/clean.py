"""clean.py — Generische, themenunabhaengige Regelbereinigung (verify-rules).

Ersetzt projektspezifische Scratch-Bereinigungsskripte durch einen
deterministischen, vollstaendig config-gesteuerten Pipeline-Schritt:
  1. Filter auf cfg.target_case_units und cfg.target_phases
  2. Ausschluss konfigurierter/uebergebener source_id-Praefixe
  3. Exakte Zitat-Deduplizierung innerhalb (source_key, case_unit, normalize_quote[:160])
  4. Optionale generische regex_exclusion_rules aus cfg.qa_settings
  5. Optionale Cross-Study-Echo-Deduplizierung (echo_dedup_threshold > 0)
  6. Setzt verified_by_human=True NUR bei explizitem mark_verified=True
"""
from __future__ import annotations

import collections
import json
import math
import re
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from pipeline.config_loader import PipelineConfig, analysis_fingerprint
from pipeline.embeddings import (
    DEFAULT_EMBED_PROVIDER,
    EmbedFn,
    embed_texts,
    l2_normalize,
)
from pipeline.models import CaseExtractionBatch, ProcessEvidence
from pipeline.qa_checks import atomic_write_text
from pipeline.text_utils import normalize_quote


class _UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _load_raw_json(path: Path) -> dict:
    raw_bytes = path.read_bytes()
    for enc in ("utf-8-sig", "utf-8", "utf-16"):
        try:
            obj = json.loads(raw_bytes.decode(enc))
            if isinstance(obj, dict):
                return obj
            if isinstance(obj, list):
                return {"evidences": obj}
        except (UnicodeDecodeError, json.JSONDecodeError):
            continue
    raise ValueError(f"JSON konnte nicht gelesen werden: {path}")


def _rule_matches(rule: dict, ev: dict) -> bool:
    for field in ("case_unit", "phase", "source_node", "target_node", "test_type", "mechanism_direction"):
        expected = rule.get(field)
        if expected is not None and str(ev.get(field, "")) != str(expected):
            return False
    quote = str(ev.get("evidence_quote") or "")
    match_pat = rule.get("match_regex")
    if not match_pat or not re.search(match_pat, quote, flags=re.IGNORECASE):
        return False
    unless_pat = rule.get("unless_regex")
    if unless_pat and re.search(unless_pat, quote, flags=re.IGNORECASE):
        return False
    return True


def _likelihood_span(cfg: PipelineConfig, ev: dict) -> float:
    if cfg.bayesian is None:
        return 0.0
    lk = f"{ev.get('test_type')}|{ev.get('mechanism_direction')}"
    lmap = cfg.bayesian.likelihoods.get(lk)
    if not lmap:
        return 0.0
    vals = [v for v in lmap.values() if v > 0]
    if len(vals) < 2:
        return 0.0
    return max(math.log(v) for v in vals) - min(math.log(v) for v in vals)


def verify_and_clean_evidences(
    cfg: PipelineConfig,
    input_path: str | Path,
    output_path: str | Path,
    exclude_source_prefixes: Sequence[str] = (),
    mark_verified: bool = False,
    echo_dedup_threshold: float = 0.0,
    embed_provider: str = DEFAULT_EMBED_PROVIDER,
    embed_model: Optional[str] = None,
    embed_url: Optional[str] = None,
    embed_fn: Optional[EmbedFn] = None,
) -> dict:
    """Bereinigt Evidenzkandidaten deterministisch nach Config-Regeln und schreibt UTF-8-JSON."""
    if not math.isfinite(echo_dedup_threshold) or not 0.0 <= echo_dedup_threshold <= 1.0:
        raise ValueError("echo_dedup_threshold muss zwischen 0.0 und 1.0 liegen.")

    in_file = Path(input_path)
    out_file = Path(output_path)
    log_file = out_file.with_name(f"{out_file.stem}_verification_log.json")
    removed_md_file = out_file.with_name(f"{out_file.stem}_removed_report.md")

    raw = _load_raw_json(in_file)
    raw_evs = raw.get("evidences", [])
    src_prov = raw.get("provenance") if isinstance(raw.get("provenance"), dict) else {}

    cfg_prefixes = list(cfg.qa_settings.get("exclude_source_prefixes", []))
    drop_prefixes = sorted({p for p in (cfg_prefixes + list(exclude_source_prefixes)) if p})
    regex_rules = list(cfg.qa_settings.get("regex_exclusion_rules", []))
    target_units = set(cfg.target_case_units)
    target_phases = set(cfg.target_phases)

    removed: collections.Counter = collections.Counter()
    removed_items: list[dict] = []
    examples: dict[str, str] = {}
    seen_quotes: dict[tuple[str, str, str], tuple[str, str]] = {}
    kept_dicts: list[dict] = []

    def _record_removed(ev_d: dict, reason: str, detail: str = "") -> None:
        removed[reason] += 1
        removed_items.append({
            "evidence_id": str(ev_d.get("evidence_id") or ""),
            "source_id": str(ev_d.get("source_id") or ""),
            "case_unit": str(ev_d.get("case_unit") or ""),
            "phase": str(ev_d.get("phase") or ""),
            "source_node": str(ev_d.get("source_node") or ""),
            "target_node": str(ev_d.get("target_node") or ""),
            "mechanism_direction": str(ev_d.get("mechanism_direction") or ""),
            "test_type": str(ev_d.get("test_type") or ""),
            "reason": reason,
            "detail": detail,
            "quote": str(ev_d.get("evidence_quote") or "").replace("\n", " ").strip()[:280],
            "ambiguity_note": str(ev_d.get("ambiguity_note") or "").replace("\n", " ").strip()[:300],
        })

    for ev in raw_evs:
        ev_d = dict(ev)
        if "case_unit" not in ev_d and "region" in ev_d:
            ev_d["case_unit"] = ev_d.pop("region")
        sid = str(ev_d.get("source_id") or "").strip()
        cit_prefix = str(ev_d.get("source_citation") or "").split(",", 1)[0].strip()
        s_key = sid or cit_prefix or str(ev_d.get("evidence_id") or "")
        unit = str(ev_d.get("case_unit") or "")
        phase = str(ev_d.get("phase") or "")
        quote = str(ev_d.get("evidence_quote") or "")

        if unit not in target_units:
            _record_removed(ev_d, "outside_target_unit", f"unit={unit}")
            continue
        if phase not in target_phases:
            _record_removed(ev_d, "outside_target_phase", f"phase={phase}")
            continue
        matched_pref = next((pref for pref in drop_prefixes if s_key.startswith(pref)), None)
        if matched_pref is not None:
            _record_removed(ev_d, "excluded_source_prefix", f"prefix={matched_pref}")
            examples.setdefault("excluded_source_prefix", s_key)
            continue

        nq = normalize_quote(quote)[:160]
        qkey = (s_key[:10], unit, nq)
        if nq and qkey in seen_quotes:
            kept_sid, kept_eid = seen_quotes[qkey]
            _record_removed(ev_d, "within_source_dup_quote", f"kept={kept_sid}:{kept_eid}")
            continue
        if nq:
            seen_quotes[qkey] = (sid, str(ev_d.get("evidence_id") or ""))

        rule_hit = None
        for r in regex_rules:
            if isinstance(r, dict) and _rule_matches(r, ev_d):
                rule_hit = str(r.get("name") or "regex_exclusion")
                break
        if rule_hit is not None:
            _record_removed(ev_d, f"rule:{rule_hit}", f"regex_rule={rule_hit}")
            examples.setdefault(f"rule:{rule_hit}", quote[:140])
            continue

        kept_dicts.append(ev_d)

    # Optionale Cross-Study-Echo-Deduplizierung (innerhalb derselben case_unit)
    echo_clusters_collapsed = 0
    if echo_dedup_threshold > 0.0 and len(kept_dicts) >= 2:
        q_texts = [str(e.get("evidence_quote") or "") for e in kept_dicts]
        if embed_fn is not None:
            E = l2_normalize(np.asarray(embed_fn(q_texts), dtype=np.float32))
        else:
            E = embed_texts(
                q_texts,
                provider=embed_provider,
                model=embed_model,
                url=embed_url,
            )
        n = len(kept_dicts)
        uf = _UnionFind(n)
        sims = E @ E.T
        np.fill_diagonal(sims, -1.0)
        iu, ju = np.triu_indices(n, k=1)
        pair_sims = sims[iu, ju]
        mask = pair_sims >= echo_dedup_threshold
        for a, b in zip(iu[mask].tolist(), ju[mask].tolist()):
            ea, eb = kept_dicts[a], kept_dicts[b]
            sa = str(ea.get("source_id") or "").strip()
            sb = str(eb.get("source_id") or "").strip()
            if sa == sb:
                continue
            if str(ea.get("case_unit") or "") != str(eb.get("case_unit") or ""):
                continue
            uf.union(a, b)

        groups: dict[int, list[int]] = collections.defaultdict(list)
        for i in range(n):
            groups[uf.find(i)].append(i)
        new_kept: list[dict] = []
        for root in sorted(groups):
            member_idxs = groups[root]
            if len(member_idxs) == 1:
                new_kept.append(kept_dicts[member_idxs[0]])
                continue
            echo_clusters_collapsed += 1
            member_idxs.sort(
                key=lambda i: (
                    -round(_likelihood_span(cfg, kept_dicts[i]), 8),
                    str(kept_dicts[i].get("source_id") or ""),
                    str(kept_dicts[i].get("evidence_id") or ""),
                )
            )
            rep_idx = member_idxs[0]
            rep_d = kept_dicts[rep_idx]
            new_kept.append(rep_d)
            for drop_idx in member_idxs[1:]:
                drop_d = kept_dicts[drop_idx]
                cos_val = float(sims[rep_idx, drop_idx])
                _record_removed(
                    drop_d,
                    "cross_study_echo_dup",
                    f"kept={rep_d.get('source_id')}:{rep_d.get('evidence_id')} (cos={cos_val:.4f})",
                )
            examples.setdefault(
                "cross_study_echo_dup",
                f"{rep_d.get('source_id')} vs. {kept_dicts[member_idxs[1]].get('source_id')}",
            )
        kept_dicts = new_kept

    # Schema-Validierung + expliziter verified_by_human-Riegel
    validated: list[ProcessEvidence] = []
    for ev_d in kept_dicts:
        if mark_verified:
            ev_d["verified_by_human"] = True
        else:
            ev_d["verified_by_human"] = bool(ev_d.get("verified_by_human", False))
        # Kompatibilitaet mit altem Schema-Feld vor Validation
        legacy_gov = ev_d.pop("is_governance_not_violence", None)
        if legacy_gov is not None:
            ev_d.setdefault("rule_flags", {}).setdefault("governance_not_violence", legacy_gov)
            ev_d.setdefault("rule_flag_checked", legacy_gov)
        validated.append(ProcessEvidence.model_validate(ev_d).validate_against_config(cfg))

    summary = {
        "input_count": len(raw_evs),
        "kept_count": len(validated),
        "removed": dict(removed),
        "dropped_prefixes": drop_prefixes,
        "echo_dedup_threshold": echo_dedup_threshold,
        "echo_clusters_collapsed": echo_clusters_collapsed,
        "marked_verified": mark_verified,
        "examples": examples,
    }
    full_log = {
        **summary,
        "removed_items": removed_items,
    }
    provenance = {
        "analysis_mode": cfg.analysis_mode,
        "analysis_sha256": analysis_fingerprint(cfg),
        "sources": src_prov.get("sources", []),
        "legacy_inputs": bool(src_prov.get("legacy_inputs", False)),
        "verification_summary": summary,
    }
    batch = CaseExtractionBatch(
        source_document=f"{in_file.stem}_verified",
        evidences=validated,
        provenance=provenance,
    )
    out_file.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_text(out_file, batch.model_dump_json(indent=2) + "\n")
    atomic_write_text(log_file, json.dumps(full_log, ensure_ascii=False, indent=2) + "\n")

    # Menschenlesbarer False-Positive-Pruefbericht aller Ausschluesse
    md_lines = [
        f"# XAI-Ausschlussprotokoll (`verify-rules` · `{in_file.stem}` → `{out_file.stem}`)",
        "",
        f"- **Eingang:** `{len(raw_evs)}` | **Behalten:** **`{len(validated)}`** | **Ausgeschlossen:** `{len(removed_items)}`",
        f"- **Echo-Schwelle:** `{echo_dedup_threshold}` (kollabierte Cluster: `{echo_clusters_collapsed}`)",
        "",
        "## 1. Übersicht nach Ausschlussgrund",
        "",
        "| Grund | Anzahl |",
        "|---|---:|",
    ]
    for r_key, r_cnt in sorted(removed.items(), key=lambda kv: -kv[1]):
        md_lines.append(f"| `{r_key}` | {r_cnt} |")
    if not removed:
        md_lines.append("| *(keine Ausschlüsse)* | 0 |")

    critical = [it for it in removed_items if it["reason"] != "outside_target_unit"]
    md_lines += ["", f"## 2. Detailprüfung aller Ausschlüsse außerhalb `outside_target_unit` ({len(critical)} Fälle)", ""]
    if not critical:
        md_lines.append("*Keine Regel-, Phasen-, Präfix-, Dubletten- oder Echo-Ausschlüsse.*")
    else:
        for it in critical:
            md_lines.append(
                f"- **`{it['reason']}`** · `{it['evidence_id']}` · `{it['source_id']}` "
                f"(`{it['case_unit']}`, `{it['phase']}`, `{it['source_node']} -> {it['target_node']}`, "
                f"`{it['test_type']}` / `{it['mechanism_direction']}`)"
                + (f" — *{it['detail']}*" if it["detail"] else "")
            )
            md_lines.append(f"  > „{it['quote']}“")

    outside_units = collections.Counter(
        it["case_unit"] for it in removed_items if it["reason"] == "outside_target_unit"
    )
    if outside_units:
        md_lines += ["", "## 3. Aufschlüsselung `outside_target_unit`", ""]
        for u_name, u_cnt in outside_units.most_common():
            md_lines.append(f"- `{u_name}`: `{u_cnt}`")

    atomic_write_text(removed_md_file, "\n".join(md_lines) + "\n")

    return {
        **summary,
        "output_path": str(out_file),
        "log_path": str(log_file),
        "removed_report_path": str(removed_md_file),
    }
