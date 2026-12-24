"""Generische Konsolidierung und Multi-Coder-Zusammenführung von Evidenzkandidaten."""

import hashlib
import json
import logging
import math
import random
import re
from difflib import SequenceMatcher
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

from pipeline.config_loader import PipelineConfig, analysis_fingerprint
from pipeline.constants import SPOT_CHECK_SEED
from pipeline.embeddings import (
    DEFAULT_EMBED_PROVIDER,
    EmbedFn,
    load_or_compute_embeddings,
)
from pipeline.helpers import is_non_directional
from pipeline.models import CaseExtractionBatch, ProcessEvidence
from pipeline.qa_checks import atomic_write_text, read_text_long


_LOGGER = logging.getLogger(__name__)


def load_evidences_compat(json_path: str | Path, cfg: PipelineConfig) -> List[ProcessEvidence]:
    """Lädt sowohl das generische Schema (case_unit) als auch Alt-Exporte (region)."""
    raw = json.loads(read_text_long(json_path))
    provenance = raw.get("provenance")
    if provenance is None:
        _LOGGER.warning(
            "Evidenzdatei %s enthält keine Provenienz; Aktualität der Analyseannahmen ist nicht prüfbar.",
            json_path,
        )
    elif not isinstance(provenance, dict):
        raise ValueError(f"Ungültige Provenienz in Evidenzdatei {json_path}.")
    elif provenance.get("analysis_sha256") and provenance["analysis_sha256"] != analysis_fingerprint(cfg):
        raise ValueError(
            f"Analyse-Fingerprint von {json_path} passt nicht zur aktuellen Config. "
            "Extraktion/Merge mit dieser Config erneut ausführen oder die Herkunft manuell prüfen."
        )
    elif not provenance.get("analysis_sha256") or provenance.get("legacy_inputs"):
        _LOGGER.warning(
            "Evidenzdatei %s enthält nicht vollständig prüfbare Provenienz.",
            json_path,
        )
    items = raw.get("evidences", [])
    out: List[ProcessEvidence] = []
    for item in items:
        mapped = dict(item)
        if "case_unit" not in mapped and "region" in mapped:
            mapped["case_unit"] = mapped.pop("region")
        legacy_governance_flag = mapped.pop("is_governance_not_violence", None)
        if legacy_governance_flag is not None:
            mapped.setdefault("rule_flags", {}).setdefault(
                "governance_not_violence", legacy_governance_flag
            )
            mapped.setdefault("rule_flag_checked", legacy_governance_flag)
        evidence = ProcessEvidence.model_validate(mapped)
        out.append(evidence.validate_against_config(cfg))
    return out


def _normalize_quote(text: str) -> str:
    return re.sub(r"\s+", " ", (text or "").strip().lower())


def _quote_tokens(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9äöüß]{3,}", (text or "").lower()))


def _quotes_match(quote_a: str, quote_b: str, threshold: float, token_overlap: float = 0.65) -> bool:
    norm_a = _normalize_quote(quote_a)
    norm_b = _normalize_quote(quote_b)
    if not norm_a or not norm_b:
        return False
    if norm_a == norm_b:
        return True
    if min(len(norm_a), len(norm_b)) >= 30 and (norm_a in norm_b or norm_b in norm_a):
        return True
    if SequenceMatcher(None, norm_a, norm_b).ratio() >= threshold:
        return True
    tok_a = _quote_tokens(norm_a)
    tok_b = _quote_tokens(norm_b)
    if min(len(tok_a), len(tok_b)) >= 5:
        overlap = len(tok_a & tok_b) / min(len(tok_a), len(tok_b))
        if overlap >= token_overlap:
            return True
    return False


def _canonical_source_key(ev: ProcessEvidence) -> str:
    sid = (ev.source_id or "").strip()
    if sid:
        return re.sub(r"\.(md|markdown|pdf|txt)$", "", sid, flags=re.IGNORECASE)
    citation = ev.source_citation.split(",", 1)[0].strip()
    return _normalize_quote(citation) or ev.evidence_id


def _with_note(existing: Optional[str], tag: str) -> str:
    base = (existing or "").strip()
    if not base:
        return tag
    if tag in base:
        return base
    return f"{tag} | {base}"


def _collect_xai_rationales(
    all_coders: List[str],
    cluster: List[Tuple[str, ProcessEvidence]],
    eligible_coders: set[str],
    is_consensus: bool = False,
) -> str:
    """Erstellt eine themenunabhängige, einzeilige XAI-Begründung je Modell.

    Reihenfolge: Konsens/Mehrheit -> Abweichung -> Nicht extrahiert.
    Erhält ausdrücklich auch Begründungen abweichender Minderheitsmodelle.
    """
    notes_by_coder: dict[str, list[str]] = {}
    present: set[str] = set()
    for lbl, ev in cluster:
        present.add(lbl)
        txt = " ".join((ev.ambiguity_note or "").split())
        if not txt:
            continue
        notes_by_coder.setdefault(lbl, [])
        if txt not in notes_by_coder[lbl]:
            notes_by_coder[lbl].append(txt)

    role_rank = {"Konsens": 0, "Mehrheit": 0, "Abweichung": 1, "Nicht extrahiert": 2}
    entries: list[tuple[int, str, str]] = []
    for c in sorted(set(all_coders) | present):
        if c not in present:
            role = "Nicht extrahiert"
            txt = "(Zitat von diesem Modell nicht extrahiert)"
        else:
            if is_consensus:
                role = "Konsens"
            elif c in eligible_coders:
                role = "Mehrheit"
            else:
                role = "Abweichung"
            txts = notes_by_coder.get(c, [])
            txt = " / ".join(txts) if txts else "(keine separate Textbegründung gespeichert)"
        entries.append((role_rank[role], c, f"{c} ({role}): {txt}"))

    entries.sort(key=lambda item: (item[0], item[1]))
    return " || ".join(item[2] for item in entries)


def _extract_clarification_reasons(
    status: str,
    ev: ProcessEvidence,
    cfg: PipelineConfig,
    conflict_summary: str = "",
) -> List[str]:
    reasons: List[str] = []
    if status == "Konflikt":
        reasons.append(conflict_summary or "Modell-Konflikt bei Testtyp oder Richtung")
    if is_non_directional(ev.mechanism_direction):
        reasons.append(f"Gegenbeleg/Ambivalenz ({ev.mechanism_direction}) fachlich prüfen")
    if cfg.target_case_units and ev.case_unit not in cfg.target_case_units:
        reasons.append(f"Kontext-/Fallback-Einheit '{ev.case_unit}' (außerhalb target_case_units)")
    if cfg.target_phases and ev.phase not in cfg.target_phases:
        reasons.append(f"Phase '{ev.phase}' außerhalb target_phases")
    raw_note = re.sub(r"^\[(Konflikt[^\]]*|Konsens[^\]]*|Einzelcodierung[^\]]*)\]\s*\|\s*", "", ev.ambiguity_note or "").strip()
    raw_note = re.sub(r"^\[(Konflikt[^\]]*|Konsens[^\]]*|Einzelcodierung[^\]]*)\]$", "", raw_note).strip()
    if raw_note:
        reasons.append(f"Hinweis: {raw_note[:160]}")
    return reasons


def _write_merged_review(
    review_path: Path,
    entries: List[Tuple[str, str, ProcessEvidence, str]],
    stats: dict,
    cfg: PipelineConfig,
) -> None:
    priority_order = {"Konflikt": 0, "Einzelcodierung": 1, "Konsens": 2}
    ordered = sorted(
        entries,
        key=lambda item: (
            priority_order.get(item[0], 9),
            item[2].case_unit,
            item[2].source_id or "",
            item[2].evidence_id,
        ),
    )
    clarify_rows = []
    routine_rows = []
    for status, coders, ev, conflict_summary in ordered:
        reasons = _extract_clarification_reasons(status, ev, cfg, conflict_summary)
        if reasons:
            clarify_rows.append((status, coders, ev, "; ".join(reasons)))
        else:
            routine_rows.append((status, coders, ev))

    lines = [
        "# Konsolidierte Evidenzkandidaten – Human Review",
        "",
        f"- Eingabekandidaten gesamt: {stats['total_input']}",
        f"- Konsolidierte Kandidaten: {stats['merged_count']}",
        f"- **Zu klärende Kandidaten (separat ausgewiesen): {len(clarify_rows)}**",
        f"- Konflikte (verschiedene Richtung/Testtyp): {stats['conflict_count']}",
        f"- Einzelcodierungen (nur ein Coder/Modell): {stats['single_coder_count']}",
        f"- Konsens-Belege (mehrere Coder/Modelle einig): {stats['consensus_count']}",
        f"- Verworfen wegen fehlender Regions-/Richtungsmehrheit (Tie): {stats.get('filtered_by_tie', 0)}",
        f"- Bereinigte Dubletten innerhalb desselben Coders: {stats['deduped_within_coder']}",
        "",
        "## Zu klärende Kandidaten (Action Required)",
        "",
    ]
    if clarify_rows:
        lines.extend([
            "| Status | Coder | ID | Fall | Phase | Kante | Test / Richtung | Problem / Klärungsgrund | Zitat |",
            "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
        ])
        for status, coders, ev, problem in clarify_rows:
            quote_short = ev.evidence_quote.replace("|", "/").replace("\n", " ")[:140]
            if len(ev.evidence_quote) > 140:
                quote_short += "..."
            problem_clean = problem.replace("|", "/").replace("\n", " ")
            lines.append(
                f"| {status} | {coders} | `{ev.evidence_id}` | {ev.case_unit} | {ev.phase} | "
                f"`{ev.source_node} -> {ev.target_node}` | {ev.test_type} / {ev.mechanism_direction} | "
                f"{problem_clean} | {quote_short} |"
            )
    else:
        lines.append("Keine offenen Klärungsfälle erkannt.")

    lines.extend([
        "",
        "## Unauffällige Kandidaten (Stichproben-Kontrolle)",
        "",
        "| Status | Coder | ID | Fall | Phase | Kante | Test / Richtung | Zitat |",
        "| --- | --- | --- | --- | --- | --- | --- | --- |",
    ])
    for status, coders, ev in routine_rows:
        quote_short = ev.evidence_quote.replace("|", "/").replace("\n", " ")[:180]
        if len(ev.evidence_quote) > 180:
            quote_short += "..."
        lines.append(
            f"| {status} | {coders} | `{ev.evidence_id}` | {ev.case_unit} | {ev.phase} | "
            f"`{ev.source_node} -> {ev.target_node}` | {ev.test_type} / {ev.mechanism_direction} | {quote_short} |"
        )
    atomic_write_text(review_path, "\n".join(lines) + "\n")


def merge_evidence_batches(
    cfg: PipelineConfig,
    labeled_inputs: Iterable[Tuple[str, str | Path]],
    output_path: str | Path,
    quote_similarity: float = 0.78,
    min_coders: int = 1,
    conflict_policy: str = "all",
    spot_check_dropped: int = 0,
    embed_merge: bool = False,
    embed_threshold: float = 0.88,
    embed_provider: str = DEFAULT_EMBED_PROVIDER,
    embed_model: Optional[str] = None,
    embed_url: Optional[str] = None,
    embed_fn: Optional[EmbedFn] = None,
) -> dict:
    """Führt mehrere Extraktions-JSONs (Quellen/Modelle) themenunabhängig zusammen."""
    if not math.isfinite(quote_similarity) or not 0.0 <= quote_similarity <= 1.0:
        raise ValueError("quote_similarity muss zwischen 0.0 und 1.0 liegen.")
    if not math.isfinite(embed_threshold) or not 0.0 <= embed_threshold <= 1.0:
        raise ValueError("embed_threshold muss zwischen 0.0 und 1.0 liegen.")
    if min_coders < 1:
        raise ValueError("min_coders muss mindestens 1 sein.")
    if conflict_policy not in {"all", "majority"}:
        raise ValueError("conflict_policy muss 'all' oder 'majority' sein.")

    out_file = Path(output_path)
    review_file = out_file.with_name(f"{out_file.stem}_review.md")
    protected_outputs = {out_file.resolve(), review_file.resolve()}
    inputs = list(labeled_inputs)
    all_coders = sorted({label for label, _ in inputs})
    for _, input_path in inputs:
        if Path(input_path).resolve() in protected_outputs:
            raise ValueError(
                f"Merge-Ausgabe oder Review-Datei darf keine Eingabedatei überschreiben: {input_path}"
            )
    out_file.parent.mkdir(parents=True, exist_ok=True)

    loaded: List[Tuple[str, ProcessEvidence]] = []
    legacy_inputs = False
    source_records = set()
    for label, path in inputs:
        raw = json.loads(read_text_long(path))
        provenance = raw.get("provenance")
        legacy_inputs = legacy_inputs or not (
            isinstance(provenance, dict) and provenance.get("analysis_sha256")
        )
        if isinstance(provenance, dict):
            if provenance.get("source_id") and provenance.get("source_sha256"):
                source_records.add((provenance["source_id"], provenance["source_sha256"]))
            for record in provenance.get("sources", []):
                if record.get("source_id") and record.get("source_sha256"):
                    source_records.add((record["source_id"], record["source_sha256"]))
        for ev in load_evidences_compat(path, cfg):
            loaded.append((label, ev))

    loaded.sort(
        key=lambda item: (
            _canonical_source_key(item[1]),
            _normalize_quote(item[1].evidence_quote),
            item[0],
            item[1].model_dump_json(),
        )
    )

    emb_matrix = None
    if embed_merge and loaded:
        quote_texts = [ev.evidence_quote or "" for _, ev in loaded]
        item_ids = [
            f"{i}:{hashlib.sha256(t.encode('utf-8')).hexdigest()[:16]}"
            for i, t in enumerate(quote_texts)
        ]
        cache_path = (
            out_file.with_name(f".{out_file.stem}_embed_cache.npz")
            if embed_fn is None
            else None
        )
        emb_matrix = load_or_compute_embeddings(
            quote_texts,
            item_ids,
            cache_path=cache_path,
            provider=embed_provider,
            model=embed_model,
            url=embed_url,
            embed_fn=embed_fn,
        )

    clusters: List[List[Tuple[str, ProcessEvidence]]] = []
    cluster_match_meta: List[dict] = []
    cluster_rep_indices: List[int] = []
    clusters_by_src: dict[str, List[int]] = {}
    deduped_within_coder = 0
    embed_rescued_matches = 0

    for cur_idx, (label, ev) in enumerate(loaded):
        src_key = _canonical_source_key(ev)
        matched_cluster = None
        matched_c_pos = None
        matched_via = None
        matched_sim = None
        for c_pos in clusters_by_src.get(src_key, ()):
            cluster = clusters[c_pos]
            _, rep_ev = cluster[0]
            lex_match = _quotes_match(rep_ev.evidence_quote, ev.evidence_quote, quote_similarity)
            if lex_match:
                matched_cluster = cluster
                matched_c_pos = c_pos
                matched_via = "lex"
                break
            if emb_matrix is not None:
                rep_idx = cluster_rep_indices[c_pos]
                sim_val = float(emb_matrix[rep_idx] @ emb_matrix[cur_idx])
                if sim_val >= embed_threshold:
                    matched_cluster = cluster
                    matched_c_pos = c_pos
                    matched_via = "embed"
                    matched_sim = sim_val
                    embed_rescued_matches += 1
                    break
        if matched_cluster is None:
            clusters.append([(label, ev)])
            cluster_match_meta.append({"lex_links": 0, "embed_links": 0, "min_embed_sim": None})
            cluster_rep_indices.append(cur_idx)
            clusters_by_src.setdefault(src_key, []).append(len(clusters) - 1)
            continue

        same_coder_exact = any(
            lbl == label
            and existing.case_unit == ev.case_unit
            and existing.phase == ev.phase
            and existing.source_node == ev.source_node
            and existing.target_node == ev.target_node
            and existing.test_type == ev.test_type
            and existing.mechanism_direction == ev.mechanism_direction
            for lbl, existing in matched_cluster
        )
        if same_coder_exact:
            deduped_within_coder += 1
            continue
        matched_cluster.append((label, ev))
        meta = cluster_match_meta[matched_c_pos]
        if matched_via == "lex":
            meta["lex_links"] += 1
        elif matched_via == "embed" and matched_sim is not None:
            meta["embed_links"] += 1
            if meta["min_embed_sim"] is None or matched_sim < meta["min_embed_sim"]:
                meta["min_embed_sim"] = matched_sim

    def _format_match_tag(meta: dict) -> str:
        lex_n = int(meta.get("lex_links", 0))
        emb_n = int(meta.get("embed_links", 0))
        min_s = meta.get("min_embed_sim")
        if emb_n == 0:
            return "Lex"
        if lex_n == 0 and min_s is not None:
            return f"Embed({min_s:.2f})"
        if min_s is not None:
            return f"Hybrid(Embed>={min_s:.2f})"
        return "Hybrid"

    merged_entries: List[Tuple[str, str, ProcessEvidence, str]] = []
    consensus_count = 0
    conflict_count = 0
    single_coder_count = 0
    filtered_by_quorum = 0
    filtered_by_tie = 0
    dropped_clusters: List[Tuple[str, ProcessEvidence]] = []
    dropped_tie_records: List[dict] = []
    target_units_set = set(cfg.target_case_units or [])
    target_phases_set = set(cfg.target_phases or [])
    tt_rank = {tt: i for i, tt in enumerate(cfg.test_types)}

    for idx, cluster in enumerate(clusters, start=1):
        match_tag = _format_match_tag(cluster_match_meta[idx - 1])
        coders = sorted({lbl for lbl, _ in cluster})
        if len(coders) < min_coders:
            filtered_by_quorum += 1
            rep_lbl, rep_ev = cluster[0]
            dropped_clusters.append((rep_lbl, rep_ev))
            continue
        coder_str = ", ".join(coders)
        sigs = {
            (
                ev.case_unit,
                ev.phase,
                ev.source_node,
                ev.target_node,
                ev.test_type,
                ev.mechanism_direction,
            )
            for _, ev in cluster
        }

        if len(coders) > 1 and len(sigs) == 1:
            consensus_count += 1
            rep_lbl, rep = max(
                cluster,
                key=lambda item: (
                    len(item[1].evidence_quote),
                    bool((item[1].ambiguity_note or "").strip()),
                ),
            )
            missing = [c for c in all_coders if c not in coders]
            miss_part = f" | Fehlend={','.join(missing)}" if missing else ""
            rationale = _collect_xai_rationales(
                all_coders, cluster, set(coders), is_consensus=True
            )
            merged_ev = rep.model_copy(
                update={
                    "evidence_id": f"MRG-{idx:04d}",
                    "ambiguity_note": _with_note(
                        rationale, f"[Konsens: {coder_str}{miss_part} | Match={match_tag} | Zitat={rep_lbl}]"
                    ),
                    "verified_by_human": all(ev.verified_by_human for _, ev in cluster),
                }
            )
            merged_entries.append(("Konsens", coder_str, merged_ev, ""))
        elif len(coders) > 1 and len(sigs) > 1:
            diff_fields = []
            for fld in ("case_unit", "phase", "source_node", "target_node", "test_type", "mechanism_direction"):
                vals_by_coder: dict[str, list[str]] = {}
                all_vals: set[str] = set()
                for lbl, ev in cluster:
                    v = str(getattr(ev, fld))
                    all_vals.add(v)
                    vals_by_coder.setdefault(lbl, [])
                    if v not in vals_by_coder[lbl]:
                        vals_by_coder[lbl].append(v)
                if len(all_vals) > 1:
                    diff_fields.append(
                        f"{fld}: "
                        + " vs. ".join(
                            f"{k}={'/'.join(vs)}" for k, vs in sorted(vals_by_coder.items())
                        )
                    )
            conflict_desc = "; ".join(diff_fields)
            if conflict_policy == "majority":
                pair_coders: dict[tuple[str, str], set[str]] = {}
                pair_items: dict[tuple[str, str], list[tuple[str, ProcessEvidence]]] = {}
                for lbl, ev in cluster:
                    pair = (ev.case_unit, ev.mechanism_direction)
                    pair_coders.setdefault(pair, set()).add(lbl)
                    pair_items.setdefault(pair, []).append((lbl, ev))
                top_pair_count = max(len(c) for c in pair_coders.values())
                top_pairs = [p for p, c in pair_coders.items() if len(c) == top_pair_count]
                if top_pair_count < min_coders or len(top_pairs) != 1:
                    filtered_by_tie += 1
                    rep_lbl, rep_ev = max(cluster, key=lambda item: len(item[1].evidence_quote))
                    dropped_clusters.append((rep_lbl, rep_ev))
                    distinct_units = sorted({ev.case_unit for _, ev in cluster})
                    distinct_dirs = sorted({ev.mechanism_direction for _, ev in cluster})
                    if len(top_pairs) == 1 and top_pair_count < min_coders:
                        tie_type = "sub_quorum_split"
                    elif len(distinct_units) > 1 and len(distinct_dirs) > 1:
                        tie_type = "both_conflict"
                    elif len(distinct_units) > 1:
                        tie_type = "unit_conflict"
                    else:
                        tie_type = "direction_conflict"
                    comp_pairs = [
                        {
                            "case_unit": pair[0],
                            "mechanism_direction": pair[1],
                            "coders": sorted(pair_coders[pair]),
                        }
                        for pair in sorted(pair_coders)
                    ]
                    dropped_tie_records.append({
                        "tie_id": f"TIE-{filtered_by_tie:04d}",
                        "source_id": rep_ev.source_id or "",
                        "source_citation": rep_ev.source_citation or "",
                        "quote": (rep_ev.evidence_quote or "").replace("\n", " ").strip(),
                        "match_type": match_tag,
                        "tie_type": tie_type,
                        "competing_pairs": comp_pairs,
                        "is_target_unit_involved": any(ev.case_unit in target_units_set for _, ev in cluster) if target_units_set else True,
                        "is_target_phase_involved": any(ev.phase in target_phases_set for _, ev in cluster) if target_phases_set else True,
                        "has_smoking_gun": any(ev.test_type == "Smoking_Gun" for _, ev in cluster),
                        "conflict_desc": conflict_desc,
                        "votes": [
                            {
                                "coder": lbl,
                                "case_unit": ev.case_unit,
                                "phase": ev.phase,
                                "edge": f"{ev.source_node} -> {ev.target_node}",
                                "test_type": ev.test_type,
                                "mechanism_direction": ev.mechanism_direction,
                                "ambiguity_note": (ev.ambiguity_note or "").strip(),
                                "quote": (ev.evidence_quote or "").replace("\n", " ").strip(),
                            }
                            for lbl, ev in sorted(cluster, key=lambda it: (it[0], it[1].case_unit, it[1].mechanism_direction))
                        ],
                    })
                    continue
                win_pair = top_pairs[0]
                eligible = pair_items[win_pair]

                sig_coders: dict[tuple, set[str]] = {}
                sig_items: dict[tuple, list[tuple[str, ProcessEvidence]]] = {}
                for lbl, ev in eligible:
                    sig = (
                        ev.case_unit,
                        ev.phase,
                        ev.source_node,
                        ev.target_node,
                        ev.test_type,
                        ev.mechanism_direction,
                    )
                    sig_coders.setdefault(sig, set()).add(lbl)
                    sig_items.setdefault(sig, []).append((lbl, ev))
                win_sig = max(
                    sorted(sig_coders),
                    key=lambda s: (
                        len(sig_coders[s]),
                        len(sig_items[s]),
                        -tt_rank.get(s[4], 99),
                        max(len(ev.evidence_quote) for _, ev in sig_items[s]),
                    ),
                )
                win_count = len(pair_coders[win_pair])
                rep_lbl, rep = max(
                    sig_items[win_sig],
                    key=lambda item: (
                        len(item[1].evidence_quote),
                        bool((item[1].ambiguity_note or "").strip()),
                    ),
                )
                missing = [c for c in all_coders if c not in coders]
                miss_part = f" | Fehlend={','.join(missing)}" if missing else ""
                rationale = _collect_xai_rationales(
                    all_coders, cluster, set(pair_coders[win_pair]), is_consensus=False
                )
                desc_part = f": {conflict_desc}" if conflict_desc else ""
                header = (
                    f"[Mehrheitskonsolidierung {win_count}/{len(coders)} "
                    f"({coder_str}){desc_part}{miss_part} | Match={match_tag} | Zitat={rep_lbl}]"
                )
                conflict_count += 1
                merged_ev = rep.model_copy(
                    update={
                        "evidence_id": f"MRG-{idx:04d}",
                        "ambiguity_note": _with_note(rationale, header),
                        "verified_by_human": False,
                    }
                )
                merged_entries.append(
                    ("Konflikt (Mehrheit)", coder_str, merged_ev, f"Mehrheitskonsolidierung {win_count}/{len(coders)} ({conflict_desc})")
                )
            else:
                for sub_idx, (lbl, ev) in enumerate(cluster, start=1):
                    conflict_count += 1
                    merged_ev = ev.model_copy(
                        update={
                            "evidence_id": f"MRG-{idx:04d}-{sub_idx}",
                            "ambiguity_note": _with_note(
                                ev.ambiguity_note,
                                f"[Konflikt ({coder_str}): {conflict_desc} | Coder={lbl}]",
                            ),
                            "verified_by_human": False,
                        }
                    )
                    merged_entries.append(("Konflikt", lbl, merged_ev, f"Modell-Konflikt ({conflict_desc})"))
        else:
            for sub_idx, (lbl, ev) in enumerate(cluster, start=1):
                single_coder_count += 1
                ev_id = f"MRG-{idx:04d}" if len(cluster) == 1 else f"MRG-{idx:04d}-{sub_idx}"
                merged_ev = ev.model_copy(
                    update={
                        "evidence_id": ev_id,
                        "ambiguity_note": _with_note(ev.ambiguity_note, f"[Einzelcodierung: {lbl}]"),
                    }
                )
                merged_entries.append(("Einzelcodierung", lbl, merged_ev, ""))

    merged_evidences = [ev for _, _, ev, _ in merged_entries]
    batch = CaseExtractionBatch(
        source_document=f"merged_{cfg.project_name}",
        evidences=merged_evidences,
        provenance={
            "analysis_mode": cfg.analysis_mode,
            "analysis_sha256": analysis_fingerprint(cfg),
            "legacy_inputs": legacy_inputs,
            "sources": [
                {"source_id": source_id, "source_sha256": source_sha256}
                for source_id, source_sha256 in sorted(source_records)
            ],
        },
    )
    atomic_write_text(out_file, batch.model_dump_json(indent=2) + "\n")

    stats = {
        "total_input": len(loaded),
        "merged_count": len(merged_evidences),
        "consensus_count": consensus_count,
        "conflict_count": conflict_count,
        "single_coder_count": single_coder_count,
        "deduped_within_coder": deduped_within_coder,
        "embed_merge": embed_merge,
        "embed_rescued_matches": embed_rescued_matches,
        "filtered_by_quorum": filtered_by_quorum,
        "filtered_by_tie": filtered_by_tie,
        "min_coders": min_coders,
        "conflict_policy": conflict_policy,
        "output_path": str(out_file),
        "review_path": str(review_file),
    }
    _write_merged_review(review_file, merged_entries, stats, cfg)
    if dropped_tie_records:
        tie_json_file = out_file.with_name(f"{out_file.stem}_dropped_ties.json")
        tie_md_file = out_file.with_name(f"{out_file.stem}_dropped_ties.md")
        by_type: dict[str, int] = {}
        by_dir_pair: dict[str, int] = {}
        target_unit_cnt = 0
        target_both_cnt = 0
        sg_cnt = 0
        h1_vs_h2_cnt = 0
        for rec in dropped_tie_records:
            by_type[rec["tie_type"]] = by_type.get(rec["tie_type"], 0) + 1
            if rec["is_target_unit_involved"]:
                target_unit_cnt += 1
            if rec["is_target_unit_involved"] and rec["is_target_phase_involved"]:
                target_both_cnt += 1
            if rec["has_smoking_gun"]:
                sg_cnt += 1
            dset = sorted({p["mechanism_direction"] for p in rec["competing_pairs"]})
            dp_key = " vs. ".join(dset)
            by_dir_pair[dp_key] = by_dir_pair.get(dp_key, 0) + 1
            if "stuetzt_H1" in dset and "stuetzt_H2" in dset:
                h1_vs_h2_cnt += 1

        tie_summary = {
            "total_dropped_ties": len(dropped_tie_records),
            "by_tie_type": dict(sorted(by_type.items())),
            "target_unit_involved": target_unit_cnt,
            "target_unit_and_phase_involved": target_both_cnt,
            "outside_target_units_only": len(dropped_tie_records) - target_unit_cnt,
            "has_smoking_gun": sg_cnt,
            "h1_vs_h2_direct_conflict": h1_vs_h2_cnt,
            "by_direction_pair": dict(sorted(by_dir_pair.items(), key=lambda kv: -kv[1])),
        }
        atomic_write_text(
            tie_json_file,
            json.dumps({"summary": tie_summary, "records": dropped_tie_records}, ensure_ascii=False, indent=2) + "\n",
        )
        t_lines = [
            f"# XAI-Bericht: Verworfene Tie-Konfliktfälle ({cfg.project_name} · `{out_file.stem}`)",
            "",
            f"- **Verworfene Ties gesamt:** **`{len(dropped_tie_records)}`** (symmetrisches Option-A-Quorum, `min_coders = {min_coders}`)",
            f"- **Mit Zielregion beteiligt:** `{target_unit_cnt}` (davon Zielregion **und** Zielphase: **`{target_both_cnt}`**; rein außerhalb Zielregionen: `{len(dropped_tie_records) - target_unit_cnt}`)",
            f"- **Direkte `H1 vs. H2`-Konflikte:** `{h1_vs_h2_cnt}` | **Mit `Smoking_Gun`-Stimme:** `{sg_cnt}`",
            "",
            "## 1. Verteilung nach Konflikttyp",
            "",
            "| Konflikttyp | Anzahl | Anteil |",
            "|---|---:|---:|",
        ]
        for k, v in sorted(by_type.items(), key=lambda kv: -kv[1]):
            t_lines.append(f"| `{k}` | {v} | {v / len(dropped_tie_records) * 100:.1f} % |")
        t_lines += [
            "",
            "## 2. Häufigste konkurrierende Richtungskombinationen",
            "",
            "| Richtungskombination | Anzahl | Anteil |",
            "|---|---:|---:|",
        ]
        for k, v in sorted(by_dir_pair.items(), key=lambda kv: -kv[1])[:12]:
            t_lines.append(f"| `{k}` | {v} | {v / len(dropped_tie_records) * 100:.1f} % |")

        t_lines += [
            "",
            "## 3. Priorisierte Stichprobe der kritischsten Zielregion-Konflikte (Top 25)",
            "",
        ]
        prio = sorted(
            dropped_tie_records,
            key=lambda r: (
                not (r["is_target_unit_involved"] and r["is_target_phase_involved"]),
                not r["has_smoking_gun"],
                not ("stuetzt_H1" in r["conflict_desc"] and "stuetzt_H2" in r["conflict_desc"]),
                r["tie_id"],
            ),
        )[:25]
        for r in prio:
            q_short = r["quote"][:240] + ("…" if len(r["quote"]) > 240 else "")
            t_lines.append(
                f"### `{r['tie_id']}` · `{r['source_id']}` (`{r['tie_type']}` · Match: `{r['match_type']}`)"
            )
            t_lines.append(f"> „{q_short}“")
            t_lines.append("")
            for v in r["votes"]:
                rat_short = (v["ambiguity_note"] or "").replace("\n", " ")[:220]
                t_lines.append(
                    f"- **`{v['coder']}`**: `{v['case_unit']}` | `{v['phase']}` | `{v['edge']}` | "
                    f"`{v['test_type']}` / `{v['mechanism_direction']}` — {rat_short or '*(keine Begründung)*'}"
                )
            t_lines.append("")
        atomic_write_text(tie_md_file, "\n".join(t_lines) + "\n")
        stats["dropped_ties_json_path"] = str(tie_json_file)
        stats["dropped_ties_md_path"] = str(tie_md_file)
    if spot_check_dropped > 0 and dropped_clusters:
        rng = random.Random(SPOT_CHECK_SEED)
        contra_pool = [x for x in dropped_clusters if is_non_directional(x[1].mechanism_direction)]
        other_pool = [x for x in dropped_clusters if x not in contra_pool]
        rng.shuffle(contra_pool)
        rng.shuffle(other_pool)
        sample = (contra_pool + other_pool)[:spot_check_dropped]
        sc_file = out_file.with_name(f"{out_file.stem}_dropped_spotcheck.md")
        sc_lines = [
            f"# Blind-/Recall-Stichprobe ausgefilterter Quorum-Kandidaten ({cfg.project_name})",
            "",
            f"> **Zweck:** Stichprobenkontrolle des Recall-Risikos (`min_coders = {min_coders}`, "
            f"`{filtered_by_quorum}` ausgefilterte Cluster; `{len(sample)}` gezogen, Gegenbelege priorisiert, Seed `{SPOT_CHECK_SEED}`).",
            "",
        ]
        for s_idx, (lbl, ev) in enumerate(sample, 1):
            q_clean = (ev.evidence_quote or "").replace("\n", " ").strip()
            sc_lines.append(
                f"## {s_idx}. `{ev.source_id or ev.source_citation}` ({ev.case_unit}, {ev.phase})\n"
                f"- **Coder:** `{lbl}` | **Kante:** `{ev.source_node} -> {ev.target_node}` | "
                f"**Test:** `{ev.test_type}` | **Richtung:** `{ev.mechanism_direction}`\n"
                f"- **Zitat:** {q_clean}\n"
            )
        atomic_write_text(sc_file, "\n".join(sc_lines) + "\n")
        stats["spot_check_path"] = str(sc_file)
        stats["spot_check_count"] = len(sample)
    return stats
