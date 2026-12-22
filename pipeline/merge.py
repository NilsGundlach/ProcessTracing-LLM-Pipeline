"""Generische Konsolidierung und Multi-Coder-Zusammenführung von Evidenzkandidaten."""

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
    embed_texts,
    l2_normalize,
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
        import numpy as np

        quote_texts = [ev.evidence_quote or "" for _, ev in loaded]
        if embed_fn is not None:
            emb_matrix = l2_normalize(np.asarray(embed_fn(quote_texts), dtype=np.float32))
        else:
            emb_matrix = embed_texts(
                quote_texts,
                provider=embed_provider,
                model=embed_model,
                url=embed_url,
            )

    clusters: List[List[Tuple[str, ProcessEvidence]]] = []
    cluster_rep_indices: List[int] = []
    clusters_by_src: dict[str, List[int]] = {}
    deduped_within_coder = 0
    embed_rescued_matches = 0

    for cur_idx, (label, ev) in enumerate(loaded):
        src_key = _canonical_source_key(ev)
        matched_cluster = None
        for c_pos in clusters_by_src.get(src_key, ()):
            cluster = clusters[c_pos]
            _, rep_ev = cluster[0]
            lex_match = _quotes_match(rep_ev.evidence_quote, ev.evidence_quote, quote_similarity)
            if lex_match:
                matched_cluster = cluster
                break
            if emb_matrix is not None:
                rep_idx = cluster_rep_indices[c_pos]
                if float(emb_matrix[rep_idx] @ emb_matrix[cur_idx]) >= embed_threshold:
                    matched_cluster = cluster
                    embed_rescued_matches += 1
                    break
        if matched_cluster is None:
            clusters.append([(label, ev)])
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

    merged_entries: List[Tuple[str, str, ProcessEvidence, str]] = []
    consensus_count = 0
    conflict_count = 0
    single_coder_count = 0
    filtered_by_quorum = 0
    dropped_clusters: List[Tuple[str, ProcessEvidence]] = []

    for idx, cluster in enumerate(clusters, start=1):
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
            _, rep = max(cluster, key=lambda item: len(item[1].evidence_quote))
            merged_ev = rep.model_copy(
                update={
                    "evidence_id": f"MRG-{idx:04d}",
                    "ambiguity_note": _with_note(rep.ambiguity_note, f"[Konsens: {coder_str}]"),
                    "verified_by_human": all(ev.verified_by_human for _, ev in cluster),
                }
            )
            merged_entries.append(("Konsens", coder_str, merged_ev, ""))
        elif len(coders) > 1 and len(sigs) > 1:
            diff_fields = []
            for fld in ("case_unit", "phase", "source_node", "target_node", "test_type", "mechanism_direction"):
                vals = {lbl: getattr(ev, fld) for lbl, ev in cluster}
                if len(set(vals.values())) > 1:
                    diff_fields.append(f"{fld}: " + " vs. ".join(f"{k}={v}" for k, v in vals.items()))
            conflict_desc = "; ".join(diff_fields)
            if conflict_policy == "majority":
                sig_coders: dict[tuple, set[str]] = {}
                sig_items: dict[tuple, list[tuple[str, ProcessEvidence]]] = {}
                for lbl, ev in cluster:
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
                    key=lambda s: (len(sig_coders[s]), len(sig_items[s])),
                )
                win_count = len(sig_coders[win_sig])
                _, rep = max(sig_items[win_sig], key=lambda item: len(item[1].evidence_quote))
                conflict_count += 1
                merged_ev = rep.model_copy(
                    update={
                        "evidence_id": f"MRG-{idx:04d}",
                        "ambiguity_note": _with_note(
                            rep.ambiguity_note,
                            f"[Mehrheitskonsolidierung {win_count}/{len(coders)} ({coder_str}): {conflict_desc}]",
                        ),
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
        "min_coders": min_coders,
        "conflict_policy": conflict_policy,
        "output_path": str(out_file),
        "review_path": str(review_file),
    }
    _write_merged_review(review_file, merged_entries, stats, cfg)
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
