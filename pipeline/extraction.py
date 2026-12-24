"""Orchestrierung der Rohtext-Extraktion mit QA und Human-Review-Artefakten."""

import hashlib
import json
import logging
import re
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, Optional

from pipeline.backfill_rationales import has_valid_xai_rationale
from pipeline.chunking import chunk_markdown_text, inspect_markdown_cutoff, long_path
from pipeline.config_loader import PipelineConfig, analysis_fingerprint
from pipeline.helpers import source_key
from pipeline.llm_client import extract_with_retry
from pipeline.models import CaseExtractionBatch
from pipeline.qa_checks import (
    atomic_write_text,
    detect_secondary_citations,
    read_text_long,
    verify_quote_in_chunk,
)
from pipeline.source_reader import read_source_text
from pipeline.text_utils import normalize_quote


_LOGGER = logging.getLogger(__name__)
_PROMPT_VERSION = "policy-tracing-extract-v1"


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as source_file:
        for block in iter(lambda: source_file.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _dedup_key(evidence) -> tuple[str, ...]:
    source_id = source_key(evidence)
    return (
        source_id,
        normalize_quote(evidence.source_citation),
        evidence.case_unit,
        evidence.phase,
        evidence.source_node,
        evidence.target_node,
        evidence.test_type,
        evidence.mechanism_direction,
        normalize_quote(evidence.evidence_quote),
    )


def _provider_defaults(cfg: PipelineConfig, provider: str) -> Dict[str, object]:
    settings = cfg.provider_defaults.get(provider, {})
    if provider == "gemini" and not settings:
        settings = cfg.provider_defaults.get("gemini_lite", {})
    return settings if isinstance(settings, dict) else {}


def checkpoint_dir_for(output_file: Path) -> Path:
    """Kurzer Hash-Ordner bei langen Dateinamen (Windows MAX_PATH), sonst abwärtskompatibel."""
    stem = output_file.stem
    if len(stem) <= 32:
        return output_file.parent / f".{stem}_checkpoints"
    digest = hashlib.sha1(stem.encode("utf-8")).hexdigest()[:12]
    return output_file.parent / f".chk_{digest}"


def run_source_extraction(
    cfg: PipelineConfig,
    input_path: str | Path,
    output_path: str | Path,
    provider: str = "nvidia",
    model: Optional[str] = None,
    source_id: Optional[str] = None,
    delay_s: Optional[float] = None,
    quote_threshold: Optional[float] = None,
    resume: bool = False,
    keep_checkpoints: bool = False,
    dry_run: bool = False,
    write_review: bool = True,
) -> dict:
    """Extrahiert Kandidaten aus einer Markdown- oder PDF-Quelle."""
    input_file = Path(input_path).resolve()
    output_file = Path(output_path).resolve()
    review_file = output_file.with_name(f"{output_file.stem}_review.md")
    metadata_file = output_file.with_suffix(".meta.json")
    protected = {output_file, metadata_file}
    if write_review:
        protected.add(review_file)
    if input_file in protected:
        raise ValueError("Ausgabe, Review- oder Metadatendatei darf die Quelldatei nicht überschreiben.")
    if output_file.suffix.lower() != ".json":
        raise ValueError("Die Kandidatenausgabe muss eine .json-Datei sein.")
    p_cfg = cfg.provider_defaults.get(provider, {})
    if provider not in {"nvidia", "gemini", "mistral", "kiconnect", "openai_compatible"} and not (
        isinstance(p_cfg, dict) and p_cfg.get("base_url")
    ):
        raise ValueError(f"Nicht unterstützter Provider: {provider}")

    text, source_pages, pages_without_text = read_source_text(input_file)
    qa_settings = cfg.qa_settings
    pages_per_chunk = int(qa_settings.get("pages_per_chunk", 3))
    overlap_pages = int(qa_settings.get("overlap_pages", 1))
    max_chars = int(qa_settings.get("max_chars", 24000))
    overlap_chars = int(qa_settings.get("overlap_chars", min(1000, max_chars // 10)))
    min_chunk_chars = int(qa_settings.get("min_chunk_chars", 300))
    quote_threshold = (
        float(qa_settings.get("quote_word_overlap_threshold", 0.70))
        if quote_threshold is None
        else quote_threshold
    )
    if not 0.0 <= quote_threshold <= 1.0:
        raise ValueError("quote_threshold muss zwischen 0.0 und 1.0 liegen.")
    if min_chunk_chars < 1:
        raise ValueError("min_chunk_chars muss mindestens 1 sein.")

    bibliography_cutoff = inspect_markdown_cutoff(text)
    chunks, _, _ = chunk_markdown_text(
        text,
        pages_per_chunk=pages_per_chunk,
        overlap_pages=overlap_pages,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
    if not chunks:
        raise ValueError("Die Quelldatei enthält keinen verarbeitbaren Text.")

    short_chunks = [
        (start, end) for start, end, chunk in chunks if len(chunk.strip()) < min_chunk_chars
    ]
    processable_chunks = [
        (start, end, chunk)
        for start, end, chunk in chunks
        if len(chunk.strip()) >= min_chunk_chars
    ]
    if dry_run:
        return {
            "dry_run": True,
            "source_pages": source_pages,
            "chunk_count": len(chunks),
            "processable_chunks": len(processable_chunks),
            "short_chunks": len(short_chunks),
            "pages_without_text": pages_without_text,
            "bibliography_cutoff": bibliography_cutoff,
        }

    if not processable_chunks:
        raise ValueError(
            f"Alle {len(chunks)} Chunks sind kürzer als min_chunk_chars={min_chunk_chars}. "
            "Prüfen Sie die Quelle oder passen Sie qa_settings an."
        )

    source_hash = _sha256_file(input_file)
    resolved_source_id = source_id or re.sub(r"[^A-Za-z0-9_.-]+", "_", input_file.stem).strip("_")
    if not resolved_source_id:
        raise ValueError("Aus dem Dateinamen konnte keine source_id abgeleitet werden.")
    id_prefix = re.sub(r"[^A-Za-z0-9_-]+", "-", resolved_source_id).strip("-") or "SOURCE"

    provider_settings = _provider_defaults(cfg, provider)
    effective_model = model or provider_settings.get("model")
    if effective_model is None and provider == "gemini":
        effective_model = "gemini-3.5-flash-lite"
    elif effective_model is None and provider == "mistral":
        effective_model = "mistral-small-latest"
    elif effective_model is None and provider == "kiconnect":
        effective_model = "inferenz-mistral-small-4-119b"
    effective_model = str(effective_model or "")
    if not effective_model:
        raise ValueError(
            f"Für Provider '{provider}' müssen Sie ein Modell mit --model oder "
            f"provider_defaults.{provider}.model in der Config angeben."
        )
    if delay_s is None:
        delay_s = float(provider_settings.get("delay_s", 0.0))
    if delay_s < 0:
        raise ValueError("delay_s darf nicht negativ sein.")

    config_hash = hashlib.sha256(cfg.model_dump_json().encode("utf-8")).hexdigest()
    checkpoint_dir = checkpoint_dir_for(output_file)

    # Dokument-Level-Resume: bereits vollstaendig fertiggestellte Dokumente ohne Checkpoints ueberspringen
    if (
        resume
        and output_file.is_file()
        and metadata_file.is_file()
        and (keep_checkpoints or not checkpoint_dir.exists())
        and (not write_review or review_file.is_file())
    ):
        try:
            saved_doc_meta = json.loads(read_text_long(metadata_file))
            expected_doc_meta = {
                "provider": provider,
                "model": effective_model,
                "source_id": resolved_source_id,
                "source_sha256": source_hash,
                "config_sha256": config_hash,
                "analysis_sha256": analysis_fingerprint(cfg),
                "prompt_version": _PROMPT_VERSION,
            }
            if (
                all(saved_doc_meta.get(k) == v for k, v in expected_doc_meta.items())
                and int(saved_doc_meta.get("failed_chunks_count", 0)) == 0
            ):
                existing_batch = CaseExtractionBatch.model_validate_json(read_text_long(output_file))
                for existing_ev in existing_batch.evidences:
                    existing_ev.validate_against_config(cfg)
                return {
                    "dry_run": False,
                    "source_pages": source_pages,
                    "chunk_count": len(chunks),
                    "processable_chunks": len(processable_chunks),
                    "short_chunks": len(short_chunks),
                    "evidence_count": len(existing_batch.evidences),
                    "cached_chunks": len(processable_chunks),
                    "zero_evidence_chunks": [],
                    "failed_chunks": [],
                    "pages_without_text": pages_without_text,
                    "output_path": str(output_file),
                    "metadata_path": str(metadata_file),
                    "review_path": str(review_file) if write_review else None,
                }
        except (OSError, ValueError) as exc:
            _LOGGER.warning("Vorhandenes Ergebnis %s nicht wiederverwendbar; extrahiere neu: %s", output_file, exc)

    evidences = []
    seen = set()
    review_rows = []
    chunk_errors = []
    zero_evidence_chunks = []
    cached_chunks = 0
    keywords = qa_settings.get("corpus_author_keywords", [])
    citation_prefix = input_file.stem

    for chunk_number, (page_start, page_end, excerpt) in enumerate(processable_chunks, start=1):
        chunk_label = f"Originalseiten {page_start}-{page_end}" if source_pages else f"Chunk {page_start}"
        checkpoint = checkpoint_dir / f"chunk_{chunk_number:04d}.json"
        checkpoint_meta = checkpoint.with_suffix(".meta.json")
        expected_meta = {
            "provider": provider,
            "model": effective_model,
            "prompt_version": _PROMPT_VERSION,
            "source_id": resolved_source_id,
            "config_sha256": config_hash,
            "chunk_sha256": hashlib.sha256(excerpt.encode("utf-8")).hexdigest(),
        }

        try:
            batch = None
            if resume and checkpoint.is_file() and checkpoint_meta.is_file():
                try:
                    saved_meta = json.loads(read_text_long(checkpoint_meta))
                    if saved_meta == expected_meta:
                        cached_batch = CaseExtractionBatch.model_validate_json(
                            read_text_long(checkpoint)
                        )
                        for evidence in cached_batch.evidences:
                            evidence.validate_against_config(cfg)
                        batch = cached_batch
                        cached_chunks += 1
                except (OSError, ValueError) as exc:
                    _LOGGER.warning("Ungültiger Checkpoint %s; Chunk wird neu extrahiert: %s", checkpoint, exc)
            if batch is None:
                batch = extract_with_retry(
                    cfg,
                    excerpt,
                    f"{input_file.name} ({chunk_label})",
                    provider=provider,
                    model=effective_model,
                )
                Path(long_path(str(checkpoint.parent))).mkdir(parents=True, exist_ok=True)
                atomic_write_text(checkpoint, batch.model_dump_json(indent=2))
                atomic_write_text(
                    checkpoint_meta,
                    json.dumps(expected_meta, ensure_ascii=False, indent=2) + "\n",
                )

            accepted = 0
            for evidence in batch.evidences:
                evidence.validate_against_config(cfg)
                evidence.verified_by_human = False
                evidence.source_id = resolved_source_id
                key = _dedup_key(evidence)
                if key in seen:
                    continue
                seen.add(key)
                evidence.evidence_id = f"{id_prefix}-{len(evidences) + 1:04d}"
                quote_ok = verify_quote_in_chunk(
                    evidence.evidence_quote,
                    excerpt,
                    overlap_threshold=quote_threshold,
                )
                secondary_hits = detect_secondary_citations(
                    evidence.evidence_quote,
                    evidence.source_citation,
                    citation_prefix,
                    keywords,
                )
                evidences.append(evidence)
                review_rows.append(
                    {
                        "evidence": evidence,
                        "chunk_label": chunk_label,
                        "quote_ok": quote_ok,
                        "secondary_hits": secondary_hits,
                    }
                )
                accepted += 1
            if accepted == 0:
                zero_evidence_chunks.append(chunk_label)
        except Exception as exc:
            message = f"{chunk_label}: {type(exc).__name__}: {exc}"
            _LOGGER.exception("Extraktion für %s fehlgeschlagen", chunk_label)
            chunk_errors.append(message)
        finally:
            if delay_s > 0 and chunk_number < len(processable_chunks):
                time.sleep(delay_s)

    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_batch = CaseExtractionBatch(
        source_document=input_file.name,
        evidences=evidences,
        provenance={
            "analysis_mode": cfg.analysis_mode,
            "analysis_sha256": analysis_fingerprint(cfg),
            "source_id": resolved_source_id,
            "source_sha256": source_hash,
        },
    )
    atomic_write_text(output_file, output_batch.model_dump_json(indent=2) + "\n")
    missing_rationale_count = sum(
        1 for ev in evidences if not has_valid_xai_rationale(ev.ambiguity_note)
    )
    metadata = {
        "project_name": cfg.project_name,
        "schema_version": cfg.schema_version,
        "provider": provider,
        "model": effective_model,
        "source_id": resolved_source_id,
        "source_sha256": source_hash,
        "config_sha256": config_hash,
        "analysis_sha256": analysis_fingerprint(cfg),
        "prompt_version": _PROMPT_VERSION,
        "failed_chunks_count": len(chunk_errors),
        "missing_rationale_count": missing_rationale_count,
        "bibliography_cutoff": bibliography_cutoff,
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    atomic_write_text(
        metadata_file,
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n",
    )

    report_lines = [
        "# Extraktionskandidaten – Human Review",
        "",
        f"- Quelle: `{input_file.name}`",
        f"- Provider / Modell: `{provider}` / `{effective_model or 'Provider-Standard'}`",
        f"- Chunks verarbeitet: {len(processable_chunks)}",
        f"- Kandidaten nach Deduplizierung: {len(evidences)}",
        f"- Chunks ohne Kandidaten: {len(zero_evidence_chunks)}",
        f"- Fehlgeschlagene Chunks: {len(chunk_errors)}",
        f"- PDF-Seiten ohne extrahierbaren Text: {', '.join(map(str, pages_without_text)) or 'keine'}",
        (
            f"- Bibliographie-Cutoff: Seite {bibliography_cutoff['page']} "
            f"(`{bibliography_cutoff['heading']}`, {bibliography_cutoff['pages_dropped']} Seite(n) verworfen)"
            if bibliography_cutoff
            else "- Bibliographie-Cutoff: keiner"
        ),
        "",
        "Alle Kandidaten bleiben `verified_by_human=false`. Prüfen Sie Zitat, Fundstelle, "
        "Fall, Phase, Kante, Testtyp, Richtung und Pflichtflags. Erst nach fachlicher "
        "Freigabe setzen Sie das Flag in der JSON-Datei auf `true`.",
        "Zitat-Check `ZU KURZ` bedeutet, dass das Zitat automatisch nicht sicher prüfbar war "
        "und manuell kontrolliert werden muss.",
        "",
        "| Freigabe | ID | Abschnitt | Quelle | Zitat-Check | Sekundärzitat-Hinweis | Beleg |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for row in review_rows:
        evidence = row["evidence"]
        quote = " ".join(evidence.evidence_quote.split()).replace("|", "/")
        citation = evidence.source_citation.replace("|", "/")
        if len(quote) > 220:
            quote = quote[:217] + "..."
        secondary = ", ".join(row["secondary_hits"]) or "keine erkannt"
        quote_status = (
            "OK"
            if row["quote_ok"] is True
            else "ZU KURZ"
            if row["quote_ok"] is None
            else "PRÜFEN"
        )
        report_lines.append(
            f"| [ ] | `{evidence.evidence_id}` | {row['chunk_label']} | "
            f"{citation} | "
            f"{quote_status} | {secondary} | {quote} |"
        )

    if short_chunks:
        report_lines.extend(["", "## Übersprungene kurze Chunks", ""])
        report_lines.extend(f"- Seiten/Chunk {start}-{end}" for start, end in short_chunks)
    if zero_evidence_chunks:
        report_lines.extend(["", "## Chunks ohne extrahierte Belege", ""])
        report_lines.extend(f"- {label}" for label in zero_evidence_chunks)
    if chunk_errors:
        report_lines.extend(["", "## Fehler", ""])
        report_lines.extend(f"- {error}" for error in chunk_errors)
    review_path_out: Optional[str] = None
    if write_review:
        atomic_write_text(review_file, "\n".join(report_lines) + "\n")
        review_path_out = str(review_file)

    if not chunk_errors and not keep_checkpoints and checkpoint_dir.is_dir():
        shutil.rmtree(long_path(str(checkpoint_dir)))

    return {
        "dry_run": False,
        "source_pages": source_pages,
        "chunk_count": len(chunks),
        "processable_chunks": len(processable_chunks),
        "short_chunks": len(short_chunks),
        "evidence_count": len(evidences),
        "missing_rationale_count": missing_rationale_count,
        "bibliography_cutoff": bibliography_cutoff,
        "cached_chunks": cached_chunks,
        "zero_evidence_chunks": zero_evidence_chunks,
        "failed_chunks": chunk_errors,
        "pages_without_text": pages_without_text,
        "output_path": str(output_file),
        "metadata_path": str(metadata_file),
        "review_path": review_path_out,
    }
