"""Einheitlicher CLI-Einstiegspunkt für die generische Process-Tracing-Pipeline."""

import argparse
import hashlib
import json
import logging
import re
from pathlib import Path

from pipeline.audit import audit_corpus, build_coverage_template
from pipeline.bayes_3h import (
    cap_evidences_per_study,
    compute_control_node_diagnostics,
    compute_descriptive_summary,
    compute_multi_hypothesis_posteriors,
    compute_robustness_matrix,
    compute_sensitivity_and_woe,
)
from pipeline.blind_review import generate_blind_review
from pipeline.clean import verify_and_clean_evidences
from pipeline.codebook import generate_project_codebook
from pipeline.workbench import apply_workbench_decisions, generate_workbench
from pipeline.cluster_check import run_cluster_check
from pipeline.config_loader import (
    analysis_fingerprint,
    check_likelihood_discrimination,
    load_config,
)
from pipeline.constants import DEFAULT_MAX_PER_STUDY
from pipeline.dedup_docs import dedup_documents
from pipeline.embeddings import DEFAULT_EMBED_PROVIDER, SUPPORTED_EMBED_PROVIDERS
from pipeline.extraction import run_source_extraction
from pipeline.intercoder import compare_batches
from pipeline.merge import load_evidences_compat, merge_evidence_batches
from pipeline.models import CoverageManifest
from pipeline.provider_env import load_provider_env
from pipeline.qa_checks import atomic_write_text, read_text_long


def _bounded_unit_interval(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Wert muss eine Zahl zwischen 0 und 1 sein.") from exc
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("Wert muss zwischen 0 und 1 liegen.")
    return parsed


def _positive_unit_interval(value: str) -> float:
    parsed = _bounded_unit_interval(value)
    if parsed <= 0.0:
        raise argparse.ArgumentTypeError("Wert muss größer als 0 und höchstens 1 sein.")
    return parsed


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Wert muss eine positive ganze Zahl sein.") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError("Wert muss mindestens 1 sein.")
    return parsed


def _parse_labeled_input(spec: str) -> tuple[str, str]:
    if "=" in spec and not Path(spec).exists():
        label, path = spec.split("=", 1)
        if label.strip() and path.strip():
            return label.strip(), path.strip()
    p = Path(spec)
    return p.stem, spec


def _emit_json(obj: object, output_path: str | None) -> None:
    text = json.dumps(obj, ensure_ascii=False, indent=2)
    if output_path:
        atomic_write_text(Path(output_path), text + "\n")
        print(f"JSON geschrieben (UTF-8): {output_path}")
    else:
        print(text)


def main():
    parser = argparse.ArgumentParser(description="Generische LLM-Process-Tracing-Pipeline")
    parser.add_argument("--config", required=True, help="Pfad zur Projekt-JSON-Config")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate-config", help="Prüft die Projekt-Config auf Integrität")

    p_ana = sub.add_parser("analyze", help="Berechnet Hypothesen-Posteriors auf verifizierten Belegen")
    p_ana.add_argument("--input", required=True, help="Pfad zur verifizierten Evidenz-JSON")
    p_ana.add_argument("--alpha", type=_positive_unit_interval, help="Konservativitätsfaktor (0, 1]")
    p_ana.add_argument("--coverage", help="JSON-Manifest vollständig geprüfter Quellen je Einheit und Phase")
    p_ana.add_argument("--source", help="Quell-Datei zur SHA-256-Prüfung bei Einzelquellen-Extraktionen")
    p_ana.add_argument("--sensitivity", action="store_true", help="Ergänzt Weight-of-Evidence (dB) sowie Alpha-/Prior-Sensitivitätsanalyse")
    p_ana.add_argument("--max-per-study", type=_positive_int, help="Begrenzt Belege deterministisch auf max. N je (case_unit, source_id)")
    p_ana.add_argument("--robustness", action="store_true", help="Ergänzt Gleichgewichtung (schwächster Testtyp), Pro-Studie-Deckelung und 1-Stimme-pro-Studie-Profil")
    p_ana.add_argument("--compare-config", help="Optionale Alternativ-Config zum Vergleich zweier Likelihood-Matrizen (stable_across_configs)")
    p_ana.add_argument("--output", help="Optionaler Ausgabepfad (atomares UTF-8 JSON statt stdout)")

    p_aud = sub.add_parser("audit-corpus", help="Prüft verifizierte Belege auf Phasenschiefe, Quellenkonzentration, Testtyp-Inflation, Zitat-Dubletten und Sprach-Confounding")
    p_aud.add_argument("--input", required=True, help="Pfad zur verifizierten Evidenz-JSON")
    p_aud.add_argument("--output", help="Optionaler Ausgabepfad (atomares UTF-8 JSON statt stdout)")

    p_cov = sub.add_parser("coverage-template", help="Erzeugt ein vorbefülltes Coverage-Manifest-Gerüst (complete=false) für Abwesenheitstests")
    p_cov.add_argument("--input", required=True, help="Pfad zur verifizierten Evidenz-JSON")
    p_cov.add_argument("--output", required=True, help="Ausgabepfad für das Coverage-Manifest-Gerüst")

    p_ic = sub.add_parser("intercoder", help="Vergleicht zwei Extraktions-JSONs (Kanten-Jaccard & Richtung)")
    p_ic.add_argument("--file-a", required=True)
    p_ic.add_argument("--file-b", required=True)
    p_ic.add_argument("--output", help="Optionaler Ausgabepfad (atomares UTF-8 JSON statt stdout)")

    p_mrg = sub.add_parser("merge", help="Konsolidiert mehrere Extraktions-JSONs inkl. Konsens-/Konflikt-Review")
    p_mrg.add_argument("--inputs", nargs="+", required=True, help="JSON-Pfade oder label=pfad Einträge")
    p_mrg.add_argument("--output", required=True, help="Ausgabepfad für konsolidierte JSON")
    p_mrg.add_argument(
        "--quote-similarity",
        type=_bounded_unit_interval,
        default=0.78,
        help="Zitat-Ähnlichkeitsschwelle (0 bis 1)",
    )
    p_mrg.add_argument(
        "--min-coders",
        type=_positive_int,
        default=1,
        help="Mindestanzahl übereinstimmender Coder/Modelle (Quorum)",
    )
    p_mrg.add_argument(
        "--conflict-policy",
        choices=("all", "majority"),
        default="all",
        help="Konfliktbehandlung im Cluster: 'all' (alle Varianten) oder 'majority' (1 Mehrheitskandidat)",
    )
    p_mrg.add_argument(
        "--spot-check-dropped",
        type=int,
        default=0,
        help="Erzeugt eine deterministische Recall-Stichprobe (max. N, Gegenbelege priorisiert) der per Quorum ausgefilterten Kandidaten",
    )
    p_mrg.add_argument(
        "--embed-merge",
        action="store_true",
        help="Aktiviert optionales Hybrid-Matching (Token-Overlap ODER Embedding-Cosine innerhalb derselben Studie)",
    )
    p_mrg.add_argument(
        "--embed-threshold",
        type=_bounded_unit_interval,
        default=0.88,
        help="Cosine-Schwelle für --embed-merge (Standard: 0.88)",
    )
    p_mrg.add_argument("--embed-provider", choices=SUPPORTED_EMBED_PROVIDERS, default=DEFAULT_EMBED_PROVIDER, help="Embedding-Provider (Standard: kiconnect)")
    p_mrg.add_argument("--embed-model", default=None, help="Optionales Embedding-Modell-Override")
    p_mrg.add_argument("--embed-url", default=None, help="Optionales Embedding-Endpoint-Override")

    p_dd = sub.add_parser("dedup-docs", help="Stufe 1: Read-only Dokument-Deduplizierung (inkl. FR<->EN) via Embeddings")
    p_dd.add_argument("--inputs", nargs="+", required=True, help="Ein oder mehrere Quellenverzeichnisse (.md/.markdown)")
    p_dd.add_argument("--output-dir", required=True, help="Ausgabeordner für dedup_review_report.{csv,md}")
    p_dd.add_argument("--threshold", type=_bounded_unit_interval, default=0.90, help="Cosine-Schwelle (Standard: 0.90)")
    p_dd.add_argument("--max-words", type=_positive_int, default=450, help="Wörter ab Dokumentanfang (Standard: 450)")
    p_dd.add_argument("--embed-provider", choices=SUPPORTED_EMBED_PROVIDERS, default=DEFAULT_EMBED_PROVIDER)
    p_dd.add_argument("--embed-model", default=None)
    p_dd.add_argument("--embed-url", default=None)

    p_cc = sub.add_parser("cluster-check", help="Stufe 3: Unsupervised Cluster-Gegencheck (Global + Within-Unit + Confounder + c-TF-IDF)")
    p_cc.add_argument("--inputs", nargs="+", required=True, help="Evidenz-JSONs oder label=pfad Einträge")
    p_cc.add_argument("--output-dir", required=True, help="Ausgabeordner für CLUSTER_CHECK_*.md und CSVs")
    p_cc.add_argument("--method", choices=("kmeans", "hdbscan", "both"), default="both")
    p_cc.add_argument("--k", type=_positive_int, help="Optional festes k für globales Spherical k-Means")
    p_cc.add_argument("--min-cluster-size", type=_positive_int, help="Optional min_cluster_size für globales HDBSCAN")
    p_cc.add_argument("--no-language-center", action="store_true", help="Deaktiviert unüberwachtes Per-Language Mean-Centering")
    p_cc.add_argument("--hdbscan-pca", type=int, default=10, help="PCA-Dimension vor HDBSCAN (0 = deaktiviert, Standard: 10)")
    p_cc.add_argument("--cache", help="Optionaler .npz-Embedding-Cache")
    p_cc.add_argument("--rejected-inputs", nargs="+", help="Optionale verworfene Kandidaten-JSONs für Recall-Projektion")
    p_cc.add_argument("--run-label", help="Optionales Label für Dateinamen/Überschrift")
    p_cc.add_argument("--embed-provider", choices=SUPPORTED_EMBED_PROVIDERS, default=DEFAULT_EMBED_PROVIDER)
    p_cc.add_argument("--embed-model", default=None)
    p_cc.add_argument("--embed-url", default=None)

    p_vr = sub.add_parser("verify-rules", help="Deterministische, config-gesteuerte Regelbereinigung vor Analyse")
    p_vr.add_argument("--input", required=True, help="Pfad zur konsolidierten Evidenz-JSON (z. B. quorum2.json)")
    p_vr.add_argument("--output", required=True, help="Zielpfad für bereinigte UTF-8 JSON")
    p_vr.add_argument("--exclude-prefix", nargs="*", default=[], help="Zusätzliche auszuschließende source_id-Präfixe")
    p_vr.add_argument("--mark-verified", action="store_true", help="Setzt verified_by_human=true (nur nach bewusster Freigabe!)")
    p_vr.add_argument("--echo-dedup-threshold", type=_bounded_unit_interval, default=0.0, help="Optional: Cross-Study-Echo-Deduplizierung ab Cosine (0 = aus)")
    p_vr.add_argument("--embed-provider", choices=SUPPORTED_EMBED_PROVIDERS, default=DEFAULT_EMBED_PROVIDER)
    p_vr.add_argument("--embed-model", default=None)
    p_vr.add_argument("--embed-url", default=None)

    p_br = sub.add_parser("blind-review", help="Erzeugt interaktives zweistufiges Blind-Review-HTML + Bogen-/Schlüssel-CSVs")
    p_br.add_argument("--corpus", action="append", required=True, help="label=path/to/verified.json (wiederholbar)")
    p_br.add_argument("--sources-dir", action="append", default=[], help="Quellordner für relative PDF-/MD-Links")
    p_br.add_argument("--output-dir", required=True, help="Zielordner")
    p_br.add_argument("--loso-csv", default=None, help="Optional: LOSO-CSV zur Schichtung")
    p_br.add_argument("--sample", type=_positive_int, default=30, help="Stichprobengröße (Standard: 30)")
    p_br.add_argument("--seed", type=int, default=20261220)
    p_br.add_argument("--prefix", default="blind_review")

    p_wb = sub.add_parser("workbench", help="Erzeugt interaktive HTML-Evidenz-Workbench über alle Belege")
    p_wb.add_argument("--corpus", action="append", required=True, help="label=path/to/verified.json (wiederholbar)")
    p_wb.add_argument("--sources-dir", action="append", default=[], help="Quellordner für relative PDF-/MD-Links")
    p_wb.add_argument("--output-dir", required=True, help="Zielordner")
    p_wb.add_argument("--blind-review-csv", default=None, help="Optionale ausgefüllte Blind-Review-CSV als Seed")
    p_wb.add_argument("--prefix", default="evidenz_workbench")
    p_wb.add_argument("--alpha", type=_positive_unit_interval, default=0.7, help="Konservativitätsfaktor für Bayes-Gewichts-Anzeige")

    p_aw = sub.add_parser("apply-workbench", help="Übernimmt menschliche Workbench-Freigaben & Modifikationen samt Audit-Log in eine neue JSON")
    p_aw.add_argument("--input", required=True, help="Ausgangs-Evidenz-JSON (z. B. quorum2_verified.json)")
    p_aw.add_argument("--workbench", required=True, help="Export aus Evidenz-Workbench (.json oder .csv)")
    p_aw.add_argument("--output", required=True, help="Zielpfad für kuratierte JSON")
    p_aw.add_argument("--corpus-label", default=None, help="Optionales Korpus-Label für eindeutiges Matching")
    p_aw.add_argument("--keep-open", action="store_true", help="Behält offene/zurückgestellte Belege mit verified_by_human=false")

    p_cb = sub.add_parser("codebook", help="Erzeugt automatisch ein Projekt-Codebuch aus Config & Quellenmanifest")
    p_cb.add_argument("--output", help="Ausgabepfad für das Markdown-Codebuch (Standard: CODEBOOK_<project_name>.md)")
    p_cb.add_argument("--sources-manifest", help="Optionaler Pfad zu sources_manifest.json")

    p_ext = sub.add_parser("extract", help="Extrahiert Evidenzkandidaten aus Markdown oder PDF")
    p_ext.add_argument("--input", required=True, help="Pfad zu .md/.markdown/.pdf oder einem Quellenverzeichnis")
    p_ext.add_argument("--output", required=True, help="Pfad für die Kandidaten-JSON (oder Ausgabeverzeichnis bei Ordner-Input)")
    p_ext.add_argument(
        "--edge",
        nargs="+",
        help="Optionaler Kantenfilter (Format SRC->DST) für gezielte Teil- oder Supplement-Läufe",
    )
    p_ext.add_argument(
        "--provider",
        choices=("nvidia", "gemini", "mistral", "kiconnect", "openai_compatible"),
        default="nvidia",
    )
    p_ext.add_argument("--model", help="Optionales Modell-Override")
    p_ext.add_argument("--source-id", help="Stabile Quellen-ID für Studien-Pooling")
    p_ext.add_argument("--delay", type=float, help="Pause zwischen API-Anfragen in Sekunden")
    p_ext.add_argument("--quote-threshold", type=float, help="Zitat-Overlap-Schwelle (0 bis 1)")
    p_ext.add_argument("--resume", action="store_true", help="Gültige Chunk-Checkpoints wiederverwenden")
    p_ext.add_argument(
        "--keep-checkpoints",
        action="store_true",
        help="Erfolgreiche Chunk-Checkpoints behalten (Standard: nach vollständigem Lauf entfernen)",
    )
    p_ext.add_argument(
        "--combined-output",
        help="Optionaler aggregierter JSON-Pfad bei Verzeichnis-Input (Standard: kein Duplikat erzeugen)",
    )
    p_ext.add_argument(
        "--no-per-file-review",
        action="store_true",
        help="Verzichtet auf Einzel-_review.md je Quelldatei (spart hunderte Kleindateien bei Batch-Läufen)",
    )
    p_ext.add_argument("--dry-run", action="store_true", help="Quelle und Chunks prüfen, keine API-Aufrufe")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "validate-config":
        hypothesis_summary = (
            f"{len(cfg.bayesian.hypotheses)} Hypothesen"
            if cfg.bayesian is not None
            else "deskriptiver Modus"
        )
        print(
            f"Config OK: {cfg.project_name} (v{cfg.schema_version}), "
            f"{hypothesis_summary}, {len(cfg.allowed_edges)} Kanten"
        )
        for warn in check_likelihood_discrimination(cfg):
            print(f"WARNING (Trennschärfe): {warn}")
        return

    if args.command == "analyze":
        evs = load_evidences_compat(args.input, cfg)
        if args.source:
            raw = json.loads(read_text_long(args.input))
            provenance = raw.get("provenance") or {}
            expected_hash = provenance.get("source_sha256")
            source_records = provenance.get("sources", [])
            if not expected_hash and len(source_records) == 1:
                expected_hash = source_records[0].get("source_sha256")
            if not expected_hash:
                raise SystemExit(
                    "--source kann nur für eine Provenienz mit genau einer gespeicherten Quelle verwendet werden."
                )
            digest = hashlib.sha256()
            with Path(args.source).open("rb") as source_file:
                for block in iter(lambda: source_file.read(1024 * 1024), b""):
                    digest.update(block)
            if digest.hexdigest() != expected_hash:
                raise SystemExit("Der SHA-256-Hash der Quelle stimmt nicht mit der Evidenz-Provenienz überein.")

        coverage = None
        if args.coverage:
            manifest = CoverageManifest.model_validate_json(read_text_long(args.coverage))
            if manifest.project_name != cfg.project_name:
                raise SystemExit(
                    f"Coverage-Projekt '{manifest.project_name}' passt nicht zu Config '{cfg.project_name}'."
                )
            for record in manifest.records:
                if record.case_unit not in cfg.case_units or record.phase not in cfg.phases:
                    raise SystemExit(
                        f"Unbekannter Coverage-Scope: {record.case_unit}/{record.phase}."
                    )
            coverage = {
                (record.case_unit, record.phase)
                for record in manifest.records
                if record.complete
            }

        if cfg.analysis_mode == "descriptive":
            if args.sensitivity or args.alpha is not None:
                raise SystemExit("--alpha und --sensitivity sind im deskriptiven Analysemodus nicht verfügbar.")
            desc = compute_descriptive_summary(cfg, evs)
            if cfg.control_nodes:
                desc["control_diagnostics"] = compute_control_node_diagnostics(cfg, evs)
            _emit_json(desc, args.output)
            return

        if cfg.bayesian is None:
            raise SystemExit("Bayesianische Analyse benötigt eine Bayesian-Konfiguration.")
        alpha = 1.0 if args.alpha is None else args.alpha
        evs_for_bayes = cap_evidences_per_study(evs, args.max_per_study) if args.max_per_study else evs
        res = compute_multi_hypothesis_posteriors(
            cfg,
            evs_for_bayes,
            conservatism=alpha,
            coverage=coverage,
        )
        if args.sensitivity or args.robustness or args.compare_config or cfg.iteration_stage:
            payload = {"posteriors": res}
            if cfg.iteration_stage:
                payload["iteration_stage"] = cfg.iteration_stage
            if args.sensitivity:
                payload["diagnostics"] = compute_sensitivity_and_woe(cfg, evs_for_bayes, coverage=coverage)
            if args.robustness:
                payload["robustness"] = compute_robustness_matrix(
                    cfg,
                    evs,
                    conservatism=alpha,
                    max_per_study=args.max_per_study or DEFAULT_MAX_PER_STUDY,
                    coverage=coverage,
                )
            if args.compare_config:
                alt_cfg = load_config(args.compare_config)
                if alt_cfg.analysis_mode != "bayesian" or alt_cfg.bayesian is None:
                    raise SystemExit("--compare-config benötigt eine Bayesianische Alternativ-Config.")
                alt_res = compute_multi_hypothesis_posteriors(
                    alt_cfg,
                    evs_for_bayes,
                    conservatism=alpha,
                    coverage=coverage,
                )
                cmp_units = {}
                for unit in cfg.target_case_units:
                    p_probs = res.get(unit, {}).get("probs", {})
                    a_probs = alt_res.get(unit, {}).get("probs", {})
                    p_top = max(p_probs, key=p_probs.get) if p_probs else None
                    a_top = max(a_probs, key=a_probs.get) if a_probs else None
                    cmp_units[unit] = {
                        "primary_top": p_top,
                        "alternate_top": a_top,
                        "stable_across_configs": (p_top == a_top),
                    }
                payload["config_comparison"] = {
                    "primary_config": cfg.project_name,
                    "alternate_config": alt_cfg.project_name,
                    "alternate_posteriors": alt_res,
                    "stability": cmp_units,
                }
            if cfg.control_nodes:
                payload["control_diagnostics"] = compute_control_node_diagnostics(cfg, evs_for_bayes)
            _emit_json(payload, args.output)
            return
        _emit_json(res, args.output)
        return

    if args.command == "audit-corpus":
        evs = load_evidences_compat(args.input, cfg)
        _emit_json(audit_corpus(cfg, evs), args.output)
        return

    if args.command == "coverage-template":
        evs = load_evidences_compat(args.input, cfg)
        tpl = build_coverage_template(cfg, evs)
        atomic_write_text(Path(args.output), json.dumps(tpl, ensure_ascii=False, indent=2) + "\n")
        print(f"Coverage-Template geschrieben ({len(tpl['records'])} Scopes, complete=false): {args.output}")
        return

    if args.command == "intercoder":
        a = load_evidences_compat(args.file_a, cfg)
        b = load_evidences_compat(args.file_b, cfg)
        _emit_json(compare_batches(a, b), args.output)
        return

    if args.command == "merge":
        labeled = [_parse_labeled_input(spec) for spec in args.inputs]
        stats = merge_evidence_batches(
            cfg,
            labeled,
            args.output,
            quote_similarity=args.quote_similarity,
            min_coders=args.min_coders,
            conflict_policy=args.conflict_policy,
            spot_check_dropped=max(0, args.spot_check_dropped),
            embed_merge=args.embed_merge,
            embed_threshold=args.embed_threshold,
            embed_provider=args.embed_provider,
            embed_model=args.embed_model,
            embed_url=args.embed_url,
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    if args.command == "dedup-docs":
        stats = dedup_documents(
            args.inputs,
            args.output_dir,
            threshold=args.threshold,
            max_words=args.max_words,
            provider=args.embed_provider,
            model=args.embed_model,
            url=args.embed_url,
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
        return

    if args.command == "cluster-check":
        res = run_cluster_check(
            cfg,
            args.inputs,
            args.output_dir,
            method=args.method,
            fixed_k=args.k,
            min_cluster_size=args.min_cluster_size,
            cache_path=args.cache,
            rejected_inputs=args.rejected_inputs,
            run_label=args.run_label,
            embed_provider=args.embed_provider,
            embed_model=args.embed_model,
            embed_url=args.embed_url,
            language_center=not args.no_language_center,
            hdbscan_pca=max(0, args.hdbscan_pca),
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "verify-rules":
        res = verify_and_clean_evidences(
            cfg,
            args.input,
            args.output,
            exclude_source_prefixes=args.exclude_prefix,
            mark_verified=args.mark_verified,
            echo_dedup_threshold=args.echo_dedup_threshold,
            embed_provider=args.embed_provider,
            embed_model=args.embed_model,
            embed_url=args.embed_url,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "blind-review":
        res = generate_blind_review(
            args.config,
            args.corpus,
            args.output_dir,
            sources_dirs=args.sources_dir,
            loso_csv=args.loso_csv,
            sample=args.sample,
            seed=args.seed,
            prefix=args.prefix,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "workbench":
        res = generate_workbench(
            args.config,
            args.corpus,
            args.output_dir,
            sources_dirs=args.sources_dir,
            blind_review_csv=args.blind_review_csv,
            prefix=args.prefix,
            alpha=args.alpha,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "apply-workbench":
        res = apply_workbench_decisions(
            cfg,
            args.input,
            args.workbench,
            args.output,
            corpus_label=args.corpus_label,
            keep_open=args.keep_open,
        )
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "codebook":
        out_path = args.output or f"CODEBOOK_{cfg.project_name}.md"
        manifest = args.sources_manifest
        if not manifest and Path("sources/sources_manifest.json").is_file():
            manifest = "sources/sources_manifest.json"
        written = generate_project_codebook(cfg, out_path, manifest)
        print(f"Codebuch erzeugt: {written}")
        return

    if args.command == "extract":
        load_provider_env(Path(__file__).resolve().parent)
        logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
        if args.edge:
            selected_edges = []
            allowed_set = set(cfg.allowed_edges)
            for spec in args.edge:
                if "->" not in spec:
                    raise SystemExit(f"Ungültiges --edge Format '{spec}', erwartet 'SRC->DST'.")
                src, dst = (part.strip() for part in spec.split("->", 1))
                if (src, dst) not in allowed_set:
                    raise SystemExit(f"Unbekannte Kante '{src}->{dst}' in Config {cfg.project_name}.")
                selected_edges.append((src, dst))
            cfg = cfg.model_copy(update={"allowed_edges": selected_edges})

        input_path = Path(args.input)
        if input_path.is_dir():
            out_dir = Path(args.output)
            source_files = sorted(
                p for p in input_path.iterdir()
                if p.is_file()
                and p.suffix.lower() in {".md", ".markdown", ".pdf"}
                and p.name.lower() != "readme.md"
            )
            if not source_files:
                raise SystemExit(f"Keine Quellen (.md/.markdown/.pdf) in '{input_path}' gefunden.")
            if args.source_id:
                raise SystemExit(
                    "--source-id darf nicht mit einem Verzeichnis-Input verwendet werden; "
                    "IDs werden pro Quelldatei stabil abgeleitet."
                )
            source_ids = [
                re.sub(r"[^A-Za-z0-9_.-]+", "_", src_file.stem).strip("_")
                for src_file in source_files
            ]
            if any(not sid for sid in source_ids):
                raise SystemExit("Mindestens ein Dateiname ergibt keine stabile source_id.")
            folded_source_ids = [sid.casefold() for sid in source_ids]
            if len(set(folded_source_ids)) != len(source_ids):
                raise SystemExit(
                    "Kollision: Mehrere Quelldateien ergeben nach Normalisierung dieselbe source_id."
                )
            if "all_candidates" in folded_source_ids:
                raise SystemExit(
                    "Kollision: 'all_candidates.json' ist für aggregierte Ausgaben reserviert."
                )
            combined_path = Path(args.combined_output).resolve() if args.combined_output else None
            if combined_path:
                if combined_path.suffix.lower() != ".json":
                    raise SystemExit("--combined-output muss auf eine .json-Datei zeigen.")
                reserved_paths = {src.resolve() for src in source_files}
                for sid in source_ids:
                    candidate = out_dir / f"{sid}.json"
                    reserved_paths.update(
                        {
                            candidate.resolve(),
                            candidate.with_suffix(".meta.json").resolve(),
                            candidate.with_name(f"{candidate.stem}_review.md").resolve(),
                        }
                    )
                if combined_path in reserved_paths:
                    raise SystemExit("--combined-output kollidiert mit einer Quelle oder Einzelausgabe.")
            out_dir.mkdir(parents=True, exist_ok=True)
            default_aggregate = out_dir / "all_candidates.json"
            if combined_path is None and default_aggregate.is_file():
                print(
                    f"WARNING: Vorhandenes Aggregat bleibt unverändert und ist nicht Teil dieses Laufs: "
                    f"{default_aggregate}"
                )
            all_evs = []
            source_hashes = []
            failed_total = 0
            for src_file, sid in zip(source_files, source_ids):
                out_json = out_dir / f"{sid}.json"
                try:
                    res = run_source_extraction(
                        cfg,
                        src_file,
                        out_json,
                        provider=args.provider,
                        model=args.model,
                        source_id=sid,
                        delay_s=args.delay,
                        quote_threshold=args.quote_threshold,
                        resume=args.resume,
                        keep_checkpoints=args.keep_checkpoints,
                        dry_run=args.dry_run,
                        write_review=not args.no_per_file_review,
                    )
                except ValueError as exc:
                    print(f"[{sid}] SKIP: {exc}")
                    if out_json.is_file():
                        print(f"[{sid}] Vorhandene Kandidatendatei bleibt unverändert und wird nicht aggregiert.")
                    failed_total += 1
                    continue
                print(
                    f"[{sid}] Chunks={res['processable_chunks']}, "
                    f"Kandidaten={res.get('evidence_count', 0)}, Fehler={len(res.get('failed_chunks', []))}"
                )
                failed_total += len(res.get("failed_chunks", []))
            if failed_total:
                if combined_path:
                    print(f"Aggregat nicht aktualisiert: {combined_path}")
                raise SystemExit(3)
            if not args.dry_run and combined_path:
                for sid in source_ids:
                    result_path = out_dir / f"{sid}.json"
                    batch_data = json.loads(read_text_long(result_path))
                    all_evs.extend(batch_data.get("evidences", []))
                    provenance = batch_data.get("provenance") or {}
                    source_hashes.append(
                        {
                            "source_id": sid,
                            "source_sha256": provenance.get("source_sha256"),
                        }
                    )
                atomic_write_text(
                    combined_path,
                    json.dumps(
                        {
                            "source_document": f"batch_{cfg.project_name}",
                            "evidences": all_evs,
                            "provenance": {
                                "analysis_mode": cfg.analysis_mode,
                                "analysis_sha256": analysis_fingerprint(cfg),
                                "sources": source_hashes,
                            },
                        },
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                )
                print(f"Batch-Gesamt ({len(all_evs)} Kandidaten): {combined_path}")
            return

        if args.combined_output:
            raise SystemExit("--combined-output ist nur mit Verzeichnis-Input verfügbar.")
        result = run_source_extraction(
            cfg,
            args.input,
            args.output,
            provider=args.provider,
            model=args.model,
            source_id=args.source_id,
            delay_s=args.delay,
            quote_threshold=args.quote_threshold,
            resume=args.resume,
            keep_checkpoints=args.keep_checkpoints,
            dry_run=args.dry_run,
            write_review=not args.no_per_file_review,
        )
        if args.dry_run:
            print(
                f"Dry-run OK: {result['chunk_count']} Chunks, "
                f"{result['processable_chunks']} verarbeitbar, "
                f"{result['short_chunks']} zu kurz, "
                f"{result['source_pages']} erkannte Textseiten."
            )
            if result["pages_without_text"]:
                print(f"PDF-Seiten ohne extrahierbaren Text: {result['pages_without_text']}")
            return

        print(
            f"Extraktion beendet: {result['evidence_count']} Kandidaten aus "
            f"{result['processable_chunks']} Chunks "
            f"({result['cached_chunks']} Checkpoints wiederverwendet)."
        )
        print(f"Kandidaten: {result['output_path']}")
        print(f"Metadaten: {result['metadata_path']}")
        if result["review_path"]:
            print(f"Human-Review: {result['review_path']}")
        if result["failed_chunks"]:
            print(f"Fehlerhafte Chunks: {len(result['failed_chunks'])}; Details stehen im Review-Bericht.")
            raise SystemExit(3)


if __name__ == "__main__":
    main()
