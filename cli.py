"""Einheitlicher CLI-Einstiegspunkt für die generische Process-Tracing-Pipeline."""

import argparse
import json
import logging
import re
from pathlib import Path

from pipeline.bayes_3h import compute_multi_hypothesis_posteriors, compute_sensitivity_and_woe
from pipeline.codebook import generate_project_codebook
from pipeline.config_loader import load_config
from pipeline.extraction import run_source_extraction
from pipeline.intercoder import compare_batches
from pipeline.merge import load_evidences_compat, merge_evidence_batches
from pipeline.provider_env import load_provider_env


def _bounded_unit_interval(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("Wert muss eine Zahl zwischen 0 und 1 sein.") from exc
    if not 0.0 <= parsed <= 1.0:
        raise argparse.ArgumentTypeError("Wert muss zwischen 0 und 1 liegen.")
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


def main():
    parser = argparse.ArgumentParser(description="Generische LLM-Process-Tracing-Pipeline")
    parser.add_argument("--config", required=True, help="Pfad zur Projekt-JSON-Config")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("validate-config", help="Prüft die Projekt-Config auf Integrität")

    p_ana = sub.add_parser("analyze", help="Berechnet Hypothesen-Posteriors auf verifizierten Belegen")
    p_ana.add_argument("--input", required=True, help="Pfad zur verifizierten Evidenz-JSON")
    p_ana.add_argument("--alpha", type=float, default=1.0, help="Konservativitätsfaktor (0, 1]")
    p_ana.add_argument("--sensitivity", action="store_true", help="Ergänzt Weight-of-Evidence (dB) sowie Alpha-/Prior-Sensitivitätsanalyse")

    p_ic = sub.add_parser("intercoder", help="Vergleicht zwei Extraktions-JSONs (Kanten-Jaccard & Richtung)")
    p_ic.add_argument("--file-a", required=True)
    p_ic.add_argument("--file-b", required=True)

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
    p_ext.add_argument("--dry-run", action="store_true", help="Quelle und Chunks prüfen, keine API-Aufrufe")

    args = parser.parse_args()
    cfg = load_config(args.config)

    if args.command == "validate-config":
        print(
            f"Config OK: {cfg.project_name} (v{cfg.schema_version}), "
            f"{len(cfg.bayesian.hypotheses)} Hypothesen, {len(cfg.allowed_edges)} Kanten"
        )
        return

    if args.command == "analyze":
        evs = load_evidences_compat(args.input, cfg)
        res = compute_multi_hypothesis_posteriors(cfg, evs, conservatism=args.alpha)
        if args.sensitivity:
            payload = {
                "posteriors": res,
                "diagnostics": compute_sensitivity_and_woe(cfg, evs),
            }
            print(json.dumps(payload, ensure_ascii=False, indent=2))
            return
        print(json.dumps(res, ensure_ascii=False, indent=2))
        return

    if args.command == "intercoder":
        a = load_evidences_compat(args.file_a, cfg)
        b = load_evidences_compat(args.file_b, cfg)
        print(json.dumps(compare_batches(a, b), ensure_ascii=False, indent=2))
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
        )
        print(json.dumps(stats, ensure_ascii=False, indent=2))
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
            out_dir.mkdir(parents=True, exist_ok=True)
            source_files = sorted(
                p for p in input_path.iterdir()
                if p.is_file()
                and p.suffix.lower() in {".md", ".markdown", ".pdf"}
                and p.name.lower() != "readme.md"
            )
            if not source_files:
                raise SystemExit(f"Keine Quellen (.md/.markdown/.pdf) in '{input_path}' gefunden.")
            all_evs = []
            failed_total = 0
            for src_file in source_files:
                sid = re.sub(r"[^A-Za-z0-9_.-]+", "_", src_file.stem).strip("_")
                if not sid:
                    raise SystemExit(
                        f"Aus dem Dateinamen '{src_file.name}' konnte keine stabile source_id abgeleitet werden."
                    )
                if args.source_id:
                    raise SystemExit(
                        "--source-id darf nicht mit einem Verzeichnis-Input verwendet werden; "
                        "IDs werden pro Quelldatei stabil abgeleitet."
                    )
                out_json = out_dir / f"{sid}.json"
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
                    dry_run=args.dry_run,
                )
                print(
                    f"[{sid}] Chunks={res['processable_chunks']}, "
                    f"Kandidaten={res['evidence_count']}, Fehler={len(res['failed_chunks'])}"
                )
                failed_total += len(res["failed_chunks"])
                if not args.dry_run and out_json.is_file():
                    all_evs.extend(json.loads(out_json.read_text(encoding="utf-8")).get("evidences", []))
            if not args.dry_run:
                combined_path = out_dir / "all_candidates.json"
                combined_path.write_text(
                    json.dumps(
                        {"source_document": f"batch_{cfg.project_name}", "evidences": all_evs},
                        indent=2,
                        ensure_ascii=False,
                    )
                    + "\n",
                    encoding="utf-8",
                )
                print(f"Batch-Gesamt ({len(all_evs)} Kandidaten): {combined_path}")
            if failed_total:
                raise SystemExit(3)
            return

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
            dry_run=args.dry_run,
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
        print(f"Human-Review: {result['review_path']}")
        if result["failed_chunks"]:
            print(f"Fehlerhafte Chunks: {len(result['failed_chunks'])}; Details stehen im Review-Bericht.")
            raise SystemExit(3)


if __name__ == "__main__":
    main()
