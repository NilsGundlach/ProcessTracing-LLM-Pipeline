"""run_study.py — Reproduzierbarer, themenunabhaengiger End-to-End-Orchestrierer.

Fuehrt beliebige Teilmengen der kanonischen Pipeline-Schritte in deterministischer
3-Stufen-Reihenfolge aus und schreibt ein vollstaendiges SHA-256-Protokoll (run_manifest.json):
    Stufe 1 (Extraktion & Bereinigung):  dedup -> extract -> merge -> verify
    Stufe 2 (Human-in-the-Loop):         blind_review -> workbench -> apply_workbench
    Stufe 3 (Formale Analyse & Grafik):  audit -> analyze -> cluster -> r_bayes -> sympy -> report_plots

Beispiel (Dry-Run):
    python run_study.py --config config/sahel_study_symmetric.json ^
      --run-dir runs/sahel_final ^
      --corpora 01=runs/sahel_v3/01_peer_reviewed/quorum2.json ^
      --steps verify,blind_review,workbench,apply_workbench,audit,analyze,cluster,r_bayes,report_plots ^
      --dry-run
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import shutil
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ALL_STEPS = (
    "dedup",
    "extract",
    "merge",
    "verify",
    "blind_review",
    "workbench",
    "apply_workbench",
    "audit",
    "analyze",
    "cluster",
    "r_bayes",
    "sympy",
    "report_plots",
)
REPO_ROOT = Path(__file__).resolve().parent


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for blk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(blk)
    return h.hexdigest()


def _detect_analysis_python(override: str | None) -> str:
    if override:
        return override
    cands = [
        Path.home() / "anaconda3" / "python.exe",
        Path.home() / "miniconda3" / "python.exe",
        Path(r"C:\ProgramData\anaconda3\python.exe"),
    ]
    for c in cands:
        if c.is_file():
            return str(c)
    return sys.executable


def _detect_rscript(override: str | None) -> str | None:
    if override:
        return override
    found = shutil.which("Rscript") or shutil.which("Rscript.exe")
    if found:
        return found
    for p in sorted(Path(r"C:\Program Files\R").glob("R-*/bin/Rscript.exe"), reverse=True):
        if p.is_file():
            return str(p)
    return None


def _check_ollama(url: str) -> bool:
    base = url.split("/api/", 1)[0] + "/api/tags"
    try:
        with urllib.request.urlopen(base, timeout=2):
            return True
    except Exception:
        return False


def _parse_corpora(specs: list[str]) -> list[tuple[str, Path]]:
    out = []
    for sp in specs:
        if "=" in sp:
            lbl, p = sp.split("=", 1)
            out.append((lbl.strip(), Path(p.strip())))
        else:
            p = Path(sp.strip())
            out.append((p.stem, p))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description="End-to-End-Orchestrierer für ProcessTracing_LLM_Pipeline")
    ap.add_argument("--config", required=True, help="Pfad zur Projekt-Config (JSON)")
    ap.add_argument("--run-dir", required=True, help="Zielverzeichnis des Laufs")
    ap.add_argument("--corpora", nargs="+", required=True, help="label=pfad Einträge (Quellordner oder JSON je nach Schritt)")
    ap.add_argument("--sources-dir", action="append", default=[], help="Quellordner für dedup-docs / blind-review")
    ap.add_argument("--steps", default="verify,blind_review,workbench,audit,analyze,cluster,r_bayes,report_plots", help="Kommagetrennte Schrittliste")
    ap.add_argument("--alpha", type=float, default=0.7)
    ap.add_argument("--min-coders", type=int, default=2)
    ap.add_argument("--spot-check-dropped", type=int, default=30, help="Stichprobengröße für ausgefilterte Quorum-Kandidaten (0 = aus)")
    ap.add_argument("--mc-draws", type=int, default=5000)
    ap.add_argument("--embed-merge", action="store_true")
    ap.add_argument("--echo-dedup-threshold", type=float, default=0.0)
    ap.add_argument("--mark-verified", action="store_true")
    ap.add_argument("--exclude-prefix", nargs="*", default=[])
    ap.add_argument("--workbench-export", default=None, help="Exportierte Workbench-Datei (.json/.csv) für apply_workbench")
    ap.add_argument("--use-curated", action="store_true", help="Nutzt quorum2_human_curated.json für Stufe 3 (audit/analyze/cluster/r_bayes/sympy)")
    ap.add_argument("--keep-open", action="store_true", help="Leitet --keep-open an cli.py apply-workbench weiter")
    ap.add_argument("--provider", default="kiconnect")
    ap.add_argument("--delay", type=float, default=None, help="Optionale Pause zwischen API-Anfragen in Sekunden für extract")
    ap.add_argument("--models", nargs="*", default=[], help="Optional label=model Liste für extract")
    ap.add_argument("--parallel-models", action="store_true", help="Führt alle Modelle je Korpus parallel aus (bei extract)")
    ap.add_argument("--cluster-method", choices=("kmeans", "hdbscan", "both"), default="both")
    ap.add_argument("--cluster-cache", default=None)
    ap.add_argument("--blind-sample", type=int, default=30)
    ap.add_argument("--embed-provider", choices=("kiconnect", "openai_compatible", "ollama"), default="kiconnect")
    ap.add_argument("--embed-model", default=None)
    ap.add_argument("--embed-url", default=None)
    ap.add_argument("--python-analysis", default=None, help="Pfad zu Python mit numpy/sklearn/sympy (Auto-Erkennung)")
    ap.add_argument("--rscript", default=None, help="Pfad zu Rscript.exe (Auto-Erkennung)")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    cfg_path = Path(args.config).resolve()
    run_dir = Path(args.run_dir).resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    corpora = _parse_corpora(args.corpora)
    steps = [s.strip() for s in args.steps.split(",") if s.strip()]
    unknown = [s for s in steps if s not in ALL_STEPS]
    if unknown:
        raise SystemExit(f"Unbekannte Schritte: {unknown}. Erlaubt: {list(ALL_STEPS)}")

    py_base = sys.executable
    py_ana = _detect_analysis_python(args.python_analysis)
    rscript = _detect_rscript(args.rscript)
    cli_py = str(REPO_ROOT / "cli.py")
    ollama_ok = _check_ollama(args.embed_url if args.embed_provider == "ollama" and args.embed_url else "http://localhost:11434/api/embed")
    embed_args = ["--embed-provider", args.embed_provider]
    if args.embed_model:
        embed_args += ["--embed-model", args.embed_model]
    if args.embed_url:
        embed_args += ["--embed-url", args.embed_url]

    # Plan aufbauen (kanonische Reihenfolge!)
    plan_cmds: list[tuple[str, list[str], list[Path]]] = []
    verified_inputs: list[tuple[str, Path]] = []
    for lbl, src_p in corpora:
        cdir = run_dir / lbl
        if src_p.is_file() and src_p.name.endswith("verified.json"):
            ver_p = src_p
        else:
            ver_p = cdir / "quorum2_verified.json"
        verified_inputs.append((lbl, ver_p))

    if "dedup" in steps:
        src_dirs = [str(Path(s).resolve()) for s in args.sources_dir] or [str(p.resolve()) for _, p in corpora if p.is_dir()]
        if src_dirs:
            plan_cmds.append(("dedup", [py_base, cli_py, "--config", str(cfg_path), "dedup-docs", "--inputs", *src_dirs, "--output-dir", str(run_dir / "dedup_docs"), *embed_args], [run_dir / "dedup_docs" / "dedup_review_report.md"]))

    model_specs = [tuple(m.split("=", 1)) for m in args.models if "=" in m]

    if "extract" in steps:
        eff_models = model_specs or [("default", "")]
        for lbl, src_p in corpora:
            if not src_p.is_dir():
                continue
            for m_lbl, m_name in eff_models:
                out_dir = run_dir / lbl / m_lbl
                comb = run_dir / lbl / f"{m_lbl}_combined.json"
                cmd = [py_base, cli_py, "--config", str(cfg_path), "extract", "--input", str(src_p.resolve()), "--output", str(out_dir), "--combined-output", str(comb), "--provider", args.provider, "--resume", "--no-per-file-review"]
                if args.delay is not None:
                    cmd += ["--delay", str(args.delay)]
                if m_name:
                    cmd += ["--model", m_name]
                plan_cmds.append((f"extract:{lbl}:{m_lbl}", cmd, [comb]))

    if "merge" in steps:
        eff_models = model_specs or [("default", "")]
        for lbl, _src_p in corpora:
            cdir = run_dir / lbl
            if "extract" in steps or model_specs:
                comb_files = [cdir / f"{m_lbl}_combined.json" for m_lbl, _ in eff_models]
                m_args = [f"{m_lbl}={cdir / f'{m_lbl}_combined.json'}" for m_lbl, _ in eff_models]
            else:
                comb_files = sorted(cdir.glob("*_combined.json"))
                m_args = [f"{cf.stem.removesuffix('_combined')}={cf}" for cf in comb_files]
            if not comb_files:
                continue
            q2 = cdir / "quorum2.json"
            cmd = [py_base, cli_py, "--config", str(cfg_path), "merge", "--inputs", *m_args, "--output", str(q2), "--min-coders", str(args.min_coders), "--conflict-policy", "majority", "--spot-check-dropped", str(max(0, args.spot_check_dropped)), *embed_args]
            if args.embed_merge:
                cmd.append("--embed-merge")
            plan_cmds.append((f"merge:{lbl}", cmd, [q2]))

    if "verify" in steps:
        for lbl, src_p in corpora:
            cdir = run_dir / lbl
            in_q2 = src_p.resolve() if (src_p.is_file() and src_p.suffix.lower() == ".json") else (cdir / "quorum2.json")
            out_ver = cdir / "quorum2_verified.json"
            cmd = [py_base, cli_py, "--config", str(cfg_path), "verify-rules", "--input", str(in_q2), "--output", str(out_ver), "--echo-dedup-threshold", str(args.echo_dedup_threshold), *embed_args]
            if args.exclude_prefix:
                cmd += ["--exclude-prefix", *args.exclude_prefix]
            if args.mark_verified:
                cmd.append("--mark-verified")
            plan_cmds.append((f"verify:{lbl}", cmd, [out_ver]))

    if "blind_review" in steps:
        br_inputs = []
        for lbl, ver_p in verified_inputs:
            br_inputs += ["--corpus", f"{lbl}={ver_p}"]
        src_dirs_br = [str(Path(s).resolve()) for s in args.sources_dir] or [
            str(p.resolve()) for _, p in corpora if p.is_dir()
        ]
        br_srcs = []
        for s in src_dirs_br:
            br_srcs += ["--sources-dir", s]
        out_br = run_dir / "blind_review"
        plan_cmds.append(("blind_review", [py_base, cli_py, "--config", str(cfg_path), "blind-review", *br_inputs, *br_srcs, "--output-dir", str(out_br), "--sample", str(args.blind_sample)], [out_br / "blind_review_arbeitsblatt.html"]))

    if "workbench" in steps:
        wb_inputs = []
        for lbl, ver_p in verified_inputs:
            wb_inputs += ["--corpus", f"{lbl}={ver_p}"]
        src_dirs_wb = [str(Path(s).resolve()) for s in args.sources_dir] or [
            str(p.resolve()) for _, p in corpora if p.is_dir()
        ]
        wb_srcs = []
        for s in src_dirs_wb:
            wb_srcs += ["--sources-dir", s]
        out_wb = run_dir / "workbench"
        wb_cmd = [py_base, cli_py, "--config", str(cfg_path), "workbench", *wb_inputs, *wb_srcs, "--output-dir", str(out_wb), "--alpha", str(args.alpha)]
        br_csv = run_dir / "blind_review" / "blind_review_ausgefuellt.csv"
        if br_csv.is_file():
            wb_cmd += ["--blind-review-csv", str(br_csv)]
        plan_cmds.append(("workbench", wb_cmd, [out_wb / "evidenz_workbench.html"]))

    use_curated = bool(args.use_curated or "apply_workbench" in steps)
    curated_inputs = [(lbl, run_dir / lbl / "quorum2_human_curated.json") for lbl, _ in verified_inputs]
    if "apply_workbench" in steps:
        wb_export = Path(args.workbench_export).resolve() if args.workbench_export else None
        if wb_export is None:
            cand_json = run_dir / "workbench" / "evidenz_freigabe.json"
            cand_csv = run_dir / "workbench" / "evidenz_workbench_status.csv"
            wb_export = cand_json if cand_json.is_file() else cand_csv
        for (lbl, ver_p), (_clbl, cur_p) in zip(verified_inputs, curated_inputs):
            aw_cmd = [
                py_base, cli_py, "--config", str(cfg_path), "apply-workbench",
                "--input", str(ver_p),
                "--workbench", str(wb_export),
                "--output", str(cur_p),
                "--corpus-label", lbl,
            ]
            if args.keep_open:
                aw_cmd.append("--keep-open")
            plan_cmds.append((f"apply_workbench:{lbl}", aw_cmd, [cur_p]))

    analysis_inputs = curated_inputs if use_curated else verified_inputs

    if "audit" in steps:
        for lbl, inp_p in analysis_inputs:
            out_aud = run_dir / lbl / "audit_verified.json"
            plan_cmds.append((f"audit:{lbl}", [py_base, cli_py, "--config", str(cfg_path), "audit-corpus", "--input", str(inp_p), "--output", str(out_aud)], [out_aud]))

    if "analyze" in steps:
        for lbl, inp_p in analysis_inputs:
            out_rep = run_dir / lbl / "report_verified.json"
            plan_cmds.append((f"analyze:{lbl}", [py_base, cli_py, "--config", str(cfg_path), "analyze", "--input", str(inp_p), "--alpha", str(args.alpha), "--robustness", "--sensitivity", "--output", str(out_rep)], [out_rep]))

    if "cluster" in steps:
        c_inputs = [f"{lbl}={inp_p}" for lbl, inp_p in analysis_inputs]
        out_cl = run_dir / "analysis"
        cmd = [py_ana, cli_py, "--config", str(cfg_path), "cluster-check", "--inputs", *c_inputs, "--output-dir", str(out_cl), "--method", args.cluster_method, "--run-label", run_dir.name, *embed_args]
        if args.cluster_cache:
            cmd += ["--cache", str(Path(args.cluster_cache).resolve())]
        plan_cmds.append(("cluster", cmd, [out_cl / "cluster_check_confounders.csv"]))

    if "r_bayes" in steps and rscript:
        r_run = str(REPO_ROOT / "r_analysis" / "run_analysis.R")
        for lbl, inp_p in analysis_inputs:
            out_r = run_dir / lbl / "r_bayes"
            plan_cmds.append((f"r_bayes:{lbl}", [rscript, r_run, str(cfg_path), str(inp_p), str(out_r), str(args.alpha), str(args.mc_draws)], [out_r / "r_analysis_results.json", out_r / "r_loso.csv"]))

    if "sympy" in steps:
        parity_csv = run_dir / "analysis" / "parity.csv"
        if parity_csv.is_file():
            out_sym = run_dir / "analysis" / "SYMPY_VERIFY.md"
            plan_cmds.append(("sympy", [py_ana, str(REPO_ROOT / "pipeline" / "sympy_verify.py"), "--config", str(cfg_path), "--run-dir", str(run_dir), "--parity-csv", str(parity_csv), "--out-md", str(out_sym), "--alpha", str(args.alpha)], [out_sym]))

    if "report_plots" in steps:
        out_fig = run_dir / "analysis" / "figures"
        rp_cmd = [
            py_base, str(REPO_ROOT / "pipeline" / "report_plots.py"),
            "--config", str(cfg_path),
            "--run-dir", str(run_dir),
            "--out-dir", str(out_fig),
            "--alpha", str(args.alpha),
        ]
        plan_cmds.append(("report_plots", rp_cmd, [
            out_fig / "fig01_cluster_und_validierung.png",
            out_fig / "fig02_posteriors_und_mc_intervalle.png",
            out_fig / "fig03_interaktionskorridor_und_kippschwellen.png",
            out_fig / "fig04_robustheit_und_audit.png",
        ]))

    manifest = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "dry_run": args.dry_run,
        "config": str(cfg_path),
        "config_sha256": _sha256_file(cfg_path),
        "run_dir": str(run_dir),
        "binaries": {
            "python_base": py_base,
            "python_analysis": py_ana,
            "rscript": rscript,
            "embed_provider": args.embed_provider,
            "parallel_models": bool(args.parallel_models),
            "ollama_reachable": ollama_ok,
        },
        "steps_requested": steps,
        "executions": [],
    }

    if args.dry_run:
        manifest["executions"] = [
            {"step": s_name, "command": cmd, "expected_outputs": [str(p) for p in outs], "status": "planned"}
            for s_name, cmd, outs in plan_cmds
        ]
        mpath = run_dir / "run_manifest.json"
        mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(manifest, ensure_ascii=False, indent=2))
        return 0

    def _run_single_step(s_name: str, cmd: list[str], outs: list[Path], tag: str = "RUN") -> tuple[dict, int]:
        print(f"[{tag}] {s_name}", flush=True)
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), capture_output=True, text=True, encoding="utf-8", errors="replace")
        dt = round(time.time() - t0, 2)
        out_hashes = {}
        for p in outs:
            if p.is_file():
                out_hashes[str(p)] = _sha256_file(p)
        entry = {
            "step": s_name,
            "command": cmd,
            "returncode": proc.returncode,
            "duration_s": dt,
            "outputs_sha256": out_hashes,
        }
        if proc.returncode != 0:
            entry["stderr_tail"] = (proc.stderr or "")[-800:]
            print(f"[FAIL] {s_name} (rc={proc.returncode}, {dt}s)\n{entry['stderr_tail']}", file=sys.stderr, flush=True)
        else:
            print(f"[OK] {s_name} ({dt}s)", flush=True)
        return entry, proc.returncode

    idx = 0
    n_cmds = len(plan_cmds)
    while idx < n_cmds:
        s_name, cmd, outs = plan_cmds[idx]
        if args.parallel_models and s_name.startswith("extract:"):
            parts = s_name.split(":", 2)
            corp_lbl = parts[1] if len(parts) >= 2 else ""
            group: list[tuple[str, list[str], list[Path]]] = []
            while idx < n_cmds:
                gn, gc, go = plan_cmds[idx]
                gp = gn.split(":", 2)
                if gn.startswith("extract:") and (gp[1] if len(gp) >= 2 else "") == corp_lbl:
                    group.append((gn, gc, go))
                    idx += 1
                else:
                    break
            if len(group) > 1:
                with ThreadPoolExecutor(max_workers=len(group)) as pool:
                    futures = [pool.submit(_run_single_step, gn, gc, go, "RUN-PAR") for gn, gc, go in group]
                    results = [f.result() for f in futures]
                failed_rc = 0
                for entry, rc in results:
                    manifest["executions"].append(entry)
                    if rc != 0 and failed_rc == 0:
                        failed_rc = rc
                if failed_rc != 0:
                    (run_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    return failed_rc
                continue
            entry, rc = _run_single_step(*group[0])
            manifest["executions"].append(entry)
            if rc != 0:
                (run_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                return rc
            continue

        entry, rc = _run_single_step(s_name, cmd, outs)
        manifest["executions"].append(entry)
        if rc != 0:
            (run_dir / "run_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            return rc
        idx += 1

    mpath = run_dir / "run_manifest.json"
    mpath.write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"FERTIG! Manifest: {mpath}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
