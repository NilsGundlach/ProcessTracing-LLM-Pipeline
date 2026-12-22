"""Unit-Tests fuer Architektur-Refactoring (Pakete A, B, C)."""
from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.clean import verify_and_clean_evidences
from pipeline.config_loader import load_config
from pipeline.extraction import checkpoint_dir_for


REPO_ROOT = Path(__file__).resolve().parent.parent


def _ev(ev_id: str, src: str, unit: str, phase: str, direction: str, quote: str, tt: str = "Hoop") -> dict:
    return {
        "evidence_id": ev_id,
        "source_id": src,
        "source_citation": f"{src}, p. 1",
        "case_unit": unit,
        "phase": phase,
        "source_node": "3_Elitenkooptation_Spaltung",
        "target_node": "4_Governance_Substitution",
        "test_type": tt,
        "mechanism_direction": direction,
        "evidence_quote": quote,
        "rule_flags": {"governance_not_violence": True},
        "verified_by_human": False,
    }


class TestRefactorPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(REPO_ROOT / "config" / "sahel_study_symmetric.json")

    def test_checkpoint_dir_for_short_and_long_stems(self):
        short_out = Path("/tmp/candidates.json")
        self.assertEqual(checkpoint_dir_for(short_out).name, ".candidates_checkpoints")

        long_stem = "VERY_LONG_APA_FILENAME_" + ("X" * 80)
        long_out = Path(f"/tmp/{long_stem}.json")
        chk = checkpoint_dir_for(long_out)
        self.assertTrue(chk.name.startswith(".chk_"))
        self.assertEqual(len(chk.name), len(".chk_") + 12)

    def test_cli_analyze_and_audit_write_utf8_no_bom(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            ev = _ev("E1", "S1", "Zentralmali", "2017-2020", "stuetzt_H1", "State corruption and local chiefs replaced governance.")
            ev["verified_by_human"] = True
            in_j = p / "ver.json"
            in_j.write_text(json.dumps({"source_document": "t", "evidences": [ev]}), encoding="utf-8")

            out_rep = p / "rep.json"
            out_aud = p / "aud.json"
            r1 = subprocess.run(
                [sys.executable, str(REPO_ROOT / "cli.py"), "--config", str(REPO_ROOT / "config" / "sahel_study_symmetric.json"),
                 "analyze", "--input", str(in_j), "--alpha", "0.7", "--output", str(out_rep)],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            r2 = subprocess.run(
                [sys.executable, str(REPO_ROOT / "cli.py"), "--config", str(REPO_ROOT / "config" / "sahel_study_symmetric.json"),
                 "audit-corpus", "--input", str(in_j), "--output", str(out_aud)],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            self.assertEqual(r1.returncode, 0, r1.stderr)
            self.assertEqual(r2.returncode, 0, r2.stderr)
            for fp in (out_rep, out_aud):
                raw = fp.read_bytes()
                self.assertFalse(raw.startswith(b"\xff\xfe"))
                self.assertFalse(raw.startswith(b"\xef\xbb\xbf"))
                parsed = json.loads(raw.decode("utf-8"))
                self.assertIsInstance(parsed, dict)

    def test_verify_rules_filters_regex_and_echo_dedup(self):
        qa = dict(self.cfg.qa_settings)
        qa["exclude_source_prefixes"] = ["DUP_"]
        qa["regex_exclusion_rules"] = [
            {
                "name": "exclude_internal_only",
                "case_unit": "Zentralmali",
                "match_regex": r"\binternal_only_token\b",
                "unless_regex": r"\bborder_token\b",
            }
        ]
        cfg_r = self.cfg.model_copy(update={"qa_settings": qa})

        def _mock_embed(texts):
            rows = []
            for t in texts:
                if "echo_twin" in t:
                    v = np.array([1.0, 0.0, 0.0], dtype=np.float32)
                elif "distinct_a" in t:
                    v = np.array([0.0, 1.0, 0.0], dtype=np.float32)
                else:
                    v = np.array([0.0, 0.0, 1.0], dtype=np.float32)
                rows.append(v)
            return np.vstack(rows)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            evs = [
                _ev("1", "SRC_A", "Zentralmali", "2017-2020", "stuetzt_H1", "echo_twin quote one"),
                _ev("2", "SRC_B", "Zentralmali", "2017-2020", "stuetzt_H1", "echo_twin paraphrased", tt="Smoking_Gun"),
                _ev("3", "DUP_1", "Zentralmali", "2017-2020", "stuetzt_H1", "distinct_a excluded prefix"),
                _ev("4", "SRC_C", "Zentralmali", "2017-2020", "stuetzt_H1", "internal_only_token text"),
                _ev("5", "SRC_D", "Zentralmali", "2017-2020", "stuetzt_H1", "internal_only_token and border_token kept"),
                _ev("6", "SRC_E", "Andere_Region_Kontext", "2017-2020", "stuetzt_H1", "outside unit"),
            ]
            in_j = p / "q2.json"
            in_j.write_text(json.dumps({"source_document": "q2", "evidences": evs}), encoding="utf-8")

            res = verify_and_clean_evidences(
                cfg_r, in_j, p / "ver.json",
                mark_verified=False,
                echo_dedup_threshold=0.95,
                embed_fn=_mock_embed,
            )
            self.assertEqual(res["kept_count"], 2)  # #2 (Smoking_Gun wins echo cluster) + #5 (unless_regex)
            self.assertEqual(res["removed"]["excluded_source_prefix"], 1)
            self.assertEqual(res["removed"]["rule:exclude_internal_only"], 1)
            self.assertEqual(res["removed"]["outside_target_unit"], 1)
            self.assertEqual(res["removed"]["cross_study_echo_dup"], 1)
            out_data = json.loads((p / "ver.json").read_text(encoding="utf-8"))
            # Sicherheitsriegel: verified_by_human bleibt False!
            self.assertTrue(all(not e["verified_by_human"] for e in out_data["evidences"]))
            kept_ids = {e["evidence_id"] for e in out_data["evidences"]}
            self.assertEqual(kept_ids, {"2", "5"})

    def test_run_study_dry_run_creates_manifest(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = Path(td) / "dry"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "run_study.py"),
                 "--config", str(REPO_ROOT / "config" / "sahel_study_symmetric.json"),
                 "--run-dir", str(out_dir),
                 "--corpora", "03_hum=runs/sahel_v3/03_humanitarian_primary/quorum2.json",
                 "--steps", "verify,audit,analyze,cluster,r_bayes,blind_review",
                 "--dry-run"],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            mf = out_dir / "run_manifest.json"
            self.assertTrue(mf.is_file())
            data = json.loads(mf.read_text(encoding="utf-8"))
            self.assertTrue(data["dry_run"])
            self.assertGreaterEqual(len(data["executions"]), 5)

    def test_sahel_final_config_and_inner_mali_rule(self):
        cfg_final = load_config(REPO_ROOT / "config" / "sahel_final.json")
        self.assertEqual(cfg_final.project_name, "sahel_mv1_final")
        rules = {r.name: r.likelihoods for r in cfg_final.bayesian.absence_rules}
        self.assertEqual(
            rules["missing_governance_substitution"],
            {"H1_rein": 0.2, "H2_rein": 0.85, "H1xH2_interaktion": 0.3},
        )
        self.assertEqual(
            rules["missing_h2_spillover"],
            {"H1_rein": 0.85, "H2_rein": 0.2, "H1xH2_interaktion": 0.3},
        )

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            e_inner = _ev(
                "H2_INNER", "SRC_1", "Zentralmali", "2017-2020", "stuetzt_H2",
                "Avec l'implication des leaders locaux, Kidal passe actuellement pour la région la plus calme.",
            )
            e_inner["source_node"] = "H2_Exogener_Spillover"
            e_inner["target_node"] = "5_Territoriale_Gewaltkonkurrenz"
            e_inner.pop("rule_flags", None)

            e_cross = _ev(
                "H2_CROSS", "SRC_2", "Zentralmali", "2012-2016", "stuetzt_H2",
                "Following NATO's bombing of Libya, fighters moved from Northern Mali into Mopti.",
            )
            e_cross["source_node"] = "H2_Exogener_Spillover"
            e_cross["target_node"] = "5_Territoriale_Gewaltkonkurrenz"
            e_cross.pop("rule_flags", None)

            in_j = p / "q2.json"
            in_j.write_text(json.dumps({"source_document": "q2", "evidences": [e_inner, e_cross]}), encoding="utf-8")
            res = verify_and_clean_evidences(cfg_final, in_j, p / "ver.json", mark_verified=False)
            self.assertEqual(res["kept_count"], 1)
            self.assertEqual(res["removed"]["rule:inner_mali_as_h2"], 1)
            kept = json.loads((p / "ver.json").read_text(encoding="utf-8"))["evidences"]
            self.assertEqual([e["evidence_id"] for e in kept], ["H2_CROSS"])

    def test_run_study_dry_run_extract_and_merge_planned(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src_dir = base / "corpus1"
            src_dir.mkdir()
            out_dir = base / "dry"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "run_study.py"),
                 "--config", str(REPO_ROOT / "config" / "sahel_final.json"),
                 "--run-dir", str(out_dir),
                 "--corpora", f"c1={src_dir}",
                 "--steps", "extract,merge,verify,audit,analyze,cluster,r_bayes,blind_review",
                 "--models", "qwen38s=Qwen38.S", "openai_oss=OpenAI",
                 "--embed-merge", "--delay", "1.5", "--dry-run"],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            by_step = {e["step"]: e["command"] for e in data["executions"]}
            self.assertIn("extract:c1:qwen38s", by_step)
            self.assertIn("extract:c1:openai_oss", by_step)
            self.assertIn("--delay", by_step["extract:c1:qwen38s"])
            self.assertIn("1.5", by_step["extract:c1:qwen38s"])
            self.assertIn("merge:c1", by_step)
            merge_cmd = by_step["merge:c1"]
            self.assertIn("--embed-merge", merge_cmd)
            self.assertTrue(any(a.startswith("qwen38s=") and a.endswith("qwen38s_combined.json") for a in merge_cmd))
            self.assertTrue(any(a.startswith("openai_oss=") and a.endswith("openai_oss_combined.json") for a in merge_cmd))
            self.assertIn("verify:c1", by_step)
            self.assertIn("blind_review", by_step)
            self.assertIn("--sources-dir", by_step["blind_review"])
            self.assertIn(str(src_dir.resolve()), by_step["blind_review"])

    def test_resume_reuses_completed_document_without_checkpoints(self):
        from unittest.mock import patch
        from pipeline.extraction import run_source_extraction
        from pipeline.models import CaseExtractionBatch

        batch = CaseExtractionBatch(source_document="doc.md", evidences=[])
        source_text = "Empirical evidence statement for resume testing. " * 20
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            src = p / "doc.md"
            out = p / "doc.json"
            src.write_text(source_text, encoding="utf-8")
            with patch("pipeline.extraction.extract_with_retry", return_value=batch):
                r1 = run_source_extraction(
                    self.cfg, src, out, provider="kiconnect", model="Qwen38.S",
                    delay_s=0, resume=True, keep_checkpoints=False, write_review=False,
                )
            self.assertEqual(r1["cached_chunks"], 0)
            self.assertTrue(out.is_file())
            self.assertFalse((out.parent / ".doc_checkpoints").exists())

            with patch("pipeline.extraction.extract_with_retry", side_effect=AssertionError("should not re-extract")):
                r2 = run_source_extraction(
                    self.cfg, src, out, provider="kiconnect", model="Qwen38.S",
                    delay_s=0, resume=True, keep_checkpoints=False, write_review=False,
                )
            self.assertEqual(r2["cached_chunks"], 1)
            self.assertEqual(r2["evidence_count"], 0)
            self.assertEqual(r2["failed_chunks"], [])

    def test_run_study_parallel_models_flag_in_dry_run(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src_dir = base / "corpus1"
            src_dir.mkdir()
            out_dir = base / "dry"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "run_study.py"),
                 "--config", str(REPO_ROOT / "config" / "sahel_final.json"),
                 "--run-dir", str(out_dir),
                 "--corpora", f"c1={src_dir}",
                 "--steps", "extract,merge",
                 "--models", "m1=A", "m2=B",
                 "--parallel-models", "--dry-run"],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            self.assertTrue(data["binaries"]["parallel_models"])
            steps = [e["step"] for e in data["executions"]]
            self.assertEqual(steps, ["extract:c1:m1", "extract:c1:m2", "merge:c1"])


if __name__ == "__main__":
    unittest.main()
