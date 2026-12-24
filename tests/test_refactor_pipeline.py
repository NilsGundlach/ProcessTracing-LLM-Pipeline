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

    def test_kiconnect_mistral_omits_chat_template_kwargs(self):
        from unittest.mock import patch
        from pipeline.llm_client import extract_with_retry
        from pipeline.models import CaseExtractionBatch

        cfg_final = load_config(REPO_ROOT / "config" / "sahel_final.json")
        dummy = CaseExtractionBatch(source_document="doc.md", evidences=[])
        env = {"KICONNECT_BASE_URL": "https://example.invalid/api/v1", "KICONNECT_API_KEY": "test-key"}
        with patch.dict("os.environ", env, clear=False), patch(
            "pipeline.llm_client._call_openai_compatible", return_value=dummy
        ) as mock_call:
            extract_with_retry(
                cfg_final, "Empirical excerpt.", "doc.md",
                provider="kiconnect", model="inferenz-mistral-small-4-119b", max_retries=0,
            )
            self.assertEqual(mock_call.call_count, 1)
            kw = mock_call.call_args.kwargs
            self.assertFalse(kw["no_thinking"])
            self.assertIsNone(kw["chat_template_kwargs"])
            self.assertTrue(kw["use_response_format"])

            extract_with_retry(
                cfg_final, "Empirical excerpt.", "doc.md",
                provider="kiconnect", model="Qwen38.S", max_retries=0,
            )
            self.assertEqual(mock_call.call_count, 2)
            kw_q = mock_call.call_args.kwargs
            self.assertEqual(kw_q["chat_template_kwargs"], {"enable_thinking": False})

    def test_resume_does_not_skip_document_with_failed_chunks(self):
        from unittest.mock import patch
        from pipeline.extraction import run_source_extraction
        from pipeline.models import CaseExtractionBatch

        batch = CaseExtractionBatch(source_document="doc.md", evidences=[])
        source_text = "Empirical evidence statement for failed-chunk resume testing. " * 20
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            src = p / "doc.md"
            out = p / "doc.json"
            src.write_text(source_text, encoding="utf-8")

            with patch("pipeline.extraction.extract_with_retry", side_effect=RuntimeError("HTTP 400")):
                r1 = run_source_extraction(
                    self.cfg, src, out, provider="kiconnect", model="inferenz-mistral-small-4-119b",
                    delay_s=0, resume=True, keep_checkpoints=False, write_review=False,
                )
            self.assertEqual(len(r1["failed_chunks"]), 1)
            meta1 = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta1["failed_chunks_count"], 1)

            with patch("pipeline.extraction.extract_with_retry", return_value=batch) as mock_ext:
                r2 = run_source_extraction(
                    self.cfg, src, out, provider="kiconnect", model="inferenz-mistral-small-4-119b",
                    delay_s=0, resume=True, keep_checkpoints=False, write_review=False,
                )
            self.assertEqual(mock_ext.call_count, 1)
            self.assertEqual(r2["failed_chunks"], [])
            meta2 = json.loads(out.with_suffix(".meta.json").read_text(encoding="utf-8"))
            self.assertEqual(meta2["failed_chunks_count"], 0)

    def test_extract_with_retry_retries_transient_invalid_json(self):
        from unittest.mock import patch

        from pipeline.llm_client import extract_with_retry
        from pipeline.models import CaseExtractionBatch

        cfg_final = load_config(REPO_ROOT / "config" / "sahel_final.json")
        dummy = CaseExtractionBatch(source_document="doc.md", evidences=[])
        env = {"KICONNECT_BASE_URL": "https://example.invalid/api/v1", "KICONNECT_API_KEY": "test-key"}
        with patch.dict("os.environ", env, clear=False), patch(
            "pipeline.llm_client.time.sleep"
        ) as mock_sleep, patch(
            "pipeline.llm_client._call_openai_compatible",
            side_effect=[ValueError("Ungültiges JSON in Modellantwort: Expecting value"), dummy],
        ) as mock_call:
            res = extract_with_retry(
                cfg_final, "Empirical excerpt.", "doc.md",
                provider="kiconnect", model="Qwen38.S", max_retries=3,
            )
            self.assertEqual(mock_call.call_count, 2)
            self.assertEqual(mock_sleep.call_count, 1)
            self.assertEqual(res.evidences, [])

    def test_validate_items_accepts_empty_json_object(self):
        from pipeline.llm_client import _validate_items_individually

        res = _validate_items_individually("{}", "doc.md", self.cfg)
        self.assertEqual(res.source_document, "doc.md")
        self.assertEqual(res.evidences, [])

    def test_merge_majority_drops_unit_and_direction_ties_symmetrically(self):
        from pipeline.merge import merge_evidence_batches

        cfg_final = load_config(REPO_ROOT / "config" / "sahel_final.json")
        quote = "Militants displaced villagers across the border area in Mopti."

        def _make(eid, unit, direction):
            return {
                "evidence_id": eid,
                "case_unit": unit,
                "phase": "2017-2020",
                "source_node": "1_Selektive_Allokation",
                "target_node": "2_Legitimitaetserosion",
                "test_type": "Hoop",
                "mechanism_direction": direction,
                "evidence_quote": quote,
                "source_citation": "Test 2020, p. 1",
                "source_id": "TEST20",
                "verified_by_human": False,
            }

        cases = [
            (
                "unit_tie",
                [
                    ("m1", [_make("E1", "Zentralmali", "stuetzt_H1")]),
                    ("m2", [_make("E2", "Andere_Region_Kontext", "stuetzt_H1")]),
                ],
            ),
            (
                "dir_tie",
                [
                    ("m1", [_make("E1", "Zentralmali", "stuetzt_H1")]),
                    ("m2", [_make("E2", "Zentralmali", "stuetzt_H2")]),
                ],
            ),
            (
                "three_way_split",
                [
                    ("m1", [_make("E1", "Zentralmali", "stuetzt_H1")]),
                    ("m2", [_make("E2", "Zentralmali", "stuetzt_H2")]),
                    ("m3", [_make("E3", "Andere_Region_Kontext", "stuetzt_H1")]),
                ],
            ),
        ]
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            for cname, coders in cases:
                inputs = []
                for lbl, evs in coders:
                    p = base / f"{cname}_{lbl}.json"
                    p.write_text(json.dumps({"source_document": lbl, "evidences": evs}), encoding="utf-8")
                    inputs.append((lbl, p))
                st = merge_evidence_batches(
                    cfg_final, inputs, base / f"{cname}_out.json",
                    min_coders=2, conflict_policy="majority",
                )
                self.assertEqual(st["merged_count"], 0, cname)
                self.assertEqual(st["filtered_by_tie"], 1, cname)

    def test_merge_majority_keeps_unit_dir_quorum_with_conservative_test_type(self):
        from pipeline.merge import merge_evidence_batches

        cfg_final = load_config(REPO_ROOT / "config" / "sahel_final.json")
        quote = "Katiba Macina mediated land disputes in Mopti after courts withdrew."

        def _make(eid, tt):
            return {
                "evidence_id": eid,
                "case_unit": "Zentralmali",
                "phase": "2017-2020",
                "source_node": "3_Elitenkooptation_Spaltung",
                "target_node": "4_Governance_Substitution",
                "test_type": tt,
                "mechanism_direction": "stuetzt_H1",
                "evidence_quote": quote,
                "source_citation": "Test 2020, p. 2",
                "source_id": "TEST20",
                "rule_flags": {"governance_not_violence": True},
                "rule_flag_checked": True,
                "verified_by_human": False,
            }

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            pa = base / "a.json"
            pb = base / "b.json"
            pa.write_text(json.dumps({"source_document": "a", "evidences": [_make("E1", "Smoking_Gun")]}), encoding="utf-8")
            pb.write_text(json.dumps({"source_document": "b", "evidences": [_make("E2", "Hoop")]}), encoding="utf-8")
            for idx, order in enumerate(([("m1", pa), ("m2", pb)], [("m1", pb), ("m2", pa)])):
                out_p = base / f"out_{idx}.json"
                st = merge_evidence_batches(
                    cfg_final, order, out_p, min_coders=2, conflict_policy="majority",
                )
                self.assertEqual(st["merged_count"], 1)
                self.assertEqual(st["filtered_by_tie"], 0)
                evs = json.loads(out_p.read_text(encoding="utf-8"))["evidences"]
                self.assertEqual(evs[0]["test_type"], "Hoop")

    def test_merge_preserves_rationale_quote_source_and_multi_entry_diffs(self):
        from pipeline.merge import merge_evidence_batches

        cfg_final = load_config(REPO_ROOT / "config" / "sahel_final.json")
        quote = "FDS arrested villagers arbitrarily during counter-terrorism raids."

        def _make(eid, src_n, tgt_n, direction, note=None):
            return {
                "evidence_id": eid,
                "case_unit": "Diffa",
                "phase": "2017-2020",
                "source_node": src_n,
                "target_node": tgt_n,
                "test_type": "Hoop",
                "mechanism_direction": direction,
                "evidence_quote": quote,
                "source_citation": "Test 2020, p. 3",
                "source_id": "TEST20",
                "ambiguity_note": note,
                "verified_by_human": False,
            }

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            p_oss = base / "oss.json"
            p_qwen = base / "qwen.json"
            p_oss.write_text(
                json.dumps({"source_document": "o", "evidences": [
                    _make("E1", "H3_Staatliche_Repression", "5_Territoriale_Gewaltkonkurrenz", "ambivalent_oder_gegenbeleg", None)
                ]}),
                encoding="utf-8",
            )
            p_qwen.write_text(
                json.dumps({"source_document": "q", "evidences": [
                    _make("E2", "H3_Staatliche_Repression", "5_Territoriale_Gewaltkonkurrenz", "ambivalent_oder_gegenbeleg", "Klare Repressionsbegruendung.")
                ]}),
                encoding="utf-8",
            )
            out_cons = base / "out_cons.json"
            merge_evidence_batches(
                cfg_final, [("openai_oss", p_oss), ("qwen38s", p_qwen)],
                out_cons, min_coders=2, conflict_policy="majority",
            )
            note_c = json.loads(out_cons.read_text(encoding="utf-8"))["evidences"][0]["ambiguity_note"]
            self.assertIn("Zitat=qwen38s", note_c)
            self.assertIn("qwen38s (Konsens): Klare Repressionsbegruendung.", note_c)
            self.assertIn("openai_oss (Konsens): (keine separate Textbegründung gespeichert)", note_c)

            p_mis = base / "mis.json"
            p_mis.write_text(
                json.dumps({"source_document": "m", "evidences": [
                    _make("E3", "H2_Exogener_Spillover", "5_Territoriale_Gewaltkonkurrenz", "stuetzt_H2", "Spillover."),
                    _make("E4", "H3_Staatliche_Repression", "5_Territoriale_Gewaltkonkurrenz", "ambivalent_oder_gegenbeleg", "Doppel."),
                ]}),
                encoding="utf-8",
            )
            out_maj = base / "out_maj.json"
            merge_evidence_batches(
                cfg_final, [("openai_oss", p_oss), ("qwen38s", p_qwen), ("mistral_small4", p_mis)],
                out_maj, min_coders=2, conflict_policy="majority",
            )
            note_m = json.loads(out_maj.read_text(encoding="utf-8"))["evidences"][0]["ambiguity_note"]
            self.assertIn("Mehrheitskonsolidierung 3/3", note_m)
            self.assertIn("mistral_small4=H2_Exogener_Spillover/H3_Staatliche_Repression", note_m)
            self.assertIn("Zitat=mistral_small4", note_m)
            self.assertIn("mistral_small4 (Mehrheit): Spillover. / Doppel.", note_m)
            self.assertIn("qwen38s (Mehrheit): Klare Repressionsbegruendung.", note_m)

            p_empty = base / "empty.json"
            p_empty.write_text(json.dumps({"source_document": "e", "evidences": []}), encoding="utf-8")
            out_miss = base / "out_miss.json"
            merge_evidence_batches(
                cfg_final, [("alpha_llm", p_oss), ("beta_llm", p_qwen), ("gamma_llm", p_empty)],
                out_miss, min_coders=2, conflict_policy="majority",
            )
            note_miss = json.loads(out_miss.read_text(encoding="utf-8"))["evidences"][0]["ambiguity_note"]
            self.assertIn("Fehlend=gamma_llm", note_miss)
            self.assertIn("gamma_llm (Nicht extrahiert): (Zitat von diesem Modell nicht extrahiert)", note_miss)

    def test_blind_review_parses_majority_header_and_quote_winner(self):
        from pipeline.blind_review import parse_ambiguity_note

        note = (
            "[Mehrheitskonsolidierung 2/3 (mistral_small4, openai_oss, qwen38s): "
            "source_node: mistral_small4=H2_Exogener_Spillover/H3_Staatliche_Repression "
            "vs. openai_oss=H3_Staatliche_Repression vs. qwen38s=H3_Staatliche_Repression | "
            "Zitat=qwen38s] | qwen38s: FDS-Uebergriffe dokumentiert."
        )
        rationale, winner, votes = parse_ambiguity_note(note)
        self.assertEqual(rationale, "qwen38s: FDS-Uebergriffe dokumentiert.")
        self.assertEqual(winner, "Qwen38.S")
        self.assertEqual(votes[0]["field"], "Quorum (Mehrheit)")
        self.assertIn("2/3", votes[0]["detail"])
        self.assertEqual(votes[1]["field"], "Startknoten")
        self.assertIn("Mistral Small 4: H2_Exogener_Spillover/H3_Staatliche_Repression", votes[1]["detail"])

    def test_blind_review_find_md_distinguishes_hrw_18a_from_hrw_16(self):
        from pipeline.blind_review import find_md

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            p16 = base / "HRW_16_HRW (2016) -- Mali Abuses spread south [RW-1401601].md"
            p18 = base / "HRW_18a_HRW (2018) -- Avant nous etions des freres [RW-2906413].md"
            p16.write_text("en", encoding="utf-8")
            p18.write_text("fr", encoding="utf-8")
            hit = find_md(
                [p16, p18],
                "02_policy_thinktank",
                "HRW_18a_HRW_2018_--_Avant_nous_etions_des_freres_RW-2906413",
            )
            self.assertEqual(hit, p18)

    def test_blind_review_xai_rationales_and_missing_models_domain_agnostic(self):
        from pipeline.blind_review import parse_ambiguity_note, parse_xai_rationales

        note = (
            "[Mehrheitskonsolidierung 2/3 (alpha_llm, beta_llm, delta_llm): "
            "mechanism_direction: alpha_llm=H1 vs. beta_llm=H1 vs. delta_llm=H2 | "
            "Fehlend=gamma_llm | Zitat=alpha_llm] | "
            "alpha_llm (Mehrheit): Grund A. || "
            "delta_llm (Abweichung): Alternative Sicht. || "
            "gamma_llm (Nicht extrahiert): (Zitat von diesem Modell nicht extrahiert)"
        )
        rationale, winner, votes = parse_ambiguity_note(note)
        self.assertEqual(winner, "Alpha Llm")
        self.assertTrue(any(v["field"] == "Nicht extrahiert" and "Gamma Llm" in v["detail"] for v in votes))
        parsed = parse_xai_rationales(rationale)
        self.assertEqual(len(parsed), 3)
        self.assertEqual([(p["model"], p["role"]) for p in parsed], [
            ("Alpha Llm", "Mehrheit"),
            ("Delta Llm", "Abweichung"),
            ("Gamma Llm", "Nicht extrahiert"),
        ])

    def test_llm_schema_and_prompt_enforce_xai_rationale_generically(self):
        from pipeline.llm_client import build_json_schema_from_config, build_prompt_from_config
        from pipeline.models import ProcessEvidence

        schema = build_json_schema_from_config(self.cfg)
        pe_def = schema["$defs"]["ProcessEvidence"]
        self.assertIn("ambiguity_note", pe_def["required"])
        self.assertEqual(pe_def["properties"]["ambiguity_note"]["type"], "string")
        self.assertGreaterEqual(pe_def["properties"]["ambiguity_note"]["minLength"], 20)

        prompt = build_prompt_from_config(self.cfg, "Example.", "doc.md")
        self.assertIn("XAI-Begründungspflicht", prompt)

        ev = ProcessEvidence(
            evidence_id="COMPAT-1",
            case_unit=self.cfg.case_units[0],
            phase=self.cfg.phases[0],
            source_node=self.cfg.allowed_edges[0][0],
            target_node=self.cfg.allowed_edges[0][1],
            test_type=self.cfg.test_types[0],
            mechanism_direction=self.cfg.mechanism_directions[0],
            evidence_quote="Legacy quote without rationale remains loadable.",
            source_citation="Legacy 2020, p. 1",
            ambiguity_note=None,
        )
        self.assertIsNone(ev.ambiguity_note)

    def test_workbench_generates_generic_html_with_seed_and_links(self):
        from pipeline.workbench import generate_workbench

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg_dict = self.cfg.model_dump(mode="json")
            cfg_path = base / "generic_cfg.json"
            cfg_path.write_text(json.dumps(cfg_dict, ensure_ascii=False), encoding="utf-8")

            src_dir = base / "sources" / "corpus_a"
            src_dir.mkdir(parents=True)
            md_file = src_dir / "DOC01_Test_Study_2020.md"
            md_file.write_text(
                "**[Originalseite 4]**\nLead context sentence. "
                "The causal quote appears right here with details. </script> trailing text.",
                encoding="utf-8",
            )
            pdf_file = src_dir / "DOC01_Test_Study_2020.pdf"
            pdf_file.write_bytes(b"%PDF-1.4\n")

            e0, e1 = self.cfg.allowed_edges[0]
            e2, e3 = self.cfg.allowed_edges[-1]
            ev1 = {
                "evidence_id": "WB-001",
                "source_id": "DOC01_Test_Study_2020",
                "case_unit": self.cfg.case_units[0],
                "phase": self.cfg.phases[0],
                "source_node": e0,
                "target_node": e1,
                "test_type": self.cfg.test_types[0],
                "mechanism_direction": self.cfg.mechanism_directions[0],
                "evidence_quote": "The causal quote appears right here with details. </script>",
                "source_citation": "Author 2020, p. 4",
                "ambiguity_note": (
                    "[Mehrheitskonsolidierung 2/3 (alpha_llm, beta_llm, gamma_llm): "
                    "mechanism_direction: alpha_llm=H1 vs. beta_llm=H1 vs. gamma_llm=H2 | "
                    "Zitat=alpha_llm] | alpha_llm (Mehrheit): Grund A. || "
                    "gamma_llm (Abweichung): Alternative Sicht."
                ),
            }
            ev2 = {
                "evidence_id": "WB-002",
                "source_id": "DOC01_Test_Study_2020",
                "case_unit": self.cfg.case_units[0],
                "phase": self.cfg.phases[0],
                "source_node": e2,
                "target_node": e3,
                "test_type": self.cfg.test_types[0],
                "mechanism_direction": self.cfg.mechanism_directions[-1],
                "evidence_quote": "Second quote for exclusion seed verification.",
                "source_citation": "Author 2020, p. 4",
                "ambiguity_note": "[Konsens: alpha_llm, beta_llm | Zitat=alpha_llm] | alpha_llm (Konsens): Einig.",
            }
            corp_json = base / "corpus_a" / "quorum2_verified.json"
            corp_json.parent.mkdir(parents=True)
            corp_json.write_text(json.dumps({"evidences": [ev2, ev1]}, ensure_ascii=False), encoding="utf-8")

            # Zweites Korpus mit identischer evidence_id WB-001 zur Prüfung auf Kollisionsfreiheit
            ev1_b = dict(ev1)
            ev1_b["evidence_quote"] = "Distinct quote in corpus_b sharing WB-001."
            corp_b_json = base / "corpus_b" / "quorum2_verified.json"
            corp_b_json.parent.mkdir(parents=True)
            corp_b_json.write_text(json.dumps({"evidences": [ev1_b]}, ensure_ascii=False), encoding="utf-8")

            seed_csv = base / "blind_review_ausgefuellt.csv"
            seed_csv.write_text(
                "\ufeffreview_nr;evidence_id;schicht;korpus;human_region;human_phase;human_kante;human_richtung;human_testtyp;human_notiz;llm_region;llm_phase;llm_kante;llm_richtung;llm_testtyp\n"
                f"BR-01;WB-001;Zufall;corpus_a;{self.cfg.case_units[0]};{self.cfg.phases[0]};{e0} -> {e1};{self.cfg.mechanism_directions[0]};{self.cfg.test_types[0]};Geprueft;{self.cfg.case_units[0]};{self.cfg.phases[0]};{e0} -> {e1};{self.cfg.mechanism_directions[0]};{self.cfg.test_types[0]}\n"
                f"BR-02;WB-002;Zufall;corpus_a;Unklar;Unklar;;AUSSCHLIESSEN;Unklar;Kein Beleg;{self.cfg.case_units[0]};{self.cfg.phases[0]};{e2} -> {e3};{self.cfg.mechanism_directions[-1]};{self.cfg.test_types[0]}\n",
                encoding="utf-8",
            )

            out_dir = base / "wb_out"
            res = generate_workbench(
                cfg_path,
                [f"corpus_a={corp_json}", f"corpus_b={corp_b_json}"],
                out_dir,
                sources_dirs=[str(base / "sources")],
                blind_review_csv=seed_csv,
            )
            self.assertEqual(res["items"], 3)
            self.assertEqual(res["md_links"], 3)
            self.assertEqual(res["pdf_links"], 3)
            self.assertEqual(res["seeded_count"], 2)
            html = Path(res["html_path"]).read_text(encoding="utf-8")
            self.assertIn("Evidenz-Workbench", html)
            self.assertIn("Konzeptbaum-Navigator", html)
            self.assertIn("<\\/script>", html)
            self.assertIn('"uid": "corpus_a::WB-001"', html)
            self.assertIn('"uid": "corpus_b::WB-001"', html)
            self.assertIn('"status": "freigegeben"', html)
            self.assertIn('"status": "ausgeschlossen"', html)
            self.assertIn("✎ Modifizieren", html)
            self.assertIn("change_reason", html)
            self.assertIn("change_log", html)
            self.assertIn("diff-box", html)
            self.assertIn("btn-export-audit", html)
            self.assertIn("f-modified", html)
            self.assertIn("human_zitat", html)
            self.assertLess(html.index('"id": "WB-001"'), html.index('"id": "WB-002"'))

    def test_apply_workbench_decisions_json_csv_and_validation(self):
        from pipeline.workbench import apply_workbench_decisions

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            e0, e1 = self.cfg.allowed_edges[0]
            e2, e3 = self.cfg.allowed_edges[-1]
            u0 = self.cfg.case_units[0]
            p0 = self.cfg.phases[0]
            t0 = self.cfg.test_types[0]
            d0 = self.cfg.mechanism_directions[0]
            d1 = self.cfg.mechanism_directions[-1]

            in_json = base / "corpus_a" / "quorum2_verified.json"
            in_json.parent.mkdir(parents=True)
            in_json.write_text(
                json.dumps({
                    "source_document": "corpus_a",
                    "evidences": [
                        {
                            "evidence_id": "EV-1",
                            "source_id": "S1",
                            "case_unit": u0,
                            "phase": p0,
                            "source_node": e0,
                            "target_node": e1,
                            "test_type": t0,
                            "mechanism_direction": d0,
                            "evidence_quote": "Original LLM quote one.",
                            "source_citation": "S1 2020, p. 1",
                            "ambiguity_note": "[Konsens: a, b] | a: Ok.",
                        },
                        {
                            "evidence_id": "EV-2",
                            "source_id": "S2",
                            "case_unit": u0,
                            "phase": p0,
                            "source_node": e0,
                            "target_node": e1,
                            "test_type": t0,
                            "mechanism_direction": d0,
                            "evidence_quote": "Exclude this one.",
                            "source_citation": "S2 2020, p. 2",
                            "ambiguity_note": "[Konsens: a, b] | a: Ok.",
                        },
                        {
                            "evidence_id": "EV-3",
                            "source_id": "S3",
                            "case_unit": u0,
                            "phase": p0,
                            "source_node": e0,
                            "target_node": e1,
                            "test_type": t0,
                            "mechanism_direction": d0,
                            "evidence_quote": "Still open item.",
                            "source_citation": "S3 2020, p. 3",
                        },
                    ],
                }, ensure_ascii=False),
                encoding="utf-8",
            )

            # 1. JSON export round-trip
            wb_json = base / "evidenz_freigabe.json"
            wb_json.write_text(
                json.dumps({
                    "project_name": self.cfg.project_name,
                    "records": [
                        {
                            "evidence_id": "EV-1",
                            "korpus": "corpus_a",
                            "status": "freigegeben",
                            "change_reason": "Kante und Zitat im Volltext praezisiert",
                            "modified_at": "2026-12-24T14:20:00Z",
                            "change_log": [{"ts": "2026-12-24T14:20:00Z", "field": "kante", "from": f"{e0} -> {e1}", "to": f"{e2} -> {e3}"}],
                            "notiz": "Wichtig fuer Kap. 4",
                            "tags": "Kap4",
                            "overrides": {
                                "kante": f"{e2} -> {e3}",
                                "richtung": d1,
                                "zitat": "Corrected human quote one.",
                            },
                        },
                        {
                            "evidence_id": "EV-2",
                            "korpus": "corpus_a",
                            "status": "ausgeschlossen",
                            "change_reason": "Normative Empfehlung, kein empirischer Beleg",
                            "modified_at": "2026-12-24T14:21:00Z",
                            "overrides": {},
                        },
                    ],
                }, ensure_ascii=False),
                encoding="utf-8",
            )
            out_json = base / "curated_json.json"
            res = apply_workbench_decisions(self.cfg, in_json, wb_json, out_json, corpus_label="corpus_a")
            self.assertEqual(res["kept_count"], 1)
            self.assertEqual(res["approved_count"], 1)
            self.assertEqual(res["modified_count"], 1)
            self.assertEqual(res["excluded_count"], 1)
            self.assertEqual(res["omitted_not_approved"], 1)

            cur = json.loads(out_json.read_text(encoding="utf-8"))
            ev1_out = cur["evidences"][0]
            self.assertTrue(ev1_out["verified_by_human"])
            self.assertEqual(ev1_out["source_node"], e2)
            self.assertEqual(ev1_out["target_node"], e3)
            self.assertEqual(ev1_out["mechanism_direction"], d1)
            self.assertEqual(ev1_out["evidence_quote"], "Corrected human quote one.")
            self.assertIn("[Menschlich modifiziert (2026-12-24T14:20:00Z):", ev1_out["ambiguity_note"])
            self.assertIn("Kante und Zitat im Volltext praezisiert", ev1_out["ambiguity_note"])
            audit = json.loads(Path(res["audit_log_path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(audit["entries"]), 2)
            self.assertEqual(audit["entries"][0]["action"], "modified_and_approved")
            self.assertEqual(audit["entries"][1]["action"], "excluded")

            # 2. CSV export round-trip with keep_open=True
            wb_csv = base / "evidenz_workbench_status.csv"
            wb_csv.write_text(
                "\ufeffevidence_id;korpus;status;modified_by_human;changed_fields;change_summary;change_reason;modified_at;tags;notiz;"
                "llm_quelle;llm_seite;llm_region;llm_phase;llm_kante;llm_richtung;llm_testtyp;llm_zitat;"
                "human_quelle;human_seite;human_region;human_phase;human_kante;human_richtung;human_testtyp;human_zitat\n"
                f"EV-1;corpus_a;freigegeben;ja;zitat;zitat: old->new;Tippfehler;2026-12-24T14:22:00Z;;;S1 2020;1;{u0};{p0};{e0} -> {e1};{d0};{t0};old;;;;;;; ;CSV corrected quote.\n",
                encoding="utf-8",
            )
            out_csv = base / "curated_csv.json"
            res_csv = apply_workbench_decisions(self.cfg, in_json, wb_csv, out_csv, corpus_label="corpus_a", keep_open=True)
            self.assertEqual(res_csv["kept_count"], 3)
            self.assertEqual(res_csv["approved_count"], 1)
            self.assertEqual(res_csv["modified_count"], 1)
            cur_csv = json.loads(out_csv.read_text(encoding="utf-8"))
            self.assertEqual(cur_csv["evidences"][0]["evidence_quote"], "CSV corrected quote.")
            self.assertFalse(cur_csv["evidences"][2].get("verified_by_human"))

            # 3. Invalid enum override raises ValueError
            bad_json = base / "bad.json"
            bad_json.write_text(
                json.dumps({
                    "records": [{
                        "evidence_id": "EV-1",
                        "korpus": "corpus_a",
                        "status": "freigegeben",
                        "overrides": {"region": "NON_EXISTENT_REGION"},
                    }]
                }),
                encoding="utf-8",
            )
            with self.assertRaises(ValueError):
                apply_workbench_decisions(self.cfg, in_json, bad_json, base / "bad_out.json", corpus_label="corpus_a")

    def test_cli_apply_workbench_subcommand(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg_path = base / "cfg.json"
            cfg_path.write_text(json.dumps(self.cfg.model_dump(mode="json")), encoding="utf-8")
            e0, e1 = self.cfg.allowed_edges[0]
            ev_path = base / "verified.json"
            ev_path.write_text(
                json.dumps({
                    "evidences": [{
                        "evidence_id": "AW-1",
                        "source_id": "SRC1",
                        "case_unit": self.cfg.case_units[0],
                        "phase": self.cfg.phases[0],
                        "source_node": e0,
                        "target_node": e1,
                        "test_type": self.cfg.test_types[0],
                        "mechanism_direction": self.cfg.mechanism_directions[0],
                        "evidence_quote": "Original.",
                        "source_citation": "SRC1",
                    }]
                }),
                encoding="utf-8",
            )
            wb_exp = base / "wb.json"
            wb_exp.write_text(
                json.dumps({
                    "records": [{
                        "evidence_id": "AW-1",
                        "korpus": "c1",
                        "status": "freigegeben",
                        "change_reason": "Korrektur",
                        "overrides": {"zitat": "Updated."},
                    }]
                }),
                encoding="utf-8",
            )
            out_p = base / "out.json"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parent.parent / "cli.py"),
                    "--config", str(cfg_path),
                    "apply-workbench",
                    "--input", str(ev_path),
                    "--workbench", str(wb_exp),
                    "--output", str(out_p),
                    "--corpus-label", "c1",
                ],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["modified_count"], 1)
            self.assertEqual(json.loads(out_p.read_text(encoding="utf-8"))["evidences"][0]["evidence_quote"], "Updated.")

    def test_run_study_three_stage_order_and_curated_routing(self):
        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src_dir = base / "corpus1"
            src_dir.mkdir()
            out_dir = base / "dry3"
            proc = subprocess.run(
                [sys.executable, str(REPO_ROOT / "run_study.py"),
                 "--config", str(REPO_ROOT / "config" / "sahel_final.json"),
                 "--run-dir", str(out_dir),
                 "--corpora", f"c1={src_dir}",
                 "--steps", "report_plots,analyze,audit,verify,workbench,blind_review,apply_workbench",
                 "--dry-run"],
                cwd=str(REPO_ROOT), capture_output=True, text=True,
            )
            self.assertEqual(proc.returncode, 0, proc.stderr)
            data = json.loads((out_dir / "run_manifest.json").read_text(encoding="utf-8"))
            order = [e["step"] for e in data["executions"]]
            self.assertEqual(
                order,
                ["verify:c1", "blind_review", "workbench", "apply_workbench:c1", "audit:c1", "analyze:c1", "report_plots"],
            )
            by_step = {e["step"]: e["command"] for e in data["executions"]}
            self.assertTrue(any(a.endswith("quorum2_human_curated.json") for a in by_step["audit:c1"]))
            self.assertTrue(any(a.endswith("quorum2_human_curated.json") for a in by_step["analyze:c1"]))
            self.assertTrue(any(a.endswith("report_plots.py") for a in by_step["report_plots"]))

    def test_backfill_rationales_invariance_retry_and_resume(self):
        from unittest.mock import patch
        from pipeline.backfill_rationales import backfill_rationales_file

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            e0, e1 = self.cfg.allowed_edges[0]
            in_path = base / "openai_oss_combined.json"
            original_evs = [
                {
                    "evidence_id": "BF-1",
                    "source_id": "S1",
                    "case_unit": self.cfg.case_units[0],
                    "phase": self.cfg.phases[0],
                    "source_node": e0,
                    "target_node": e1,
                    "test_type": self.cfg.test_types[0],
                    "mechanism_direction": self.cfg.mechanism_directions[0],
                    "evidence_quote": "Existing rationale quote.",
                    "source_citation": "S1 2020, p. 1",
                    "ambiguity_note": "Bereits vorhanden und bleibt unberuehrt.",
                },
                {
                    "evidence_id": "BF-2",
                    "source_id": "S2",
                    "case_unit": self.cfg.case_units[0],
                    "phase": self.cfg.phases[0],
                    "source_node": e0,
                    "target_node": e1,
                    "test_type": self.cfg.test_types[0],
                    "mechanism_direction": self.cfg.mechanism_directions[0],
                    "evidence_quote": "First missing rationale quote.",
                    "source_citation": "S2 2020, p. 2",
                    "ambiguity_note": None,
                },
                {
                    "evidence_id": "BF-3",
                    "source_id": "S3",
                    "case_unit": self.cfg.case_units[0],
                    "phase": self.cfg.phases[0],
                    "source_node": e0,
                    "target_node": e1,
                    "test_type": self.cfg.test_types[0],
                    "mechanism_direction": self.cfg.mechanism_directions[0],
                    "evidence_quote": "Second missing rationale quote via follow-up.",
                    "source_citation": "S3 2020, p. 3",
                    "ambiguity_note": "",
                },
            ]
            in_path.write_text(json.dumps({"source_document": "batch", "evidences": original_evs}), encoding="utf-8")

            responses = [
                {"rationales": [{"idx": 1, "ambiguity_note": "Das Zitat belegt den Mechanismus eindeutig in dieser Phase."}]},
                {"rationales": [{"idx": 2, "ambiguity_note": "Nachgereichte Begruendung fuer den zweiten fehlenden Eintrag."}]},
            ]
            with patch.dict("os.environ", {"KICONNECT_BASE_URL": "https://example.invalid/v1", "KICONNECT_API_KEY": "k"}, clear=False), patch(
                "pipeline.backfill_rationales._call_chat_json", side_effect=responses
            ) as mock_call:
                r1 = backfill_rationales_file(self.cfg, in_path, batch_size=10, delay_s=0)
            self.assertEqual(mock_call.call_count, 2)
            self.assertEqual(r1["already_filled"], 1)
            self.assertEqual(r1["backfilled_now"], 2)
            self.assertEqual(r1["still_empty"], 0)
            bak = base / "openai_oss_pre_backfill.bak.json"
            self.assertTrue(bak.is_file())
            self.assertFalse(bak.name.endswith("_combined.json"))

            updated = json.loads(in_path.read_text(encoding="utf-8"))["evidences"]
            self.assertEqual(updated[0]["ambiguity_note"], "Bereits vorhanden und bleibt unberuehrt.")
            self.assertTrue(updated[1]["ambiguity_note"].startswith("[Post-hoc] "))
            self.assertTrue(updated[2]["ambiguity_note"].startswith("[Post-hoc] "))
            for orig, upd in zip(original_evs, updated):
                for k in orig:
                    if k != "ambiguity_note":
                        self.assertEqual(orig[k], upd[k])

            # Resume darf bei erneutem Lauf gegen frische Kopie der Backup-Datei 0 API-Aufrufe machen
            in_path.write_text(bak.read_text(encoding="utf-8"), encoding="utf-8")
            with patch("pipeline.backfill_rationales._call_chat_json", side_effect=AssertionError("should use cache")):
                r2 = backfill_rationales_file(self.cfg, in_path, batch_size=10, delay_s=0, resume=True)
            self.assertEqual(r2["cached_reused"], 2)
            self.assertEqual(r2["backfilled_now"], 0)
            self.assertEqual(r2["still_empty"], 0)

    def test_has_valid_xai_rationale_rejects_placeholders_and_short_strings(self):
        from pipeline.backfill_rationales import has_valid_xai_rationale

        for bad in (None, "", "   ", "null", "N/A", "keine Angabe.", "kurz", "--------------"):
            self.assertFalse(has_valid_xai_rationale(bad), f"Should reject: {bad!r}")
        self.assertTrue(has_valid_xai_rationale("Das Zitat belegt selektive Allokation in 2012-2016."))

    def test_extract_with_retry_triggers_inline_rationale_only_when_missing(self):
        from unittest.mock import patch
        from pipeline.llm_client import extract_with_retry
        from pipeline.models import CaseExtractionBatch, ProcessEvidence

        e0, e1 = self.cfg.allowed_edges[0]
        ev_missing = ProcessEvidence(
            evidence_id="I1",
            case_unit=self.cfg.case_units[0],
            phase=self.cfg.phases[0],
            source_node=e0,
            target_node=e1,
            test_type=self.cfg.test_types[0],
            mechanism_direction=self.cfg.mechanism_directions[0],
            evidence_quote="Empirical excerpt without rationale.",
            source_citation="Doc 2020, p. 1",
            ambiguity_note=None,
        )
        ev_ok = ev_missing.model_copy(
            update={"evidence_id": "I2", "ambiguity_note": "Vollstaendige XAI-Begruendung direkt am Zitat."}
        )
        env = {"KICONNECT_BASE_URL": "https://example.invalid/api/v1", "KICONNECT_API_KEY": "test-key"}

        with patch.dict("os.environ", env, clear=False), patch(
            "pipeline.llm_client._call_openai_compatible",
            return_value=CaseExtractionBatch(source_document="doc.md", evidences=[ev_missing]),
        ), patch("pipeline.llm_client.complete_missing_rationales_inline", return_value=1) as mock_fill:
            extract_with_retry(self.cfg, "text", "doc.md", provider="kiconnect", model="inferenz-mistral-small-4-119b")
            self.assertEqual(mock_fill.call_count, 1)

        with patch.dict("os.environ", env, clear=False), patch(
            "pipeline.llm_client._call_openai_compatible",
            return_value=CaseExtractionBatch(source_document="doc.md", evidences=[ev_ok]),
        ), patch("pipeline.llm_client.complete_missing_rationales_inline", return_value=0) as mock_fill_ok:
            extract_with_retry(self.cfg, "text", "doc.md", provider="kiconnect", model="Qwen38.S")
            self.assertEqual(mock_fill_ok.call_count, 0)

    def test_extraction_metadata_records_missing_rationale_count(self):
        from unittest.mock import patch
        from pipeline.extraction import run_source_extraction
        from pipeline.models import CaseExtractionBatch, ProcessEvidence

        e0, e1 = self.cfg.allowed_edges[0]
        ev_no_rat = ProcessEvidence(
            evidence_id="M1",
            case_unit=self.cfg.case_units[0],
            phase=self.cfg.phases[0],
            source_node=e0,
            target_node=e1,
            test_type=self.cfg.test_types[0],
            mechanism_direction=self.cfg.mechanism_directions[0],
            evidence_quote="Empirical evidence statement for metadata test.",
            source_citation="Doc 2020, p. 1",
            ambiguity_note="null",
        )
        batch = CaseExtractionBatch(source_document="doc.md", evidences=[ev_no_rat])
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            src = p / "doc.md"
            out = p / "doc.json"
            src.write_text("Empirical evidence statement for metadata test. " * 20, encoding="utf-8")
            with patch("pipeline.extraction.extract_with_retry", return_value=batch):
                res = run_source_extraction(
                    self.cfg, src, out, provider="kiconnect", model="inferenz-mistral-small-4-119b",
                    delay_s=0, resume=False, write_review=False,
                )
            self.assertEqual(res["missing_rationale_count"], 1)
            meta = json.loads(Path(res["metadata_path"]).read_text(encoding="utf-8"))
            self.assertEqual(meta["missing_rationale_count"], 1)

    def test_merge_exports_dropped_ties_and_match_provenance(self):
        from pipeline.blind_review import parse_ambiguity_note
        from pipeline.merge import merge_evidence_batches

        cfg_final = load_config(REPO_ROOT / "config" / "sahel_final.json")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            e1_tie = _ev("T1", "S1", "Zentralmali", "2012-2016", "stuetzt_H1", "Shared quote for direction tie conflict check.")
            e1_tie["ambiguity_note"] = "Endogene Patronage klar belegt."
            e2_tie = _ev("T2", "S1", "Zentralmali", "2012-2016", "stuetzt_H2", "Shared quote for direction tie conflict check.")
            e2_tie["ambiguity_note"] = "Exogener Einfluss ebenfalls genannt."
            e1_con = _ev("C1", "S2", "Diffa", "2017-2020", "stuetzt_H2", "Unique lex consensus quote in Diffa.")
            e1_con["ambiguity_note"] = "Klarer Spillover."
            e2_con = _ev("C2", "S2", "Diffa", "2017-2020", "stuetzt_H2", "Unique lex consensus quote in Diffa.")
            e2_con["ambiguity_note"] = "Klarer Spillover bestaetigt."

            p_a = p / "a.json"
            p_b = p / "b.json"
            p_a.write_text(json.dumps({"evidences": [e1_tie, e1_con]}), encoding="utf-8")
            p_b.write_text(json.dumps({"evidences": [e2_tie, e2_con]}), encoding="utf-8")

            out_q2 = p / "q2.json"
            stats = merge_evidence_batches(
                cfg_final, [("alpha", p_a), ("beta", p_b)], out_q2, min_coders=2, conflict_policy="majority"
            )
            self.assertEqual(stats["filtered_by_tie"], 1)
            self.assertTrue(Path(stats["dropped_ties_json_path"]).is_file())
            self.assertTrue(Path(stats["dropped_ties_md_path"]).is_file())

            ties = json.loads(Path(stats["dropped_ties_json_path"]).read_text(encoding="utf-8"))
            self.assertEqual(ties["summary"]["total_dropped_ties"], 1)
            self.assertEqual(ties["summary"]["h1_vs_h2_direct_conflict"], 1)
            self.assertEqual(ties["records"][0]["tie_type"], "direction_conflict")
            self.assertEqual(len(ties["records"][0]["votes"]), 2)

            merged = json.loads(out_q2.read_text(encoding="utf-8"))["evidences"]
            self.assertIn("Match=Lex", merged[0]["ambiguity_note"])
            _rat, _win, votes = parse_ambiguity_note(merged[0]["ambiguity_note"])
            self.assertTrue(any(v["field"] == "Cluster-Match" and v["detail"] == "Lex" for v in votes))

    def test_verify_rules_writes_full_removed_items_and_markdown_report(self):
        cfg_final = load_config(REPO_ROOT / "config" / "sahel_final.json")
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            e_inner = _ev(
                "H2_INNER", "SRC_1", "Zentralmali", "2017-2020", "stuetzt_H2",
                "Avec l'implication des leaders locaux, Kidal passe actuellement pour la région la plus calme.",
            )
            e_inner["source_node"] = "H2_Exogener_Spillover"
            e_inner["target_node"] = "5_Territoriale_Gewaltkonkurrenz"
            e_out = _ev("OUT_1", "SRC_2", "Andere_Region_Kontext", "2017-2020", "stuetzt_H1", "Context only quote.")
            e_echo1 = _ev("EC1", "SRC_A", "Tillaberi", "2017-2020", "stuetzt_H2", "Cross study repeated report sentence A.")
            e_echo2 = _ev("EC2", "SRC_B", "Tillaberi", "2017-2020", "stuetzt_H2", "Cross study repeated report sentence B.")
            in_j = p / "q2.json"
            in_j.write_text(json.dumps({"evidences": [e_inner, e_out, e_echo1, e_echo2]}), encoding="utf-8")

            def _fake_embed(texts):
                import numpy as np
                return np.array([[1.0, 0.0] for _ in texts], dtype=np.float32)

            res = verify_and_clean_evidences(
                cfg_final, in_j, p / "ver.json", echo_dedup_threshold=0.90, embed_fn=_fake_embed
            )
            log = json.loads(Path(res["log_path"]).read_text(encoding="utf-8"))
            self.assertEqual(len(log["removed_items"]), 3)
            reasons = {x["reason"] for x in log["removed_items"]}
            self.assertEqual(reasons, {"rule:inner_mali_as_h2", "outside_target_unit", "cross_study_echo_dup"})
            echo_rec = next(x for x in log["removed_items"] if x["reason"] == "cross_study_echo_dup")
            self.assertIn("cos=1.0000", echo_rec["detail"])
            rep_md = Path(res["removed_report_path"]).read_text(encoding="utf-8")
            self.assertIn("rule:inner_mali_as_h2", rep_md)
            self.assertIn("cross_study_echo_dup", rep_md)

    def test_workbench_bayes_weights_and_match_badges(self):
        from pipeline.workbench import compute_evidence_bayes_weights, generate_workbench

        cfg_dict = json.loads((REPO_ROOT / "config" / "sahel_final.json").read_text(encoding="utf-8"))
        items = [
            {
                "korpus": "c1", "source_id": "S1", "quelle": "S1", "region": "Zentralmali", "phase": "2012-2016",
                "source_node": "1_Selektive_Allokation", "target_node": "2_Legitimitaetserosion",
                "testtyp": "Hoop", "richtung": "stuetzt_H1", "zitat": "Quote one H1.",
            },
            {
                "korpus": "c1", "source_id": "S1", "quelle": "S1", "region": "Zentralmali", "phase": "2017-2020",
                "source_node": "1_Selektive_Allokation", "target_node": "2_Legitimitaetserosion",
                "testtyp": "Hoop", "richtung": "stuetzt_H1", "zitat": "Quote two H1.",
            },
            {
                "korpus": "c1", "source_id": "S1", "quelle": "S1", "region": "Zentralmali", "phase": "2017-2020",
                "source_node": "H3_Staatliche_Repression", "target_node": "5_Territoriale_Gewaltkonkurrenz",
                "testtyp": "Hoop", "richtung": "ambivalent_oder_gegenbeleg", "zitat": "Neutral quote.",
            },
        ]
        compute_evidence_bayes_weights(cfg_dict, items, alpha=0.7)
        # Tied span -> mean weight = 0.7 * (1 + 0.5) / 2 = 0.525
        self.assertAlmostEqual(items[0]["bayes"]["eff_weight"], 0.525, places=4)
        self.assertAlmostEqual(items[1]["bayes"]["eff_weight"], 0.525, places=4)
        self.assertEqual(items[2]["bayes"]["eff_weight"], 0.0)
        self.assertFalse(items[2]["bayes"]["is_directional"])

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg_p = base / "cfg.json"
            cfg_p.write_text(json.dumps(cfg_dict), encoding="utf-8")
            ev_p = base / "c1" / "ver.json"
            ev_p.parent.mkdir(parents=True)
            ev_p.write_text(json.dumps({"evidences": [{
                "evidence_id": "WB-B1", "source_id": "S1", "case_unit": "Zentralmali", "phase": "2012-2016",
                "source_node": "1_Selektive_Allokation", "target_node": "2_Legitimitaetserosion",
                "test_type": "Hoop", "mechanism_direction": "stuetzt_H1",
                "evidence_quote": "Quote one.", "source_citation": "S1 2020",
                "ambiguity_note": "[Konsens: a, b | Match=Embed(0.91) | Zitat=a] | a (Konsens): Grund.",
            }]}), encoding="utf-8")
            res = generate_workbench(cfg_p, [f"c1={ev_p}"], base / "wb", alpha=0.7)
            html = Path(res["html_path"]).read_text(encoding="utf-8")
            self.assertIn("Embed(0.91)", html)
            self.assertIn("f-match", html)
            self.assertIn("bayes_abs", html)
            self.assertIn("badge-bayes", html)

    def test_chunking_cutoff_logging_in_extraction_metadata(self):
        from unittest.mock import patch
        from pipeline.chunking import inspect_markdown_cutoff
        from pipeline.extraction import run_source_extraction
        from pipeline.models import CaseExtractionBatch

        md = (
            "**[Originalseite 1]**\n" + "Intro text. " * 25 + "\n\n"
            "**[Originalseite 2]**\n" + "Analysis text. " * 25 + "\n\n"
            "**[Originalseite 3]**\n" + "Conclusion text. " * 25 + "\n\n"
            "**[Originalseite 4]**\n_Bibliographie_\nSmith 2019.\n"
        )
        info = inspect_markdown_cutoff(md)
        self.assertIsNotNone(info)
        self.assertEqual(info["page"], 4)
        self.assertEqual(info["pages_dropped"], 1)
        self.assertIn("Bibliographie", info["heading"])

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            src = base / "doc.md"
            out = base / "doc.json"
            src.write_text(md, encoding="utf-8")
            with patch("pipeline.extraction.extract_with_retry", return_value=CaseExtractionBatch(source_document="doc.md", evidences=[])):
                res = run_source_extraction(
                    self.cfg, src, out, provider="kiconnect", model="Qwen38.S",
                    delay_s=0, resume=False, write_review=True,
                )
            self.assertEqual(res["bibliography_cutoff"]["page"], 4)
            meta = json.loads(Path(res["metadata_path"]).read_text(encoding="utf-8"))
            self.assertEqual(meta["bibliography_cutoff"]["pages_dropped"], 1)
            review = Path(res["review_path"]).read_text(encoding="utf-8")
            self.assertIn("Bibliographie-Cutoff: Seite 4", review)

    def test_cli_workbench_subcommand(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            cfg_path = base / "cfg.json"
            cfg_path.write_text(json.dumps(self.cfg.model_dump(mode="json")), encoding="utf-8")
            e0, e1 = self.cfg.allowed_edges[0]
            ev_path = base / "verified.json"
            ev_path.write_text(
                json.dumps({
                    "evidences": [{
                        "evidence_id": "CLI-1",
                        "source_id": "SRC1",
                        "case_unit": self.cfg.case_units[0],
                        "phase": self.cfg.phases[0],
                        "source_node": e0,
                        "target_node": e1,
                        "test_type": self.cfg.test_types[0],
                        "mechanism_direction": self.cfg.mechanism_directions[0],
                        "evidence_quote": "CLI smoke test quote.",
                        "source_citation": "SRC1",
                    }]
                }),
                encoding="utf-8",
            )
            out_dir = base / "wb"
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).resolve().parent.parent / "cli.py"),
                    "--config", str(cfg_path),
                    "workbench",
                    "--corpus", f"test={ev_path}",
                    "--output-dir", str(out_dir),
                ],
                capture_output=True, text=True, encoding="utf-8", check=True,
            )
            summary = json.loads(proc.stdout)
            self.assertEqual(summary["items"], 1)
            self.assertTrue(Path(summary["html_path"]).is_file())

    def test_chunking_cuts_french_and_german_bibliography_headings(self):
        from pipeline.chunking import _pages_from_markdown

        fr_md = (
            "**[Originalseite 1]**\nIntroduction text body.\n\n"
            "**[Originalseite 2]**\nMain findings body.\n\n"
            "**[Originalseite 3]**\nConclusion text.\n\n"
            "**[Originalseite 4]**\n_Bibliographie_\nSmith 2019.\n"
        )
        pages_fr = _pages_from_markdown(fr_md)
        self.assertEqual([p[0] for p in pages_fr], [1, 2, 3])

        de_md = (
            "**[Originalseite 1]**\nEinleitung.\n\n"
            "**[Originalseite 2]**\nAnalyse.\n\n"
            "**[Originalseite 3]**\nFazit.\n\n"
            "**[Originalseite 4]**\n## Literaturverzeichnis\nMüller 2020.\n"
        )
        pages_de = _pages_from_markdown(de_md)
        self.assertEqual([p[0] for p in pages_de], [1, 2, 3])

    def test_sympy_verify_uses_dynamic_run_and_config_labels(self):
        sympy_src = (Path(__file__).resolve().parent.parent / "pipeline" / "sympy_verify.py").read_text(encoding="utf-8")
        self.assertNotIn('sahel_v3", `sympy', sympy_src)
        self.assertNotIn("sympy_verify_sahel_v3.csv", sympy_src)
        self.assertNotIn("02_policy_thinktank · Zentralmali", sympy_src)
        self.assertIn("run_label = run_dir.name", sympy_src)
        self.assertIn("cfg_label = Path(args.config).name", sympy_src)


if __name__ == "__main__":
    unittest.main()
