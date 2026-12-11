"""Deterministische Unittest-Suite für die generische Process-Tracing-Pipeline."""

import argparse
import hashlib
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from pipeline.bayes_3h import compute_multi_hypothesis_posteriors
from pipeline.chunking import chunk_markdown_text, chunk_page_texts
from pipeline.config_loader import PipelineConfig, load_config
from pipeline.extraction import run_source_extraction
from pipeline.intercoder import compare_batches
from pipeline.merge import merge_evidence_batches
from pipeline.models import CaseExtractionBatch, ProcessEvidence
from pipeline.provider_env import load_provider_env
from pipeline.qa_checks import detect_secondary_citations, verify_quote_in_chunk
from pipeline.source_reader import read_source_text


def _write_text_pdf(path: Path, text: str):
    escaped_text = text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    stream = f"BT /F1 12 Tf 72 720 Td ({escaped_text}) Tj ET".encode("ascii") if text else b""
    objects = [
        b"<< /Type /Catalog /Pages 2 0 R >>",
        b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
        b"/Resources << /Font << /F1 5 0 R >> >> /Contents 4 0 R >>",
        b"<< /Length " + str(len(stream)).encode("ascii") + b" >>\nstream\n"
        + stream + b"\nendstream",
        b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    pdf = bytearray(b"%PDF-1.4\n")
    offsets = []
    for index, content in enumerate(objects, start=1):
        offsets.append(len(pdf))
        pdf.extend(f"{index} 0 obj\n".encode("ascii"))
        pdf.extend(content)
        pdf.extend(b"\nendobj\n")
    xref_offset = len(pdf)
    pdf.extend(b"xref\n0 6\n0000000000 65535 f \n")
    for offset in offsets:
        pdf.extend(f"{offset:010d} 00000 n \n".encode("ascii"))
    pdf.extend(
        f"trailer\n<< /Size 6 /Root 1 0 R >>\nstartxref\n{xref_offset}\n%%EOF\n".encode("ascii")
    )
    path.write_bytes(pdf)


class TestProcessTracingPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cfg = load_config(Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json")

    def test_config_integrity(self):
        self.assertEqual(len(self.cfg.allowed_edges), 5)
        self.assertAlmostEqual(sum(self.cfg.bayesian.prior.values()), 1.0, places=6)

    def test_no_conflation_rule(self):
        ev = ProcessEvidence(
            evidence_id="T-01",
            case_unit="Case_A",
            phase="2016-2020",
            source_node="2_Coalition_Building",
            target_node="3_Policy_Adoption",
            test_type="Smoking_Gun",
            mechanism_direction="supports_H1",
            rule_flag_checked=False,
            evidence_quote="A long sample quote without the required implementation flag.",
            source_citation="Test 2024, p. 1",
        )
        with self.assertRaises(ValueError):
            ev.validate_against_config(self.cfg)

    def test_qa_quote_and_secondary_citation(self):
        chunk = "In municipality A, the coalition adopted a binding reform (Smith 2017)."
        self.assertTrue(verify_quote_in_chunk("the coalition adopted a binding reform", chunk))
        self.assertFalse(verify_quote_in_chunk("completely fabricated sentence about Mars missions", chunk))
        self.assertTrue(verify_quote_in_chunk("the coalition adopted", chunk))
        self.assertIsNone(verify_quote_in_chunk("short phrase missing", chunk))
        hits = detect_secondary_citations(chunk, "Doe 2024", "Doe & Mueller (2024)", ["Smith", "Doe"])
        self.assertEqual(hits, ["Smith"])

    def test_bayes_3h_normalization_and_absence(self):
        evs = [
            ProcessEvidence(
                evidence_id="A-01",
                case_unit="Case_A",
                phase="2016-2020",
                source_node="2_Coalition_Building",
                target_node="3_Policy_Adoption",
                test_type="Smoking_Gun",
                mechanism_direction="supports_H1",
                rule_flag_checked=True,
                evidence_quote="Parliament enacted the new municipal oversight statute.",
                source_citation="Smith 2019, p. 12",
                source_id="Smith_2019",
                verified_by_human=True,
            ),
            ProcessEvidence(
                evidence_id="C-01",
                case_unit="Control_Case",
                phase="2016-2020",
                source_node="H2_External_Shock",
                target_node="4_Implementation",
                test_type="Smoking_Gun",
                mechanism_direction="supports_H2",
                rule_flag_checked=False,
                evidence_quote="External EU directive forced immediate administrative compliance.",
                source_citation="EU Report 2020",
                source_id="EU_2020",
                verified_by_human=True,
            ),
        ]
        coverage = {
            (unit, phase)
            for unit in self.cfg.target_case_units
            for phase in self.cfg.target_phases
        }
        res = compute_multi_hypothesis_posteriors(
            self.cfg,
            evs,
            conservatism=1.0,
            coverage=coverage,
        )
        for case_res in res.values():
            self.assertAlmostEqual(sum(case_res["probs"].values()), 1.0, places=6)
        self.assertIn("missing_policy_adoption", res["Control_Case"]["absence"])
        self.assertGreater(res["Control_Case"]["probs"]["H2_external"], res["Control_Case"]["probs"]["H1_internal"])

    def test_evidence_without_configured_likelihood_is_rejected_early(self):
        evidence = ProcessEvidence(
            evidence_id="INVALID-1",
            case_unit="Case_A",
            phase="2016-2020",
            source_node="1_Agenda_Setting",
            target_node="2_Coalition_Building",
            test_type="Unconfigured_Test",
            mechanism_direction="supports_H1",
            evidence_quote="A long enough evidence quote for this validation test.",
            source_citation="Test 2025",
        )
        with self.assertRaisesRegex(ValueError, "Keine Bayesianische Likelihood"):
            evidence.validate_against_config(self.cfg)

    def test_within_study_pooling_restarts_per_phase_and_test_type(self):
        cfg = PipelineConfig.model_validate(
            {
                "project_name": "pooling-test",
                "schema_version": "1.0",
                "case_units": ["Case_A"],
                "phases": ["phase-a", "phase-b"],
                "process_nodes": ["source", "target"],
                "allowed_edges": [["source", "target"]],
                "coding_rules": {},
                "bayesian": {
                    "hypotheses": ["h1", "h2"],
                    "prior": {"h1": 0.5, "h2": 0.5},
                    "gamma_within_study": 0.5,
                    "likelihoods": {
                        "TestA|supports": {"h1": 0.8, "h2": 0.2},
                        "TestB|supports": {"h1": 0.8, "h2": 0.2},
                    },
                },
                "qa_settings": {},
                "provider_defaults": {},
            }
        )

        def make_evidence(evidence_id, phase, test_type, quote):
            return ProcessEvidence(
                evidence_id=evidence_id,
                case_unit="Case_A",
                phase=phase,
                source_node="source",
                target_node="target",
                test_type=test_type,
                mechanism_direction="supports",
                evidence_quote=quote,
                source_citation="Study 2025",
                source_id="Study",
                verified_by_human=True,
            )

        first = make_evidence("P-1", "phase-a", "TestA", "First unique supporting evidence quote.")
        second_same_stratum = make_evidence(
            "P-2", "phase-a", "TestA", "Second unique supporting evidence quote."
        )
        second_phase = make_evidence(
            "P-3", "phase-b", "TestA", "Evidence from a distinct historical phase."
        )
        second_test = make_evidence(
            "P-4", "phase-a", "TestB", "Evidence from a distinct test classification."
        )

        pooled = compute_multi_hypothesis_posteriors(cfg, [first, second_same_stratum])["Case_A"]["probs"]
        by_phase = compute_multi_hypothesis_posteriors(cfg, [first, second_phase])["Case_A"]["probs"]
        by_test = compute_multi_hypothesis_posteriors(cfg, [first, second_test])["Case_A"]["probs"]

        self.assertAlmostEqual(pooled["h1"], 8 / 9)
        self.assertAlmostEqual(by_phase["h1"], 8 / 9)
        self.assertAlmostEqual(by_test["h1"], 8 / 9)

    def test_bayes_deduplication_keeps_distinct_mechanism_edges(self):
        cfg = PipelineConfig.model_validate(
            {
                "project_name": "edge-dedup-test",
                "schema_version": "1.0",
                "case_units": ["Case_A"],
                "phases": ["phase-a"],
                "process_nodes": ["source-a", "source-b", "target"],
                "allowed_edges": [
                    ["source-a", "target"],
                    ["source-b", "target"],
                ],
                "coding_rules": {},
                "bayesian": {
                    "hypotheses": ["h1", "h2"],
                    "prior": {"h1": 0.5, "h2": 0.5},
                    "gamma_within_study": 0.5,
                    "likelihoods": {
                        "Trace|supports": {"h1": 0.9, "h2": 0.1},
                        "Trace|opposes": {"h1": 0.1, "h2": 0.9},
                    },
                },
                "qa_settings": {},
                "provider_defaults": {},
            }
        )
        quote = "This identical quote text is used for two distinct evidence edges."
        evidences = [
            ProcessEvidence(
                evidence_id="E-1",
                case_unit="Case_A",
                phase="phase-a",
                source_node="source-a",
                target_node="target",
                test_type="Trace",
                mechanism_direction="supports",
                evidence_quote=quote,
                source_citation="Study 2025",
                source_id="Study",
                verified_by_human=True,
            ),
            ProcessEvidence(
                evidence_id="E-2",
                case_unit="Case_A",
                phase="phase-a",
                source_node="source-b",
                target_node="target",
                test_type="Trace",
                mechanism_direction="opposes",
                evidence_quote=quote,
                source_citation="Study 2025",
                source_id="Study",
                verified_by_human=True,
            ),
        ]

        result = compute_multi_hypothesis_posteriors(cfg, evidences)["Case_A"]["probs"]
        self.assertAlmostEqual(result["h1"], 0.5)
        self.assertAlmostEqual(result["h2"], 0.5)

    def test_analysis_rejects_mismatched_provenance(self):
        from pipeline.config_loader import analysis_fingerprint
        from pipeline.merge import load_evidences_compat

        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "evidence.json"
            path.write_text(
                json.dumps(
                    {
                        "source_document": "old.json",
                        "evidences": [],
                        "provenance": {
                            "analysis_sha256": "stale",
                            "expected_for_test": analysis_fingerprint(self.cfg),
                        },
                    }
                ),
                encoding="utf-8",
            )
            with self.assertRaisesRegex(ValueError, "passt nicht zur aktuellen Config"):
                load_evidences_compat(path, self.cfg)

    def test_intercoder_jaccard(self):
        e1 = ProcessEvidence(
            evidence_id="A-1", case_unit="Case_B", phase="2016-2020",
            source_node="1_Agenda_Setting", target_node="2_Coalition_Building",
            test_type="Hoop", mechanism_direction="supports_H1",
            evidence_quote="Long enough test quote for unit test validation.", source_citation="Test 2024",
        )
        res = compare_batches([e1], [e1])
        self.assertEqual(res["jaccard"], 1.0)
        self.assertEqual(res["direction_agreement"], 1.0)

    def test_intercoder_reports_exact_partial_and_conflicting_directions(self):
        def make_evidence(case_unit, direction):
            return ProcessEvidence(
                evidence_id=f"{case_unit}-{direction}",
                case_unit=case_unit,
                phase="2016-2020",
                source_node="1_Agenda_Setting",
                target_node="2_Coalition_Building",
                test_type="Hoop",
                mechanism_direction=direction,
                evidence_quote="A sufficiently long quote for direction comparison.",
                source_citation="Test 2024",
            )

        result = compare_batches(
            [
                make_evidence("Exact", "supports_H1"),
                make_evidence("Partial", "supports_H1"),
                make_evidence("Partial", "supports_H2"),
                make_evidence("Conflict", "supports_H1"),
            ],
            [
                make_evidence("Exact", "supports_H1"),
                make_evidence("Partial", "supports_H1"),
                make_evidence("Partial", "supports_H3"),
                make_evidence("Conflict", "supports_H2"),
            ],
        )

        self.assertEqual(result["direction_agreement"], 1 / 3)
        self.assertEqual(result["direction_partial_agreement"], 1 / 3)
        self.assertEqual(result["direction_conflict_rate"], 1 / 3)
        self.assertEqual(result["direction_exact_count"], 1)
        self.assertEqual(result["direction_partial_count"], 1)
        self.assertEqual(result["direction_conflict_count"], 1)

    def test_cli_validates_merge_arguments(self):
        from cli import _bounded_unit_interval, _positive_int, _positive_unit_interval

        self.assertEqual(_bounded_unit_interval("0"), 0.0)
        self.assertEqual(_bounded_unit_interval("1"), 1.0)
        self.assertEqual(_positive_int("2"), 2)
        self.assertEqual(_positive_unit_interval("0.7"), 0.7)
        for invalid in ("-0.1", "1.1", "nan"):
            with self.subTest(value=invalid):
                with self.assertRaises(argparse.ArgumentTypeError):
                    _bounded_unit_interval(invalid)
        with self.assertRaises(argparse.ArgumentTypeError):
            _positive_int("0")
        with self.assertRaises(argparse.ArgumentTypeError):
            _positive_unit_interval("0")

    def test_cli_rejects_fixed_source_id_for_directory_input(self):
        from cli import main

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source_dir = temp / "sources"
            source_dir.mkdir()
            (source_dir / "DOC1.md").write_text("Policy evidence text.", encoding="utf-8")
            config_path = Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json"
            argv = [
                "cli.py",
                "--config",
                str(config_path),
                "extract",
                "--input",
                str(source_dir),
                "--output",
                str(temp / "out"),
                "--source-id",
                "fixed-id",
                "--dry-run",
            ]
            with patch("sys.argv", argv):
                with self.assertRaisesRegex(SystemExit, "--source-id darf nicht"):
                    main()

    def test_batch_directory_derives_distinct_source_ids_from_full_stems(self):
        from cli import main

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source_dir = temp / "sources"
            source_dir.mkdir()
            (source_dir / "DOC_A.md").write_text("Policy evidence text.", encoding="utf-8")
            (source_dir / "DOC_B.md").write_text("Other policy evidence text.", encoding="utf-8")
            config_path = Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json"
            argv = [
                "cli.py",
                "--config",
                str(config_path),
                "extract",
                "--input",
                str(source_dir),
                "--output",
                str(temp / "out"),
            ]
            with patch("sys.argv", argv), patch(
                "cli.run_source_extraction",
                return_value={
                    "processable_chunks": 1,
                    "evidence_count": 0,
                    "failed_chunks": [],
                },
            ) as extract:
                main()
            self.assertFalse((temp / "out" / "all_candidates.json").exists())

        ids = [call.kwargs["source_id"] for call in extract.call_args_list]
        self.assertEqual(ids, ["DOC_A", "DOC_B"])

    def test_batch_directory_rejects_normalized_source_id_collisions(self):
        from cli import main

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source_dir = temp / "sources"
            source_dir.mkdir()
            (source_dir / "DOC A.md").write_text("First source.", encoding="utf-8")
            (source_dir / "DOC_A.md").write_text("Second source.", encoding="utf-8")
            config_path = Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json"
            argv = [
                "cli.py",
                "--config",
                str(config_path),
                "extract",
                "--input",
                str(source_dir),
                "--output",
                str(temp / "out"),
            ]
            with patch("sys.argv", argv):
                with patch("cli.run_source_extraction") as extract:
                    with self.assertRaisesRegex(SystemExit, "Kollision"):
                        main()
            extract.assert_not_called()
            self.assertFalse((temp / "out").exists())

    def test_batch_directory_rejects_case_insensitive_source_id_collisions(self):
        from cli import main

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source_dir = temp / "sources"
            source_dir.mkdir()
            (source_dir / "Report.md").write_text("First source.", encoding="utf-8")
            (source_dir / "report.pdf").write_bytes(b"%PDF-1.4")
            config_path = Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json"
            argv = [
                "cli.py",
                "--config",
                str(config_path),
                "extract",
                "--input",
                str(source_dir),
                "--output",
                str(temp / "out"),
            ]
            with patch("sys.argv", argv):
                with patch("cli.run_source_extraction") as extract:
                    with self.assertRaisesRegex(SystemExit, "Kollision"):
                        main()
            extract.assert_not_called()
            self.assertFalse((temp / "out").exists())

    def test_batch_directory_reserves_all_candidates_output_name(self):
        from cli import main

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source_dir = temp / "sources"
            source_dir.mkdir()
            (source_dir / "all_candidates.md").write_text("Source text.", encoding="utf-8")
            out_dir = temp / "out"
            out_dir.mkdir()
            aggregate = out_dir / "all_candidates.json"
            aggregate.write_text('{"evidences": ["existing aggregate"]}', encoding="utf-8")
            config_path = Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json"
            argv = [
                "cli.py",
                "--config",
                str(config_path),
                "extract",
                "--input",
                str(source_dir),
                "--output",
                str(out_dir),
            ]
            with patch("sys.argv", argv):
                with patch("cli.run_source_extraction") as extract:
                    with self.assertRaisesRegex(SystemExit, "reserviert"):
                        main()
            extract.assert_not_called()
            self.assertEqual(
                aggregate.read_text(encoding="utf-8"),
                '{"evidences": ["existing aggregate"]}',
            )

    def test_batch_does_not_write_combined_output_when_a_source_fails(self):
        from cli import main

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source_dir = temp / "sources"
            source_dir.mkdir()
            (source_dir / "DOC_A.md").write_text("Policy evidence text.", encoding="utf-8")
            combined = temp / "combined.json"
            config_path = Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json"
            argv = [
                "cli.py",
                "--config",
                str(config_path),
                "extract",
                "--input",
                str(source_dir),
                "--output",
                str(temp / "out"),
                "--combined-output",
                str(combined),
            ]
            with patch("sys.argv", argv):
                with patch("cli.run_source_extraction", side_effect=ValueError("unreadable")):
                    with self.assertRaises(SystemExit) as exc:
                        main()
            self.assertEqual(exc.exception.code, 3)
            self.assertFalse(combined.exists())

    def test_batch_combined_output_is_opt_in_and_keeps_source_provenance(self):
        from cli import main
        from pipeline.config_loader import analysis_fingerprint

        with tempfile.TemporaryDirectory() as temp_dir:
            temp = Path(temp_dir)
            source_dir = temp / "sources"
            source_dir.mkdir()
            (source_dir / "DOC_A.md").write_text("First source.", encoding="utf-8")
            (source_dir / "DOC_B.md").write_text("Second source.", encoding="utf-8")
            combined = temp / "combined.json"
            config_path = Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json"

            def fake_extract(cfg, input_path, output_path, source_id, **kwargs):
                Path(output_path).write_text(
                    json.dumps(
                        {
                            "source_document": Path(input_path).name,
                            "evidences": [],
                            "provenance": {
                                "analysis_sha256": analysis_fingerprint(cfg),
                                "source_id": source_id,
                                "source_sha256": f"hash-{source_id}",
                            },
                        }
                    ),
                    encoding="utf-8",
                )
                return {"processable_chunks": 1, "evidence_count": 0, "failed_chunks": []}

            argv = [
                "cli.py",
                "--config",
                str(config_path),
                "extract",
                "--input",
                str(source_dir),
                "--output",
                str(temp / "out"),
                "--combined-output",
                str(combined),
            ]
            with patch("sys.argv", argv):
                with patch("cli.run_source_extraction", side_effect=fake_extract):
                    main()

            result = json.loads(combined.read_text(encoding="utf-8"))
            self.assertEqual(result["evidences"], [])
            self.assertEqual(
                [record["source_id"] for record in result["provenance"]["sources"]],
                ["DOC_A", "DOC_B"],
            )

    def test_cli_routes_descriptive_config_without_bayesian_update(self):
        from cli import main
        from pipeline.config_loader import analysis_fingerprint, load_config

        config_path = Path(__file__).resolve().parent.parent / "config" / "sahel_h3_supplement.json"
        cfg = load_config(config_path)
        evidence = ProcessEvidence(
            evidence_id="H3-CLI-1",
            case_unit="Zentralmali",
            phase="2017-2020",
            source_node="H3_Staatliche_Repression",
            target_node="5_Territoriale_Gewaltkonkurrenz",
            test_type="Smoking_Gun",
            mechanism_direction="stuetzt_H3",
            evidence_quote="Security force abuse directly preceded community members joining the armed group.",
            source_citation="Study 2025, p. 12",
            source_id="Study_2025",
            verified_by_human=True,
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            input_path = Path(temp_dir) / "h3.json"
            input_path.write_text(
                json.dumps(
                    {
                        "source_document": "h3.json",
                        "evidences": [evidence.model_dump()],
                        "provenance": {
                            "analysis_mode": cfg.analysis_mode,
                            "analysis_sha256": analysis_fingerprint(cfg),
                        },
                    }
                ),
                encoding="utf-8",
            )
            argv = ["cli.py", "--config", str(config_path), "analyze", "--input", str(input_path)]
            with patch("sys.argv", argv):
                with patch("builtins.print") as print_result:
                    main()
            self.assertEqual(json.loads(print_result.call_args.args[0])["mode"], "descriptive")

            with patch("sys.argv", argv + ["--sensitivity"]):
                with self.assertRaisesRegex(SystemExit, "deskriptiven Analysemodus"):
                    main()

    def test_cli_rejects_alpha_outside_positive_unit_interval(self):
        from cli import main

        config_path = Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json"
        argv = [
            "cli.py",
            "--config",
            str(config_path),
            "analyze",
            "--input",
            "unused.json",
            "--alpha",
            "0",
        ]
        with patch("sys.argv", argv):
            with self.assertRaises(SystemExit) as exc:
                main()
        self.assertEqual(exc.exception.code, 2)

    def test_malformed_llm_json_is_reported_as_validation_error(self):
        from pipeline.llm_client import _validate_items_individually

        with self.assertRaisesRegex(ValueError, "Ungültiges JSON"):
            _validate_items_individually("{not-json}", "DOC", self.cfg)

    def test_plain_markdown_chunking_keeps_long_source(self):
        source = ("A policy change affected public-service delivery.\n\n" * 50).strip()
        chunks, _, truncated = chunk_markdown_text(
            source,
            pages_per_chunk=2,
            overlap_pages=1,
            max_chars=500,
            overlap_chars=50,
        )
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(len(chunk) <= 500 for _, _, chunk in chunks))
        self.assertEqual(truncated, [])
        self.assertIn("public-service delivery", "\n".join(chunk for _, _, chunk in chunks))

    def test_oversized_page_groups_split_without_losing_page_markers(self):
        chunks, _, truncated = chunk_page_texts(
            [(4, "A" * 220), (5, "B" * 220)],
            pages_per_chunk=2,
            overlap_pages=0,
            max_chars=300,
            overlap_chars=25,
        )
        self.assertEqual(truncated, [])
        self.assertTrue(all(len(text) <= 300 for _, _, text in chunks))
        self.assertTrue(all("**[Originalseite " in text for _, _, text in chunks))
        self.assertEqual({start for start, _, _ in chunks}, {4, 5})

    def test_text_pdf_reader_preserves_original_page_numbers(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "policy.pdf"
            _write_text_pdf(
                pdf_path,
                "A searchable policy document page with extractable text.",
            )

            text, page_count, pages_without_text = read_source_text(pdf_path)

        self.assertIn("**[Originalseite 1]**", text)
        self.assertEqual(page_count, 1)
        self.assertEqual(pages_without_text, [])

    def test_pdf_page_count_includes_blank_pages(self):
        class FakePage:
            def __init__(self, text):
                self.text = text

            def extract_text(self):
                return self.text

        class FakePdf:
            is_encrypted = False
            pages = [FakePage("Text on the first page."), FakePage("")]

        with patch("pypdf.PdfReader", return_value=FakePdf()):
            with tempfile.TemporaryDirectory() as temp_dir:
                pdf_path = Path(temp_dir) / "mixed.pdf"
                pdf_path.write_bytes(b"%PDF-1.4")
                text, page_count, pages_without_text = read_source_text(pdf_path)

        self.assertIn("**[Originalseite 1]**", text)
        self.assertEqual(page_count, 2)
        self.assertEqual(pages_without_text, [2])

    def test_pdf_without_text_layer_reports_ocr_requirement(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "scanned.pdf"
            _write_text_pdf(pdf_path, "")

            with self.assertRaisesRegex(ValueError, "OCR"):
                read_source_text(pdf_path)

    def test_pdf_dry_run_chunks_text_without_calling_provider(self):
        page_text = "Policy implementation evidence can be checked in the source. " * 20
        with tempfile.TemporaryDirectory() as temp_dir:
            pdf_path = Path(temp_dir) / "policy.pdf"
            output_path = Path(temp_dir) / "candidates.json"
            _write_text_pdf(pdf_path, page_text)

            result = run_source_extraction(
                self.cfg,
                pdf_path,
                output_path,
                dry_run=True,
            )

        self.assertEqual(result["source_pages"], 1)
        self.assertEqual(result["processable_chunks"], 1)
        self.assertFalse(output_path.exists())

    def test_dotenv_loading_preserves_existing_environment_values(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            env_path = Path(temp_dir) / ".env"
            env_path.write_text(
                "PT_TEST_DOTENV_FROM_FILE=file-value\n"
                "PT_TEST_DOTENV_PRECEDENCE=file-value\n",
                encoding="utf-8",
            )
            with patch.dict(
                os.environ,
                {"PT_TEST_DOTENV_PRECEDENCE": "process-value"},
                clear=False,
            ):
                load_provider_env(temp_dir)
                self.assertEqual(os.environ["PT_TEST_DOTENV_FROM_FILE"], "file-value")
                self.assertEqual(os.environ["PT_TEST_DOTENV_PRECEDENCE"], "process-value")

    def test_source_extraction_writes_unverified_candidates_and_review(self):
        quote = "The coalition gained authority."
        source_text = "Policy actors changed the administrative allocation and expanded municipal access. " * 20
        evidence = ProcessEvidence(
            evidence_id="MODEL-1",
            case_unit="Case_A",
            phase="2016-2020",
            source_node="1_Agenda_Setting",
            target_node="2_Coalition_Building",
            test_type="Hoop",
            mechanism_direction="supports_H1",
            evidence_quote=quote,
            source_citation="Example 2025, p. 12",
        )
        batch = CaseExtractionBatch(source_document="policy.md", evidences=[evidence])

        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "policy.md"
            output_path = Path(temp_dir) / "candidates.json"
            source_path.write_text(source_text, encoding="utf-8")

            with patch("pipeline.extraction.extract_with_retry", return_value=batch) as extract:
                result = run_source_extraction(
                    self.cfg,
                    source_path,
                    output_path,
                    delay_s=0,
                    keep_checkpoints=True,
                )

            output = json.loads(output_path.read_text(encoding="utf-8"))
            review_text = Path(result["review_path"]).read_text(encoding="utf-8")
            metadata = json.loads(Path(result["metadata_path"]).read_text(encoding="utf-8"))
            self.assertEqual(result["evidence_count"], 1)
            self.assertEqual(extract.call_count, 1)
            self.assertFalse(output["evidences"][0]["verified_by_human"])
            self.assertEqual(output["evidences"][0]["source_id"], "policy")
            self.assertIn("Human Review", review_text)
            self.assertEqual(metadata["provider"], "nvidia")
            self.assertEqual(metadata["source_id"], "policy")
            self.assertEqual(metadata["source_sha256"], hashlib.sha256(source_text.encode("utf-8")).hexdigest())
            self.assertIn("config_sha256", metadata)
            self.assertEqual(
                output["provenance"]["analysis_sha256"],
                metadata["analysis_sha256"],
            )
            self.assertEqual(output["provenance"]["source_sha256"], metadata["source_sha256"])
            self.assertIn("prompt_version", metadata)
            self.assertIn("generated_at_utc", metadata)
            self.assertIn("ZU KURZ", review_text)

            with patch("pipeline.extraction.extract_with_retry", side_effect=AssertionError("cache miss")):
                resumed = run_source_extraction(
                    self.cfg,
                    source_path,
                    output_path,
                    delay_s=0,
                    resume=True,
                    keep_checkpoints=True,
                )
            self.assertEqual(resumed["cached_chunks"], 1)

    def test_source_extraction_removes_checkpoints_after_success_by_default(self):
        batch = CaseExtractionBatch(source_document="policy.md", evidences=[])
        source_text = "Policy evidence can be checked in the source. " * 20
        with tempfile.TemporaryDirectory() as temp_dir:
            source_path = Path(temp_dir) / "policy.md"
            output_path = Path(temp_dir) / "candidates.json"
            source_path.write_text(source_text, encoding="utf-8")
            with patch("pipeline.extraction.extract_with_retry", return_value=batch):
                run_source_extraction(self.cfg, source_path, output_path, delay_s=0)
            self.assertTrue(output_path.is_file())
            self.assertFalse((output_path.parent / ".candidates_checkpoints").exists())

    def test_build_prompt_from_config_includes_generic_fallback_guidance(self):
        from pipeline.llm_client import build_prompt_from_config

        prompt = build_prompt_from_config(self.cfg, "Sample excerpt.", "DOC1")
        self.assertIn("Kontext-/Fallback-Einheiten", prompt)
        self.assertIn("Context_Other", prompt)
        self.assertIn("Fallback-Phasen", prompt)
        self.assertIn("Pre_2010", prompt)
        self.assertIn("Methodik-Hinweis (strenge Anti-Inflation-Regel): 'Hoop'", prompt)
        self.assertIn("Granularität & Empirie-Gebot", prompt)
        self.assertIn("Aufzählung", prompt)

    def test_build_json_schema_from_config_injects_dynamic_enums(self):
        from pipeline.llm_client import build_json_schema_from_config

        schema = build_json_schema_from_config(self.cfg)
        props = schema["$defs"]["ProcessEvidence"]["properties"]
        self.assertEqual(props["case_unit"]["enum"], self.cfg.case_units)
        self.assertEqual(props["phase"]["enum"], self.cfg.phases)
        self.assertEqual(props["source_node"]["enum"], self.cfg.process_nodes)
        self.assertEqual(props["target_node"]["enum"], self.cfg.process_nodes)
        self.assertEqual(props["test_type"]["enum"], ["Hoop", "Smoking_Gun"])
        self.assertEqual(
            props["mechanism_direction"]["enum"],
            ["ambivalent", "supports_H1", "supports_H2"],
        )
        self.assertIn("implementation_not_rhetoric", props["rule_flags"]["properties"])

    def test_merge_evidence_batches_tags_consensus_conflict_and_single(self):
        base = dict(
            case_unit="Case_A",
            phase="2016-2020",
            source_node="1_Agenda_Setting",
            target_node="2_Coalition_Building",
            source_id="DOC1",
            source_citation="Doc 2025, p. 1",
        )
        batch_a = CaseExtractionBatch(
            source_document="doc1.md",
            evidences=[
                ProcessEvidence(
                    evidence_id="A-1",
                    test_type="Hoop",
                    mechanism_direction="supports_H1",
                    evidence_quote="Coalition actors aligned after repeated agenda failures in parliament.",
                    **base,
                ),
                ProcessEvidence(
                    evidence_id="A-2",
                    test_type="Hoop",
                    mechanism_direction="supports_H1",
                    evidence_quote="Budget committee minutes show regional actors blocking reform drafts.",
                    **base,
                ),
            ],
        )
        batch_b = CaseExtractionBatch(
            source_document="doc1.md",
            evidences=[
                ProcessEvidence(
                    evidence_id="B-1",
                    test_type="Hoop",
                    mechanism_direction="supports_H1",
                    evidence_quote="Coalition actors aligned after repeated agenda failures in parliament.",
                    **base,
                ),
                ProcessEvidence(
                    evidence_id="B-2",
                    test_type="Smoking_Gun",
                    mechanism_direction="supports_H2",
                    evidence_quote="Budget committee minutes show regional actors blocking reform drafts.",
                    **base,
                ),
                ProcessEvidence(
                    evidence_id="B-3",
                    test_type="Hoop",
                    mechanism_direction="supports_H2",
                    evidence_quote="External donor conditionality shifted ministry priorities in 2018.",
                    **base,
                ),
            ],
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            p_a = Path(temp_dir) / "coder_a.json"
            p_b = Path(temp_dir) / "coder_b.json"
            out_p = Path(temp_dir) / "merged.json"
            p_a.write_text(batch_a.model_dump_json(), encoding="utf-8")
            p_b.write_text(batch_b.model_dump_json(), encoding="utf-8")

            stats = merge_evidence_batches(self.cfg, [("model_a", p_a), ("model_b", p_b)], out_p)
            review_md = Path(stats["review_path"]).read_text(encoding="utf-8")
            permuted_out = Path(temp_dir) / "permuted.json"
            merge_evidence_batches(
                self.cfg,
                [("model_b", p_b), ("model_a", p_a)],
                permuted_out,
            )
            quorum_stats = merge_evidence_batches(
                self.cfg,
                [("model_a", p_a), ("model_b", p_b)],
                Path(temp_dir) / "quorum.json",
                min_coders=2,
            )
            self.assertEqual(
                json.loads(out_p.read_text(encoding="utf-8"))["evidences"],
                json.loads(permuted_out.read_text(encoding="utf-8"))["evidences"],
            )

        self.assertEqual(stats["consensus_count"], 1)
        self.assertEqual(stats["conflict_count"], 2)
        self.assertEqual(stats["single_coder_count"], 1)
        self.assertEqual(stats["merged_count"], 4)
        self.assertEqual(quorum_stats["filtered_by_quorum"], 1)
        self.assertEqual(quorum_stats["merged_count"], 3)
        self.assertIn("Zu klärende Kandidaten (Action Required)", review_md)
        self.assertIn("Modell-Konflikt (", review_md)
        self.assertIn("Unauffällige Kandidaten", review_md)

    def test_merge_refuses_to_overwrite_an_input_file(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            cases = [
                (Path(temp_dir) / "source.json", Path(temp_dir) / "source.json"),
                (Path(temp_dir) / "merged_review.md", Path(temp_dir) / "merged.json"),
            ]
            for input_path, output_path in cases:
                with self.subTest(input_path=input_path.name):
                    original_content = "keep this input intact"
                    input_path.write_text(original_content, encoding="utf-8")

                    with self.assertRaisesRegex(ValueError, "darf keine Eingabedatei überschreiben"):
                        merge_evidence_batches(
                            self.cfg,
                            [("coder", input_path)],
                            output_path,
                        )

                    self.assertEqual(input_path.read_text(encoding="utf-8"), original_content)

    def test_extraction_refuses_to_overwrite_metadata_input(self):
        with tempfile.TemporaryDirectory() as temp_dir:
                    input_path = Path(temp_dir) / "candidates.meta.json"
                    original_content = "keep this source intact"
                    input_path.write_text(original_content, encoding="utf-8")
                    output_path = Path(temp_dir) / "candidates.json"

                    with self.assertRaisesRegex(ValueError, "Metadatendatei darf die Quelldatei nicht überschreiben"):
                        run_source_extraction(self.cfg, input_path, output_path, dry_run=True)

                    self.assertEqual(input_path.read_text(encoding="utf-8"), original_content)

    def test_merge_validates_threshold_and_quorum(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            output_path = Path(temp_dir) / "merged.json"
            for kwargs in (
                {"quote_similarity": -0.01},
                {"quote_similarity": 1.01},
                {"quote_similarity": float("nan")},
                {"min_coders": 0},
            ):
                with self.subTest(kwargs=kwargs):
                    with self.assertRaises(ValueError):
                        merge_evidence_batches(self.cfg, [], output_path, **kwargs)

    def test_merge_uses_citation_when_source_id_is_missing(self):
        from pipeline.merge import _canonical_source_key

        common = dict(
            case_unit="Case_A",
            phase="2016-2020",
            source_node="1_Agenda_Setting",
            target_node="2_Coalition_Building",
            test_type="Hoop",
            mechanism_direction="supports_H1",
            evidence_quote="A sufficiently long identical evidence quote.",
            source_citation="Doe 2025, p. 12",
        )
        first = ProcessEvidence(evidence_id="MODEL_A-1", **common)
        second = ProcessEvidence(evidence_id="MODEL_B-1", **common)

        self.assertEqual(_canonical_source_key(first), _canonical_source_key(second))

    def test_sensitivity_and_woe_diagnostics(self):
        from pipeline.bayes_3h import compute_sensitivity_and_woe

        ev = ProcessEvidence(
            evidence_id="W-1",
            case_unit="Case_A",
            phase="2016-2020",
            source_node="3_Policy_Adoption",
            target_node="4_Implementation",
            test_type="Smoking_Gun",
            mechanism_direction="supports_H1",
            rule_flags={"implementation_not_rhetoric": True},
            evidence_quote="Parliament enacted binding enforcement rules after committee hearings.",
            source_citation="Study 2025, p. 10",
            source_id="STUDY1",
            verified_by_human=True,
        )
        diag = compute_sensitivity_and_woe(self.cfg, [ev])["Case_A"]
        self.assertIn("STUDY1", diag["study_woe_db"])
        self.assertIn("0.7", diag["alpha_sensitivity"])
        self.assertIn("0.5", diag["gamma_sensitivity"])
        self.assertIn("prior_favoring_H1_internal", diag["prior_sensitivity"])
        self.assertIn("top_hypothesis_stable", diag)

    def test_generate_project_codebook_includes_manifest_and_rules(self):
        from pipeline.codebook import generate_project_codebook

        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "sources_manifest.json"
            manifest.write_text(
                json.dumps(
                    {
                        "sources": [
                            {
                                "source_id": "DOC1",
                                "filename": "doc1.md",
                                "citation_short": "Doe (2025)",
                                "full_citation": "Doe, J. (2025): Policy Reform. Journal 1(1), 1-20.",
                                "chunks": 4,
                                "primary_case_focus": "Case_A",
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            out_md = Path(temp_dir) / "CODEBOOK_test.md"
            generate_project_codebook(self.cfg, out_md, manifest)
            text = out_md.read_text(encoding="utf-8")

        self.assertIn("example_policy_tracing", text)
        self.assertIn("Doe, J. (2025): Policy Reform.", text)
        self.assertIn("implementation_not_rhetoric", text)
        self.assertIn("Smoking_Gun|supports_H1", text)

    def test_codebook_reports_missing_explicit_manifest(self):
        from pipeline.codebook import generate_project_codebook

        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "missing_manifest.json"
            output = Path(temp_dir) / "CODEBOOK.md"
            with self.assertRaisesRegex(FileNotFoundError, "Quellenmanifest nicht gefunden"):
                generate_project_codebook(self.cfg, output, manifest)
            self.assertFalse(output.exists())

    def test_codebook_refuses_to_overwrite_its_manifest(self):
        from pipeline.codebook import generate_project_codebook

        with tempfile.TemporaryDirectory() as temp_dir:
            manifest = Path(temp_dir) / "sources_manifest.json"
            original_content = json.dumps({"sources": []})
            manifest.write_text(original_content, encoding="utf-8")

            with self.assertRaisesRegex(ValueError, "darf das Quellenmanifest nicht überschreiben"):
                generate_project_codebook(self.cfg, manifest, manifest)

            self.assertEqual(manifest.read_text(encoding="utf-8"), original_content)

    def test_kiconnect_openai_compatible_provider_uses_env_endpoint(self):
        from pipeline.llm_client import extract_with_retry

        dummy_batch = CaseExtractionBatch(source_document="DOC1", evidences=[])
        with patch.dict(
            os.environ,
            {
                "KICONNECT_BASE_URL": "https://example.invalid/api/v1",
                "KICONNECT_API_KEY": "test-key",
            },
            clear=False,
        ):
            with patch("pipeline.llm_client._call_openai_compatible", return_value=dummy_batch) as mock_call:
                res = extract_with_retry(self.cfg, "Sample excerpt.", "DOC1", provider="kiconnect")
        self.assertEqual(res.evidences, [])
        mock_call.assert_called_once()
        args, _ = mock_call.call_args
        self.assertEqual(args[3], "https://example.invalid/api/v1/chat/completions")
        self.assertEqual(args[5], "inferenz-mistral-small-4-119b")

    def test_edge_direction_rules_enforce_allowed_and_forbidden_directions(self):
        cfg_data = self.cfg.model_dump()
        cfg_data["coding_rules"] = {
            **cfg_data.get("coding_rules", {}),
            "edge_direction_rules": [
                {
                    "edges": [["1_Agenda_Setting", "2_Coalition_Building"]],
                    "allowed_directions": ["supports_H1"],
                }
            ],
        }
        cfg = self.cfg.__class__.model_validate(cfg_data)
        bad_ev = ProcessEvidence(
            evidence_id="E-1",
            case_unit="Case_A",
            phase="2016-2020",
            source_node="1_Agenda_Setting",
            target_node="2_Coalition_Building",
            test_type="Hoop",
            mechanism_direction="supports_H2",
            evidence_quote="The coalition gained authority across the district.",
            source_citation="Example 2025, p. 12",
        )
        with self.assertRaisesRegex(ValueError, "Logischer Widerspruch"):
            bad_ev.validate_against_config(cfg)

    def test_merge_conflict_policy_majority_collapses_cluster(self):
        from pipeline.merge import merge_evidence_batches

        quote = "The army committed crimes on nomadic pastoralists and extorted money."
        base_kw = dict(
            evidence_id="E-1",
            source_node="1_Agenda_Setting",
            target_node="2_Coalition_Building",
            test_type="Hoop",
            mechanism_direction="supports_H1",
            evidence_quote=quote,
            source_citation="Study 2025, p. 5",
            source_id="STUDY1",
        )
        ev_a = ProcessEvidence(case_unit=self.cfg.case_units[0], phase=self.cfg.phases[0], **base_kw)
        ev_b = ProcessEvidence(case_unit=self.cfg.case_units[0], phase=self.cfg.phases[0], **base_kw)
        ev_c = ProcessEvidence(case_unit=self.cfg.case_units[0], phase=self.cfg.phases[1], **base_kw)

        with tempfile.TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            for name, ev in (("a.json", ev_a), ("b.json", ev_b), ("c.json", ev_c)):
                (tmp / name).write_text(
                    CaseExtractionBatch(source_document=name, evidences=[ev]).model_dump_json(),
                    encoding="utf-8",
                )
            out_path = tmp / "merged.json"
            stats = merge_evidence_batches(
                self.cfg,
                [("m1", tmp / "a.json"), ("m2", tmp / "b.json"), ("m3", tmp / "c.json")],
                out_path,
                min_coders=2,
                conflict_policy="majority",
            )
            merged = json.loads(out_path.read_text(encoding="utf-8"))
        self.assertEqual(stats["merged_count"], 1)
        self.assertEqual(stats["conflict_policy"], "majority")
        self.assertEqual(merged["evidences"][0]["phase"], self.cfg.phases[0])
        self.assertFalse(merged["evidences"][0]["verified_by_human"])

    def test_cli_extract_edge_filter_dry_run(self):
        import subprocess
        import sys

        with tempfile.TemporaryDirectory() as temp_dir:
            tmp = Path(temp_dir)
            cfg_path = tmp / "cfg.json"
            src_path = tmp / "doc.md"
            out_path = tmp / "out.json"
            cfg_path.write_text(self.cfg.model_dump_json(), encoding="utf-8")
            src_path.write_text("Policy actors changed the administrative allocation. " * 20, encoding="utf-8")
            proc = subprocess.run(
                [
                    sys.executable,
                    "cli.py",
                    "--config",
                    str(cfg_path),
                    "extract",
                    "--input",
                    str(src_path),
                    "--output",
                    str(out_path),
                    "--edge",
                    "1_Agenda_Setting->2_Coalition_Building",
                    "--dry-run",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
        self.assertEqual(proc.returncode, 0, msg=proc.stderr)
        self.assertIn("Dry-run OK", proc.stdout)


if __name__ == "__main__":
    unittest.main()
