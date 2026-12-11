"""Unit-Tests für externe Projekt-Konfiguration und Graph-Integrität."""

import math
import unittest
from pathlib import Path

from pydantic import ValidationError

from pipeline.bayes_3h import (
    compute_control_node_diagnostics,
    compute_descriptive_summary,
    compute_multi_hypothesis_posteriors,
)
from pipeline.config_loader import PipelineConfig, load_config
from pipeline.models import ProcessEvidence


def _generic_config(gamma_within_study: float = 0.5) -> dict:
    return {
        "project_name": "generic_policy_case",
        "schema_version": "1.0",
        "case_units": ["municipality-a"],
        "phases": ["before", "after"],
        "process_nodes": ["policy_change", "implementation"],
        "allowed_edges": [["policy_change", "implementation"]],
        "coding_rules": {
            "required_flags": [
                {"name": "implementation_evidence", "edges": [["policy_change", "implementation"]]}
            ]
        },
        "bayesian": {
            "hypotheses": ["mechanism-a", "mechanism-b"],
            "prior": {"mechanism-a": 0.5, "mechanism-b": 0.5},
            "gamma_within_study": gamma_within_study,
            "likelihoods": {
                "Trace|supports-a": {"mechanism-a": 0.8, "mechanism-b": 0.3},
                "Trace|supports-b": {"mechanism-a": 0.3, "mechanism-b": 0.8},
            },
            "absence_rules": [
                {
                    "name": "no-observed-a-trace",
                    "match_any": [{"mechanism_direction": "supports-b"}],
                    "likelihoods": {"mechanism-a": 0.4, "mechanism-b": 0.9},
                }
            ],
        },
        "qa_settings": {},
        "provider_defaults": {},
    }


class TestConfigAndMath(unittest.TestCase):
    def test_example_config_valid(self):
        cfg_path = Path(__file__).resolve().parent.parent / "config" / "example_policy_tracing.json"
        cfg = load_config(cfg_path)
        self.assertEqual(cfg.project_name, "example_policy_tracing")
        self.assertEqual(len(cfg.allowed_edges), 5)
        self.assertAlmostEqual(sum(cfg.bayesian.prior.values()), 1.0, places=9)
        self.assertEqual(cfg.case_units, cfg.regions)
        self.assertEqual(cfg.target_case_units, cfg.target_regions)

    def test_generic_config_without_region_or_hypothesis_conventions(self):
        parsed = PipelineConfig.model_validate(_generic_config())
        legacy_cfg = _generic_config()
        legacy_cfg["regions"] = legacy_cfg.pop("case_units")
        legacy_cfg["bayes_3h"] = legacy_cfg.pop("bayesian")
        parsed_legacy = PipelineConfig.model_validate(legacy_cfg)
        self.assertEqual(parsed_legacy.case_units, parsed.case_units)
        self.assertEqual(parsed_legacy.bayesian, parsed.bayesian)

        evidence = ProcessEvidence(
            evidence_id="GEN-01",
            case_unit="municipality-a",
            phase="after",
            source_node="policy_change",
            target_node="implementation",
            test_type="Trace",
            mechanism_direction="supports-a",
            rule_flags={"implementation_evidence": True},
            evidence_quote="This is a sufficiently long policy evidence quote.",
            source_citation="Study 2025",
            verified_by_human=True,
        )
        evidence.validate_against_config(parsed)

        result = compute_multi_hypothesis_posteriors(
            parsed,
            [evidence],
            coverage={("municipality-a", "before"), ("municipality-a", "after")},
        )
        self.assertEqual(set(result), {"municipality-a"})
        self.assertEqual(
            set(result["municipality-a"]["probs"]),
            {"mechanism-a", "mechanism-b"},
        )
        self.assertEqual(result["municipality-a"]["absence"], ["no-observed-a-trace"])
        self.assertTrue(math.isclose(sum(result["municipality-a"]["probs"].values()), 1.0))

    def test_generic_required_flag_is_enforced(self):
        cfg_path = Path(__file__).resolve().parent.parent / "config" / "sahel_study.json"
        cfg = load_config(cfg_path)
        evidence = ProcessEvidence(
            evidence_id="T-02",
            case_unit="Zentralmali",
            phase="2017-2020",
            source_node="3_Elitenkooptation_Spaltung",
            target_node="4_Governance_Substitution",
            test_type="Smoking_Gun",
            mechanism_direction="stuetzt_H1",
            evidence_quote="Ein ausreichend langer Beleg zur Testcodierung.",
            source_citation="Test 2024, S. 2",
        )
        with self.assertRaisesRegex(ValueError, "governance_not_violence"):
            evidence.validate_against_config(cfg)

    def test_gamma_range_matches_documented_interval(self):
        self.assertEqual(PipelineConfig.model_validate(_generic_config(1.0)).bayesian.gamma_within_study, 1.0)
        with self.assertRaises(ValidationError):
            PipelineConfig.model_validate(_generic_config(0.0))

    def test_absence_rule_values_are_validated(self):
        cfg_data = _generic_config()
        cfg_data["bayesian"]["absence_rules"][0]["match_any"] = [
            {"mechanism_direction": "typo-direction"}
        ]
        with self.assertRaisesRegex(ValueError, "unbekannte Werte"):
            PipelineConfig.model_validate(cfg_data)

    def test_empty_absence_match_lists_are_rejected(self):
        cfg_data = _generic_config()
        cfg_data["bayesian"]["absence_rules"][0]["match_any"] = [
            {"mechanism_direction": []}
        ]
        with self.assertRaisesRegex(ValueError, "leere Match-Liste"):
            PipelineConfig.model_validate(cfg_data)

    def test_absence_updates_are_skipped_without_complete_phase_coverage(self):
        cfg = PipelineConfig.model_validate(_generic_config())
        result = compute_multi_hypothesis_posteriors(cfg, [])["municipality-a"]
        self.assertEqual(result["absence"], [])
        self.assertEqual(
            result["absence_not_assessed"],
            [{"rule": "no-observed-a-trace", "missing_phases": ["before", "after"]}],
        )

        covered = compute_multi_hypothesis_posteriors(
            cfg,
            [],
            coverage={("municipality-a", "before"), ("municipality-a", "after")},
        )["municipality-a"]
        self.assertEqual(covered["absence"], ["no-observed-a-trace"])
        self.assertEqual(covered["absence_not_assessed"], [])

    def test_h3_supplement_is_descriptive_and_never_computes_a_posterior(self):
        cfg_path = Path(__file__).resolve().parent.parent / "config" / "sahel_h3_supplement.json"
        cfg = load_config(cfg_path)
        self.assertEqual(cfg.analysis_mode, "descriptive")
        self.assertIsNone(cfg.bayesian)

        evidence = ProcessEvidence(
            evidence_id="H3-01",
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
        evidence.validate_against_config(cfg)

        result = compute_descriptive_summary(cfg, [evidence])
        phase = result["case_units"]["Zentralmali"]["phases"]["2017-2020"]
        self.assertEqual(phase["evidence_count"], 1)
        self.assertEqual(phase["by_test_and_direction"], {"Smoking_Gun|stuetzt_H3": 1})
        with self.assertRaisesRegex(ValueError, "nicht aktiviert"):
            compute_multi_hypothesis_posteriors(cfg, [evidence])

    def test_control_node_diagnostics_distinguishes_context_mediator_and_none(self):
        raw_cfg = _generic_config()
        raw_cfg["case_units"] = ["unit-context", "unit-mediator", "unit-none"]
        raw_cfg["process_nodes"] = ["trigger", "core", "control", "outcome"]
        raw_cfg["control_nodes"] = ["control"]
        raw_cfg["outcome_nodes"] = ["outcome"]
        raw_cfg["allowed_edges"] = [
            ["trigger", "core"],
            ["core", "outcome"],
            ["trigger", "control"],
            ["control", "core"],
            ["control", "outcome"],
        ]
        raw_cfg["coding_rules"]["required_flags"] = []
        cfg = PipelineConfig.model_validate(raw_cfg)

        evs = [
            # unit-context: control -> outcome + main evidence in same study/phase
            ProcessEvidence(
                evidence_id="C-1", case_unit="unit-context", phase="after",
                source_node="trigger", target_node="core", test_type="Trace",
                mechanism_direction="supports-a", evidence_quote="Main trigger evidence in unit-context.",
                source_citation="S1", source_id="S1", verified_by_human=True,
            ),
            ProcessEvidence(
                evidence_id="C-2", case_unit="unit-context", phase="after",
                source_node="control", target_node="outcome", test_type="Trace",
                mechanism_direction="supports-a", evidence_quote="Control directly affects outcome in unit-context.",
                source_citation="S1", source_id="S1", verified_by_human=True,
            ),
            # unit-mediator: trigger -> control -> core
            ProcessEvidence(
                evidence_id="M-1", case_unit="unit-mediator", phase="after",
                source_node="trigger", target_node="control", test_type="Trace",
                mechanism_direction="supports-a", evidence_quote="Trigger causes control in unit-mediator.",
                source_citation="S2", source_id="S2", verified_by_human=True,
            ),
            ProcessEvidence(
                evidence_id="M-2", case_unit="unit-mediator", phase="after",
                source_node="control", target_node="core", test_type="Trace",
                mechanism_direction="supports-a", evidence_quote="Control bridges to core in unit-mediator.",
                source_citation="S2", source_id="S2", verified_by_human=True,
            ),
        ]
        diag = compute_control_node_diagnostics(cfg, evs)["control"]
        self.assertEqual(diag["case_units"]["unit-context"]["role_assessment"], "context_moderator_candidate")
        self.assertEqual(diag["case_units"]["unit-context"]["cooccurrence_with_main"]["cooccurrence_rate_given_control"], 1.0)
        self.assertEqual(diag["case_units"]["unit-mediator"]["role_assessment"], "mediator_candidate")
        self.assertEqual(diag["case_units"]["unit-none"]["role_assessment"], "no_clear_influence")
        self.assertEqual(diag["cross_case_summary"]["active_units"], ["unit-context", "unit-mediator"])

        bad_cfg = _generic_config()
        bad_cfg["control_nodes"] = ["nonexistent"]
        with self.assertRaises(ValidationError):
            PipelineConfig.model_validate(bad_cfg)

    def test_cap_evidences_per_study_and_robustness_matrix(self):
        from pipeline.bayes_3h import cap_evidences_per_study, compute_robustness_matrix
        from pipeline.models import ProcessEvidence

        raw_cfg = _generic_config()
        raw_cfg["coding_rules"]["required_flags"] = []
        raw_cfg["bayesian"]["likelihoods"]["Trace|ambivalent"] = {"mechanism-a": 0.45, "mechanism-b": 0.45}
        cfg = PipelineConfig.model_validate(raw_cfg)
        unit = cfg.target_case_units[0]
        phase = cfg.target_phases[0]
        src, dst = cfg.allowed_edges[0]
        t_type = cfg.bayesian.test_types[0] if hasattr(cfg.bayesian, "test_types") else "Trace"
        evs = [
            ProcessEvidence(
                evidence_id=f"S1-{i}",
                case_unit=unit,
                phase=phase,
                source_node=src,
                target_node=dst,
                test_type=t_type,
                mechanism_direction="supports-a",
                evidence_quote=f"empirical quote from big study item {i}",
                source_citation="BigStudy, 2024",
                source_id="BigStudy",
                verified_by_human=True,
            )
            for i in range(10)
        ] + [
            ProcessEvidence(
                evidence_id="S2-1",
                case_unit=unit,
                phase=phase,
                source_node=src,
                target_node=dst,
                test_type=t_type,
                mechanism_direction="supports-a",
                evidence_quote="empirical quote from small study item 1",
                source_citation="SmallStudy, 2024",
                source_id="SmallStudy",
                verified_by_human=True,
            )
        ]
        capped = cap_evidences_per_study(evs, max_per_study=3)
        self.assertEqual(len([e for e in capped if e.source_id == "BigStudy"]), 3)
        self.assertEqual(len([e for e in capped if e.source_id == "SmallStudy"]), 1)

        rob = compute_robustness_matrix(cfg, evs, conservatism=0.7, max_per_study=3)
        self.assertIn("equal_test_type", rob)
        self.assertIn("capped_per_study", rob)
        self.assertIn("capped_equal_test_type", rob)
        self.assertEqual(rob["parameters"]["max_per_study"], 3)
        self.assertEqual(rob["one_vote_per_study"][unit]["study_count"], 2)
        self.assertEqual(rob["one_vote_per_study"][unit]["votes"], {"supports-a_dominant": 2})

    def test_audit_corpus_and_coverage_template_and_iteration_stage(self):
        from pipeline.audit import audit_corpus, build_coverage_template
        from pipeline.config_loader import check_likelihood_discrimination
        from pipeline.models import CoverageManifest, ProcessEvidence

        raw_cfg = _generic_config()
        raw_cfg["iteration_stage"] = "exploratory_revision"
        raw_cfg["coding_rules"]["required_flags"] = []
        raw_cfg["bayesian"]["hypotheses"] = ["H1_single", "H1xH2_interaction"]
        raw_cfg["bayesian"]["prior"] = {"H1_single": 0.5, "H1xH2_interaction": 0.5}
        raw_cfg["bayesian"]["likelihoods"] = {
            "Trace|supports-a": {"H1_single": 0.8, "H1xH2_interaction": 0.6},
            "Trace|supports-b": {"H1_single": 0.2, "H1xH2_interaction": 0.6},
        }
        raw_cfg["bayesian"]["absence_rules"] = []
        cfg = PipelineConfig.model_validate(raw_cfg)
        self.assertEqual(cfg.iteration_stage, "exploratory_revision")
        warns = check_likelihood_discrimination(cfg)
        self.assertTrue(any("Komplexitäts-Prior-Hinweis" in w for w in warns))

        unit = cfg.target_case_units[0]
        phase = cfg.target_phases[0]
        src, dst = cfg.allowed_edges[0]
        evs = [
            ProcessEvidence(
                evidence_id=f"A-{i}",
                case_unit=unit,
                phase=phase,
                source_node=src,
                target_node=dst,
                test_type="Trace",
                mechanism_direction="supports-a",
                evidence_quote="The empirical mechanism was clearly observed in the field report number one.",
                source_citation="Study1",
                source_id="Study1",
                verified_by_human=True,
            )
            for i in range(5)
        ] + [
            ProcessEvidence(
                evidence_id="B-1",
                case_unit=unit,
                phase=phase,
                source_node=src,
                target_node=dst,
                test_type="Trace",
                mechanism_direction="supports-b",
                evidence_quote="The empirical mechanism was clearly observed in the field report number one.",
                source_citation="Study2",
                source_id="Study2",
                verified_by_human=True,
            )
        ]
        rep = audit_corpus(cfg, evs)
        self.assertEqual(rep["verified_evidence_count"], 6)
        self.assertEqual(len(rep["cross_source_duplicate_quotes"]), 1)
        self.assertIn("EN", rep["language_direction_table"])
        self.assertTrue(any("Einzelquellen-Konzentration" in w for w in rep["warnings"]))
        self.assertTrue(any("Phasenschiefe" in w for w in rep["warnings"]))

        tpl = build_coverage_template(cfg, evs)
        manifest = CoverageManifest.model_validate(tpl)
        self.assertEqual(manifest.project_name, cfg.project_name)
        self.assertTrue(all(not r.complete for r in manifest.records))
        first = next(r for r in manifest.records if r.case_unit == unit and r.phase == phase)
        self.assertEqual(first.reviewed_source_ids, ["Study1", "Study2"])

    def test_smoking_gun_anti_inflation_prompt_and_warning(self):
        from pipeline.config_loader import check_likelihood_discrimination
        from pipeline.llm_client import build_prompt_from_config

        raw_cfg = _generic_config()
        raw_cfg["coding_rules"]["hoop_edges"] = [["trigger", "core"]]
        raw_cfg["coding_rules"]["smoking_gun_edges"] = [["core", "outcome"]]
        raw_cfg["coding_rules"]["required_flags"] = []
        raw_cfg["bayesian"]["test_types"] = ["Hoop", "Smoking_Gun"]
        raw_cfg["bayesian"]["likelihoods"] = {
            "Hoop|supports-a": {"mechanism-a": 0.7, "mechanism-b": 0.3},
            "Hoop|supports-b": {"mechanism-a": 0.3, "mechanism-b": 0.7},
            "Smoking_Gun|supports-a": {"mechanism-a": 0.85, "mechanism-b": 0.15},
            "Smoking_Gun|supports-b": {"mechanism-a": 0.15, "mechanism-b": 0.85},
        }
        cfg = PipelineConfig.model_validate(raw_cfg)
        prompt = build_prompt_from_config(cfg, "chunk text", "doc.md")
        self.assertIn("strenge Anti-Inflation-Regel", prompt)
        self.assertIn("KEIN Automatismus für 'Smoking_Gun'", prompt)
        self.assertIn("Kandidaten-Kanten für Smoking_Gun", prompt)
        warns = check_likelihood_discrimination(cfg)
        self.assertTrue(any("Testtyp-Design-Hinweis" in w for w in warns))

    def test_model_fit_by_phase_pooled_and_spot_check_dropped(self):
        import json
        import tempfile
        from pathlib import Path
        from pipeline.audit import audit_corpus
        from pipeline.bayes_3h import compute_robustness_matrix
        from pipeline.merge import merge_evidence_batches
        from pipeline.models import ProcessEvidence

        raw_cfg = _generic_config()
        raw_cfg["coding_rules"]["required_flags"] = []
        raw_cfg["bayesian"]["likelihoods"]["Trace|ambivalent"] = {"mechanism-a": 0.45, "mechanism-b": 0.45}
        cfg = PipelineConfig.model_validate(raw_cfg)
        unit = cfg.target_case_units[0]
        phase = cfg.target_phases[0]
        src, dst = cfg.allowed_edges[0]

        evs = [
            ProcessEvidence(
                evidence_id=f"MF-{i}",
                case_unit=unit,
                phase=phase,
                source_node=src,
                target_node=dst,
                test_type="Trace",
                mechanism_direction="ambivalent" if i < 4 else "supports-a",
                evidence_quote=f"observed field evidence text number {i} for model fit check",
                source_citation="S1",
                source_id="S1",
                verified_by_human=True,
            )
            for i in range(6)
        ]
        rep = audit_corpus(cfg, evs)
        self.assertAlmostEqual(rep["model_fit_check"][unit]["non_directional_share"], 0.6667, places=3)
        self.assertTrue(any("Model-Fit-/Residual-Hinweis" in w for w in rep["warnings"]))

        rob = compute_robustness_matrix(cfg, evs, conservatism=0.7, max_per_study=3)
        self.assertIn("by_phase_pooled", rob)
        self.assertEqual(rob["by_phase_pooled"][unit]["study_phase_pairs"], 1)

        with tempfile.TemporaryDirectory() as tmp:
            t = Path(tmp)
            a_path = t / "a.json"
            b_path = t / "b.json"
            out_path = t / "merged.json"
            a_path.write_text(
                json.dumps(
                    {
                        "evidences": [
                            {
                                "evidence_id": "D1",
                                "case_unit": unit,
                                "phase": phase,
                                "source_node": src,
                                "target_node": dst,
                                "test_type": "Trace",
                                "mechanism_direction": "ambivalent",
                                "evidence_quote": "Unique single coder ambivalent evidence quote in document alpha.",
                                "source_citation": "S1",
                                "source_id": "S1",
                                "verified_by_human": False,
                            }
                        ]
                    }
                ),
                encoding="utf-8",
            )
            b_path.write_text(json.dumps({"evidences": []}), encoding="utf-8")
            stats = merge_evidence_batches(
                cfg,
                [("coder_a", a_path), ("coder_b", b_path)],
                out_path,
                min_coders=2,
                spot_check_dropped=5,
            )
            self.assertEqual(stats["filtered_by_quorum"], 1)
            self.assertEqual(stats["spot_check_count"], 1)
            self.assertTrue(Path(stats["spot_check_path"]).is_file())
