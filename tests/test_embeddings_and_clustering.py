"""Offline-Unit-Tests fuer Embedding-Dedup, Hybrid-Merge und Cluster-Gegencheck."""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from pipeline.cluster_check import (
    adjusted_rand_index_np,
    center_by_language,
    cramers_v_np,
    normalized_mutual_info_np,
    run_cluster_check,
)
from pipeline.config_loader import load_config
from pipeline.dedup_docs import dedup_documents
from pipeline.merge import merge_evidence_batches


def _make_ev(ev_id: str, src_id: str, unit: str, direction: str, quote: str, edge=("3_Elitenkooptation_Spaltung", "4_Governance_Substitution")) -> dict:
    return {
        "evidence_id": ev_id,
        "source_id": src_id,
        "source_citation": f"{src_id}, p. 1",
        "case_unit": unit,
        "phase": "2017-2020",
        "source_node": edge[0],
        "target_node": edge[1],
        "test_type": "Hoop",
        "mechanism_direction": direction,
        "evidence_quote": quote,
        "verified_by_human": False,
    }


def _semantic_mock_embed(texts):
    """Deterministisches 6D-Mock-Embedding anhand fester Themenworte (offline)."""
    vocab = [
        ("gouvern", "tax", "impot", "service", "jihad", "zakat"),
        ("milic", "dogon", "auto", "defense", "village", "attack"),
        ("border", "refuge", "cross", "displacement", "boko", "haram"),
        ("alpha", "bravo", "charlie", "alphafr", "bravofr"),
        ("delta", "echo", "foxtrot"),
        ("lima", "mike", "november"),
    ]
    rows = []
    for t in texts:
        tl = (t or "").lower()
        v = np.array([sum(1.0 for w in grp if w in tl) for grp in vocab], dtype=np.float32)
        if np.linalg.norm(v) == 0:
            v = np.array([0.1, 0.2, 0.3, 0.4, 0.5, 0.6], dtype=np.float32)
        rows.append(v / np.linalg.norm(v))
    return np.vstack(rows)


class TestEmbeddingsAndClustering(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        repo = Path(__file__).resolve().parent.parent
        cls.cfg = load_config(repo / "config" / "sahel_study_symmetric.json")

    def test_hybrid_merge_rescues_same_study_paraphrase_only(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            # Identische Semantik (beide mappen auf Dimension 0), aber disjunktiver Wortlaut!
            q_a = "les groupes jihadistes imposent la zakat aux eleveurs"
            q_b = "taxation and service governance replace authority in rural zones"
            in_a = p / "coder_a.json"
            in_b = p / "coder_b.json"
            in_c = p / "coder_c_other_src.json"

            edge = self.cfg.allowed_edges[0]
            in_a.write_text(json.dumps({
                "source_document": "a",
                "evidences": [_make_ev("A1", "SRC_1", "Zentralmali", "stuetzt_H1", q_a, edge=edge)],
            }), encoding="utf-8")
            in_b.write_text(json.dumps({
                "source_document": "b",
                "evidences": [_make_ev("B1", "SRC_1", "Zentralmali", "stuetzt_H1", q_b, edge=edge)],
            }), encoding="utf-8")
            in_c.write_text(json.dumps({
                "source_document": "c",
                "evidences": [_make_ev("C1", "SRC_2", "Zentralmali", "stuetzt_H1", q_b, edge=edge)],
            }), encoding="utf-8")

            # Ohne embed_merge: SRC_1 A1 & B1 bleiben getrennt (2 Cluster fuer SRC_1 + 1 fuer SRC_2)
            st_off = merge_evidence_batches(
                self.cfg,
                [("m1", in_a), ("m2", in_b), ("m3", in_c)],
                p / "out_off.json",
                min_coders=1,
                embed_merge=False,
            )
            self.assertEqual(st_off["merged_count"], 3)
            self.assertEqual(st_off["consensus_count"], 0)
            self.assertEqual(st_off["embed_rescued_matches"], 0)

            # Mit embed_merge: SRC_1 A1 & B1 werden gerettet (Konsens!), SRC_2 C1 bleibt strikt separat!
            st_on = merge_evidence_batches(
                self.cfg,
                [("m1", in_a), ("m2", in_b), ("m3", in_c)],
                p / "out_on.json",
                min_coders=1,
                embed_merge=True,
                embed_threshold=0.90,
                embed_fn=_semantic_mock_embed,
            )
            self.assertEqual(st_on["merged_count"], 2)
            self.assertEqual(st_on["consensus_count"], 1)
            self.assertEqual(st_on["embed_rescued_matches"], 1)

    def test_dedup_docs_flags_translation_without_deleting(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            src_dir = p / "docs"
            out_dir = p / "out"
            src_dir.mkdir()
            f1 = src_dir / "doc_en.md"
            f2 = src_dir / "doc_fr.md"
            f3 = src_dir / "doc_other.md"
            f1.write_text("alpha bravo charlie report on governance in region one two three", encoding="utf-8")
            f2.write_text("alphafr bravofr traduction complete du rapport distinct mots uniques", encoding="utf-8")
            f3.write_text("delta echo foxtrot unrelated economic briefing note", encoding="utf-8")

            res = dedup_documents(
                [src_dir],
                out_dir,
                threshold=0.90,
                embed_fn=_semantic_mock_embed,
            )
            self.assertEqual(res["document_count"], 3)
            self.assertEqual(res["flagged_pairs"], 1)
            self.assertEqual(res["paraphrase_or_translation_pairs"], 1)
            # Alle Dateien bleiben unangetastet!
            self.assertTrue(f1.is_file() and f2.is_file() and f3.is_file())
            self.assertTrue(Path(res["csv_path"]).is_file())
            self.assertTrue(Path(res["md_path"]).is_file())

    def test_cluster_check_kmeans_metrics_and_determinism(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            evs = []
            for i in range(6):
                evs.append(_make_ev(f"G{i}", f"S_G{i}", "Zentralmali", "stuetzt_H1", f"gouvern service zakat tax jihad case {i}"))
                evs.append(_make_ev(f"M{i}", f"S_M{i}", "Zentralmali", "stuetzt_H1", f"milic dogon auto defense village attack {i}"))
                evs.append(_make_ev(f"B{i}", f"S_B{i}", "Diffa", "stuetzt_H2", f"border refuge cross displacement boko haram {i}"))
            in_j = p / "verified.json"
            in_j.write_text(json.dumps({"source_document": "t", "evidences": evs}), encoding="utf-8")

            res = run_cluster_check(
                self.cfg,
                [("test_corp", in_j)],
                p / "out",
                method="kmeans",
                fixed_k=3,
                embed_fn=_semantic_mock_embed,
                min_unit_size=999,
            )
            self.assertEqual(res["n_ev"], 18)
            self.assertTrue(Path(res["md_path"]).is_file())
            self.assertTrue((p / "out" / "cluster_check_confounders.csv").is_file())
            self.assertTrue((p / "out" / "cluster_check_profiles_kmeans.csv").is_file())
            self.assertTrue((p / "out" / "cluster_check_2d.csv").is_file())

        # Reine NumPy-Metriken: perfektes Signal = 1.0
        a = [0, 0, 1, 1, 2, 2]
        b = [10, 10, 20, 20, 30, 30]
        self.assertAlmostEqual(normalized_mutual_info_np(a, b), 1.0, places=6)
        self.assertAlmostEqual(cramers_v_np(a, b), 1.0, places=6)
        self.assertAlmostEqual(adjusted_rand_index_np(a, b), 1.0, places=6)

    def test_language_centering_removes_offset_and_logs_preprocessing(self):
        rng = np.random.default_rng(7)
        base = rng.normal(size=(20, 6)).astype(np.float32)
        langs = ["en"] * 10 + ["fr"] * 10
        shifted = base.copy()
        shifted[:10] += np.array([10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        shifted[10:] += np.array([-10.0, 0.0, 0.0, 0.0, 0.0, 0.0], dtype=np.float32)
        raw_gap = float(np.linalg.norm(shifted[:10].mean(axis=0) - shifted[10:].mean(axis=0)))
        centered = center_by_language(shifted, langs, min_group=5)
        centered_gap = float(np.linalg.norm(centered[:10].mean(axis=0) - centered[10:].mean(axis=0)))
        # Per-Language Mean-Centering + L2-Renorm baut den riesigen Sprach-Offset (>19) drastisch ab
        self.assertGreater(raw_gap, 15.0)
        self.assertLess(centered_gap, 0.35)

        with tempfile.TemporaryDirectory() as td:
            p = Path(td)
            evs = [
                _make_ev(f"E{i}", f"SE{i}", "Zentralmali", "stuetzt_H1", f"the state governance tax service {i}")
                for i in range(6)
            ] + [
                _make_ev(f"F{i}", f"SF{i}", "Diffa", "stuetzt_H2", f"les groupes border refuge boko haram {i}")
                for i in range(6)
            ]
            in_j = p / "v.json"
            in_j.write_text(json.dumps({"source_document": "t", "evidences": evs}), encoding="utf-8")
            rng_t = np.random.default_rng(13)
            def _varied_mock(texts):
                m = _semantic_mock_embed(texts)
                m = m + rng_t.normal(scale=0.05, size=m.shape).astype(np.float32)
                return m / np.linalg.norm(m, axis=1, keepdims=True)
            run_cluster_check(
                self.cfg,
                [("c1", in_j)],
                p / "out",
                method="kmeans",
                fixed_k=2,
                embed_fn=_varied_mock,
                min_unit_size=999,
                language_center=True,
            )
            conf_text = (p / "out" / "cluster_check_confounders.csv").read_text(encoding="utf-8-sig")
            self.assertIn("preprocessing", conf_text)
            self.assertIn("raw", conf_text)
            self.assertIn("lang_centered", conf_text)

    def test_resolve_embed_settings_providers(self):
        from unittest.mock import patch
        from pipeline.embeddings import (
            DEFAULT_KICONNECT_EMBED_MODEL,
            DEFAULT_OLLAMA_EMBED_MODEL,
            DEFAULT_OLLAMA_EMBED_URL,
            resolve_embed_settings,
        )

        with patch.dict(
            "os.environ",
            {
                "KICONNECT_BASE_URL": "https://example.kiconnect.test/api/v1/",
                "KICONNECT_API_KEY": "secret-ki",
                "OPENAI_BASE_URL": "https://example.openai.test/v1",
                "OPENAI_API_KEY": "secret-oa",
            },
            clear=False,
        ):
            p, m, u, k = resolve_embed_settings("kiconnect")
            self.assertEqual((p, m, u, k), ("kiconnect", DEFAULT_KICONNECT_EMBED_MODEL, "https://example.kiconnect.test/api/v1/embeddings", "secret-ki"))

            p2, m2, u2, k2 = resolve_embed_settings("openai_compatible", model="custom-emb")
            self.assertEqual((p2, m2, u2, k2), ("openai_compatible", "custom-emb", "https://example.openai.test/v1/embeddings", "secret-oa"))

            p3, m3, u3, k3 = resolve_embed_settings("ollama")
            self.assertEqual((p3, m3, u3, k3), ("ollama", DEFAULT_OLLAMA_EMBED_MODEL, DEFAULT_OLLAMA_EMBED_URL, ""))

        with self.assertRaises(ValueError):
            resolve_embed_settings("unknown_provider")

    def test_openai_compatible_embed_texts_sorts_index_and_normalizes(self):
        import io
        from unittest.mock import patch
        from pipeline.embeddings import openai_compatible_embed_texts

        captured = {}

        class _FakeResp(io.BytesIO):
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        def _fake_urlopen(req, timeout=180):
            captured["url"] = req.full_url
            captured["auth"] = req.get_header("Authorization")
            body = json.dumps({
                "data": [
                    {"index": 1, "embedding": [0.0, 3.0, 4.0]},
                    {"index": 0, "embedding": [3.0, 4.0, 0.0]},
                ]
            }).encode("utf-8")
            return _FakeResp(body)

        with patch("urllib.request.urlopen", side_effect=_fake_urlopen):
            mat = openai_compatible_embed_texts(
                ["first", "second"],
                model="inferenz-qwen3-embedding-8b",
                url="https://example.kiconnect.test/api/v1",
                api_key="tok123",
            )
        self.assertEqual(captured["url"], "https://example.kiconnect.test/api/v1/embeddings")
        self.assertEqual(captured["auth"], "Bearer tok123")
        self.assertEqual(mat.shape, (2, 3))
        self.assertAlmostEqual(float(mat[0, 0]), 0.6, places=5)
        self.assertAlmostEqual(float(mat[1, 2]), 0.8, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(mat[0])), 1.0, places=5)
        self.assertAlmostEqual(float(np.linalg.norm(mat[1])), 1.0, places=5)

    def test_cache_invalidates_when_switching_embed_model(self):
        from pipeline.embeddings import load_or_compute_embeddings

        calls = []

        def _emb_fn(texts):
            calls.append(len(texts))
            dim = 4 if len(calls) == 1 else 8
            mat = np.ones((len(texts), dim), dtype=np.float32)
            return mat

        with tempfile.TemporaryDirectory() as td:
            cp = Path(td) / "cache.npz"
            m1 = load_or_compute_embeddings(
                ["a", "b"], ["1", "2"], cache_path=cp, provider="ollama", model="embeddinggemma-2:440m", embed_fn=_emb_fn
            )
            m2 = load_or_compute_embeddings(
                ["a", "b"], ["1", "2"], cache_path=cp, provider="ollama", model="embeddinggemma-2:440m", embed_fn=_emb_fn
            )
            m3 = load_or_compute_embeddings(
                ["a", "b"], ["1", "2"], cache_path=cp, provider="kiconnect", model="inferenz-qwen3-embedding-8b", embed_fn=_emb_fn
            )
            self.assertEqual(m1.shape, (2, 4))
            self.assertEqual(m2.shape, (2, 4))
            self.assertEqual(m3.shape, (2, 8))
            self.assertEqual(len(calls), 2)


if __name__ == "__main__":
    unittest.main()
