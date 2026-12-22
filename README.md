# ProcessTracing LLM Pipeline

Themenunabhängige, modular aufgebaute Pipeline für **reliables, reproduzierbares und deterministisch abgesichertes Bayesian Process Tracing** mit LLMs in der Politik- und Sozialwissenschaft.

**Nutzeranleitung & Methodik:**
- [USER_GUIDE.md](USER_GUIDE.md) beschreibt benötigte Forschungsangaben und Evidenzdaten, das Config- und JSON-Format sowie die CLI-Schritte zur Prüfung, Auswertung und zum Vergleich von Codierungen.
- [CODEBOOK.md](CODEBOOK.md) definiert das allgemeine, themenunabhängige Pipeline-Codebuch; [CODEBOOK_EXAMPLE_SAHEL.md](CODEBOOK_EXAMPLE_SAHEL.md) zeigt das ausgefüllte Beispiel-Codebuch inklusive Vollbelegen und `source_id`-Register ([`sources/sources_manifest.json`](sources/sources_manifest.json)).
- [METHODOLOGY.md](METHODOLOGY.md) dokumentiert die sozialwissenschaftliche Methodik (Bayesian Process Tracing, Unitizing vs. Coding Reliability, Quorum-Konsolidierung, Grenzen und Kritikpunkte) für Gutachten und Replikationsprüfungen.

## Architekturprinzipien (Software Engineering)

1. **Separation of Concerns (SoC) & Schichtenmodell**
   - `config/`: Externe Projektkonfiguration für Untersuchungseinheiten, Phasen, Prozessgraph, Codierregeln und Bayesianische Annahmen.
   - `pipeline/`: Generische Python-Module für Konfiguration, Datenmodelle, Markdown-/PDF-Einlesen, Chunking, LLM-Extraktion, Embedding-Dedup/Clustering, Regelbereinigung (`clean.py`), Blind-Review-HTML (`blind_review.py`), QA, Bayes-Auswertung, SymPy-Verifikation und Intercoder-Vergleich.
   - `r_analysis/`: Rein generische R-Analyse-Schicht (`bayes_3h.R`, `run_analysis.R`, `intercoder_irr.R`, `evaluate_blind_review.R`).
   - `studies/<projekt>/`: Fallstudienspezifische Auswertungs- und Sensitivitätsskripte (z. B. `studies/sahel_v3/`), strikt getrennt von der allgemeinen Bibliothek.
   - `run_study.py`: Reproduzierbarer End-to-End-Orchestrierer (`dedup → extract → merge → verify → audit → analyze → cluster → r_bayes → sympy → blind_review`) inkl. `run_manifest.json`.
   - `tests/`: Automatisierte `unittest`-Suite (`python -m unittest discover -s tests -v`) für Schema-Invarianten, dynamische `enum`-Schemas, Zitat-Checks, Multi-Coder-Merge, Embeddings/Clustering, Regelbereinigung und Bayes-Normierung ($\sum P(M_k) = 1$). GitHub Actions führt die Suite auf Python 3.10/3.13 unter Linux und Windows sowie Ruff-Prüfungen aus.
2. **Dependency Inversion (Provider-Abstraktion)**
   - Die Extraktions-CLI unterstützt Gemini (inkl. Gemma), NVIDIA NIM, Mistral sowie OpenAI-kompatible Hochschul-/Gateway-APIs (`kiconnect`, `openai_compatible`) mit dynamischen JSON-Schema-`enum`s, Retry-/Backoff-Verhalten (429/503/Timeouts) und lokalem PDF-Textimport via `pypdf`.
3. **Reproduzierbarkeit & Provenance**
   - Extraktionen speichern Analyse-Fingerprints; neue Evidenzdateien mit abweichenden Annahmen werden beim Laden abgewiesen. Einzelquellen lassen sich zusätzlich mit `analyze --source` gegen den aktuellen Quell-Hash prüfen.
4. **Idempotenz & Human-in-the-Loop-Gate**
   - Checkpoints werden atomar geschrieben, bei Fehlern zur Fortsetzung behalten und nach vollständigem Erfolg standardmäßig entfernt (`--keep-checkpoints` erhält sie bewusst). Ungeprüfte Rohkandidaten (`verified_by_human=False`) bleiben von Analysen ausgeschlossen.

## Kernmodule

| Modul | Aufgabe |
| :--- | :--- |
| `pipeline/config_loader.py`, `pipeline/models.py` | Projektkonfiguration und Evidenzschema validieren |
| `pipeline/source_reader.py`, `pipeline/chunking.py` | Markdown und durchsuchbare PDFs einlesen und in Text-Chunks zerlegen |
| `pipeline/llm_client.py`, `pipeline/extraction.py` | Chunkweise LLM-Extraktion, Checkpoints, Kandidaten- und Review-Dateien |
| `pipeline/qa_checks.py` | Zitat- und Sekundärzitat-Hinweise |
| `pipeline/bayes_3h.py` | Konfigurierbares Bayes-Update mit studienweitem Pooling, WoE (dB), Alpha-/Gamma-/Prior-Sensitivität und abdeckungsgebundenen Abwesenheitstests; deskriptiver Modus ohne Posterior |
| `pipeline/intercoder.py` | Kanten-Jaccard sowie exakte, teilweise und widersprüchliche Richtungsübereinstimmung vergleichen |
| `pipeline/merge.py` | Multi-Coder-Konsolidierung (Token-Overlap, `--min-coders`-Quorum, `Action Required`-Konfliktausweisung) |
| `pipeline/codebook.py` | Automatische Generierung projektspezifischer Codebücher (`cli.py codebook`) aus Config & Quellenmanifest |

## Referenzbeispiel

Unter `config/sahel_study.json` und `runs/sahel_v2/` liegen Referenzläufe sowohl über externe Provider (`gemini-3.5-flash-lite`, `gemma-4-31b-it`, `minimaxai/minimax-m3.1-flash`) als auch als reproduzierbare **Hochschul-Variante über KI:connect NRW (`--provider kiconnect`: `Open AI OSS kreativ student`, `Qwen38.S`, `inferenz-mistral-small-4-119b`)** inklusive `>= 2/3`-Quorum-Merge und `--sensitivity`-Auswertung vor.

## Projektkonfiguration

`PipelineConfig` trennt wiederverwendbare Auswertelogik von Fallstudienbegriffen:

- `case_units` und `target_case_units` bezeichnen Untersuchungseinheiten beliebiger Art (nicht nur Regionen); `phases` und `target_phases` definieren den Auswertungszeitraum. Werden Zielmengen ausgelassen, gelten alle definierten Einheiten bzw. Phasen.
- `process_nodes`, `allowed_edges`, `coding_rules` und die Likelihood-Schlüssel bestimmen das projektspezifische Prozessmodell. `coding_rules.required_flags` kann für ausgewählte Kanten beliebige Pflichtflags definieren.
- `bayesian.absence_rules` konfiguriert Abwesenheitstests mit `name`, `match_any` (eine Liste von Evidenzfiltern) und einer Likelihood pro Hypothese. Filter können `case_unit`, `phase`, `source_node`, `target_node`, `test_type` und `mechanism_direction` enthalten.
- `analysis_mode` ist standardmäßig `bayesian`; `descriptive` verlangt `coding_test_types` und `coding_directions`, aber keine Bayes-Parameter und erzeugt keine Posterioren.
- `hypotheses`, Prior und Likelihoods sind nicht auf drei Hypothesen oder die Bezeichner H1/H2 beschränkt.

Die älteren Config-Schlüssel `regions`, `target_regions` und `bayes_3h` werden weiterhin akzeptiert. `rule_flag_checked`, `is_governance_not_violence` sowie `absence_penalties` werden für bestehende Sahel-Daten ebenfalls unterstützt; neue Projekte sollten stattdessen `rule_flags` und `absence_rules` verwenden.
