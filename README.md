# ProcessTracing LLM Pipeline

Themenunabhängige, modular aufgebaute Pipeline für **reliables, reproduzierbares und deterministisch abgesichertes Bayesian Process Tracing** mit LLMs in der Politik- und Sozialwissenschaft.

**Nutzeranleitung & Methodik:**
- [ARCHITECTURE.md](ARCHITECTURE.md) zeigt die System- und Datenarchitektur als **C4-Modell (Level 1–3)** sowie **UML-Sequenz- und UML-Klassendiagramm** (Mermaid).
- [USER_GUIDE.md](USER_GUIDE.md) beschreibt benötigte Forschungsangaben und Evidenzdaten, das Config- und JSON-Format sowie die CLI-Schritte zur Prüfung, Auswertung und zum Vergleich von Codierungen.
- [CODEBOOK.md](CODEBOOK.md) definiert das allgemeine, themenunabhängige Pipeline-Codebuch; [CODEBOOK_EXAMPLE_SAHEL.md](CODEBOOK_EXAMPLE_SAHEL.md) zeigt das ausgefüllte Beispiel-Codebuch inklusive Vollbelegen und `source_id`-Register ([`sources/sources_manifest.json`](sources/sources_manifest.json)).
- [METHODOLOGY.md](METHODOLOGY.md) dokumentiert die sozialwissenschaftliche Methodik (Bayesian Process Tracing, Unitizing vs. Coding Reliability, Quorum-Konsolidierung, Grenzen und Kritikpunkte) für Gutachten und Replikationsprüfungen.

## Architekturprinzipien (Software Engineering)

1. **Separation of Concerns (SoC) & Schichtenmodell**
   - `config/`: Externe Projektkonfiguration für Untersuchungseinheiten, Phasen, Prozessgraph, Codierregeln und Bayesianische Annahmen.
   - `pipeline/`: Generische Python-Module für Konfiguration, Datenmodelle, Markdown-/PDF-Einlesen, Chunking (inkl. EN/FR/DE-Bibliographie-Cutoff-Logging), LLM-Extraktion mit Live-XAI-Begründungspflicht, Begründungs-Backfill (`backfill_rationales.py`), Embedding-Dedup/Clustering, Multi-Coder-Merge inkl. `Match`-Provenance & Konflikt-Export (`merge.py`), Regelbereinigung mit Ausschlussprotokoll (`clean.py`), Blind-Review-HTML (`blind_review.py`), interaktive HTML-Evidenz-Workbench & Rückfluss (`workbench.py`), QA, Bayes-Auswertung, SymPy-Verifikation, 300-DPI-Publikationsgrafiken (`report_plots.py`) und Intercoder-Vergleich.
   - `r_analysis/`: Rein generische R-Analyse-Schicht (`bayes_3h.R`, `run_analysis.R`, `intercoder_irr.R`, `evaluate_blind_review.R`).
   - `studies/<projekt>/`: Fallstudienspezifische Auswertungs- und Sensitivitätsskripte (z. B. `studies/sahel_v3/`), strikt getrennt von der allgemeinen Bibliothek.
   - `run_study.py`: Reproduzierbarer 3-Stufen-Orchestrierer inkl. `run_manifest.json` (SHA-256):
     - **Stufe 1 (Extraktion & Konsolidierung):** `dedup → extract → merge → verify`
     - **Stufe 2 (Human-in-the-Loop & XAI):** `blind_review → workbench → apply_workbench`
     - **Stufe 3 (Formale Analyse & Grafik):** `audit → analyze → cluster → r_bayes → sympy → report_plots`
   - `tests/`: Automatisierte `unittest`-Suite (`python -m unittest discover -s tests -v`) für Schema-Invarianten, dynamische `enum`-Schemas, Zitat-Checks, Multi-Coder-Merge, Embeddings/Clustering, Regelbereinigung, Workbench-Rückfluss, XAI-Upgrades und Bayes-Normierung ($\sum P(M_k) = 1$). GitHub Actions führt die Suite auf Python 3.10/3.13 unter Linux und Windows sowie Ruff-Prüfungen aus.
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
| `pipeline/source_reader.py`, `pipeline/chunking.py` | Markdown und durchsuchbare PDFs einlesen, seitenbasiert chunken und EN/FR/DE-Bibliographie-Cutoff ab Dokumenthälfte protokollieren (`bibliography_cutoff` in `.meta.json` & Review-MD) |
| `pipeline/embeddings.py` | Provider-agnostische Embeddings (Standard: KI:connect `inferenz-qwen3-embedding-8b`, 4096d; Ollama `embeddinggemma-2:440m` als Offline-Fallback) |
| `pipeline/dedup_docs.py` | Stufe-1 Dokument-Deduplizierung inkl. Cross-Language FR↔EN-Erkennung (`cli.py dedup-docs`) |
| `pipeline/llm_client.py`, `pipeline/extraction.py` | Chunkweise LLM-Extraktion (Non-Reasoning, Streaming, `.chk_<sha1>`-Checkpoints) inkl. Live-XAI-Begründungspflicht (`require_rationale=True`, `missing_rationale_count`) |
| `pipeline/backfill_rationales.py` | Provider-agnostisches Nachfüllen fehlender XAI-Textbegründungen (`ambiguity_note`) ohne Klassifikationsmutation (`kiconnect`, `openai_compatible`, `nvidia`, `mistral`, `gemini`) |
| `pipeline/merge.py` | Multi-Coder-Konsolidierung (Token-Overlap, optional `--embed-merge`, `--min-coders`-Quorum, `--conflict-policy`), `Match=Lex/Embed/Hybrid`-Provenance, Export aller Option-A-Pattfälle (`quorum2_dropped_ties.{json,md}`) und Gegenbeleg-priorisierter Spotcheck (`--spot-check-dropped`) |
| `pipeline/clean.py` | Deterministische, config-gesteuerte Regelbereinigung (`cli.py verify-rules`, `regex_exclusion_rules`, optional Echo-Dedup) mit Einzelprotokollierung aller Ausschlüsse (`removed_items` inkl. `cos=` in `_verification_log.json` + `_removed_report.md`) |
| `pipeline/qa_checks.py`, `pipeline/audit.py` | Zitat-/Sekundärzitat-Hinweise, Korpus-Audit (Phasen, Konzentration, Inflation, Sprach-Confounding) |
| `pipeline/blind_review.py` | Zweistufiges, interaktives HTML-Blind-Review-Arbeitsblatt für geschichtete Stichproben (`cli.py blind-review`) |
| `pipeline/workbench.py` | Interaktive HTML-Evidenz-Workbench über *alle* Belege (Konzeptbaum-Navigator, Suche, 13 Filter, deterministische Bayes-`dB`-Gewichte, `Match`-Badges, In-Place-Modifikation mit Diff-Audit-Trail) und validierter Rückfluss (`cli.py workbench`, `cli.py apply-workbench` → `quorum2_human_curated.json` + `_human_audit_log.json`) |
| `pipeline/cluster_check.py` | Stufe-3 unüberwachter Cluster-Gegencheck (Spherical k-Means, PCA + HDBSCAN, Confounder-NMI, c-TF-IDF) |
| `pipeline/bayes_3h.py` | Konfigurierbares Bayes-Update mit studienweitem Pooling, WoE (dB), Alpha-/Gamma-/Prior-Sensitivität und abdeckungsgebundenen Abwesenheitstests; deskriptiver Modus ohne Posterior |
| `pipeline/sympy_verify.py` | Exakte 50-stellige symbolische Kontrollrechnung gegen Python und R |
| `pipeline/report_plots.py` | Vier datengetriebene 300-DPI-Publikationsgrafiken aus einem abgeschlossenen Lauf (`fig01`–`fig04`) |
| `pipeline/intercoder.py` | Kanten-Jaccard sowie exakte, teilweise und widersprüchliche Richtungsübereinstimmung vergleichen |
| `pipeline/codebook.py` | Automatische Generierung projektspezifischer Codebücher (`cli.py codebook`) aus Config & Quellenmanifest |

## Quickstart

```powershell
# Kern-Abhängigkeiten (Extraktion, Merge, Bereinigung, Bayes, Blind-Review)
python -m pip install -r requirements.txt

# Optionaler Analyse- & Grafik-Stack (cluster-check mit scikit-learn, SymPy-Verifikation, report_plots mit matplotlib)
python -m pip install -r requirements-analysis.txt

# Config prüfen & 3-Stufen-End-to-End-Lauf im Dry-Run testen
python cli.py --config config/sahel_final.json validate-config
python run_study.py --config config/sahel_final.json --run-dir runs/mein_lauf --corpora c1=sources --steps dedup,extract,merge,verify,blind_review,workbench,apply_workbench,audit,analyze,cluster,r_bayes,sympy,report_plots --dry-run
```

## Referenzbeispiel

Unter `config/sahel_study.json` und `runs/sahel_v2/` liegen der öffentliche 4-Studien-Referenzlauf sowohl über externe Provider (`gemini-3.5-flash-lite`, `gemma-4-31b-it`, `minimaxai/minimax-m3.1-flash`) als auch als reproduzierbare **Hochschul-Variante über KI:connect NRW (`--provider kiconnect`: `Open AI OSS kreativ student`, `Qwen38.S`, `inferenz-mistral-small-4-119b`)** inklusive `>= 2/3`-Quorum-Merge und `--sensitivity`-Auswertung vor. Die weiterentwickelten symmetrischen Sahel-Konfigurationen liegen unter `config/sahel_study_symmetric.json` und `config/sahel_final.json`, fallstudienspezifische Auswertungs- und Sensitivitätsskripte unter `studies/sahel_v3/`.

## Projektkonfiguration

`PipelineConfig` trennt wiederverwendbare Auswertelogik von Fallstudienbegriffen:

- `case_units` und `target_case_units` bezeichnen Untersuchungseinheiten beliebiger Art (nicht nur Regionen); `phases` und `target_phases` definieren den Auswertungszeitraum. Werden Zielmengen ausgelassen, gelten alle definierten Einheiten bzw. Phasen.
- `process_nodes`, `allowed_edges`, `coding_rules` und die Likelihood-Schlüssel bestimmen das projektspezifische Prozessmodell. `coding_rules.required_flags` kann für ausgewählte Kanten beliebige Pflichtflags definieren.
- `bayesian.absence_rules` konfiguriert Abwesenheitstests mit `name`, `match_any` (eine Liste von Evidenzfiltern) und einer Likelihood pro Hypothese. Filter können `case_unit`, `phase`, `source_node`, `target_node`, `test_type` und `mechanism_direction` enthalten.
- `analysis_mode` ist standardmäßig `bayesian`; `descriptive` verlangt `coding_test_types` und `coding_directions`, aber keine Bayes-Parameter und erzeugt keine Posterioren.
- `hypotheses`, Prior und Likelihoods sind nicht auf drei Hypothesen oder die Bezeichner H1/H2 beschränkt.

Die älteren Config-Schlüssel `regions`, `target_regions` und `bayes_3h` werden weiterhin akzeptiert. `rule_flag_checked`, `is_governance_not_violence` sowie `absence_penalties` werden für bestehende Sahel-Daten ebenfalls unterstützt; neue Projekte sollten stattdessen `rule_flags` und `absence_rules` verwenden.
