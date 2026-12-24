# Architektur der ProcessTracing-LLM-Pipeline (C4-Modell & UML)

Dieses Dokument visualisiert die Software- und Datenarchitektur der `ProcessTracing-LLM-Pipeline` auf dem aktuellen Stand (**GitHub-natives Mermaid**, ohne externe Bilddateien).

- **C4 Level 1–3:** Systemkontext, Container-Schichten und Komponenten innerhalb von `pipeline/`
- **UML:** Sequenzdiagramm (dreistufiger Ablauf inkl. *Human-in-the-Loop-Gate* `blind_review → workbench → apply_workbench` und durchgehendem XAI-Audit-Trail) und Klassendiagramm (Konfigurations- und Evidenzmodell)

> **Tipp:** GitHub, VS Code und Obsidian rendern alle fünf Mermaid-Blöcke direkt im Browser/Editor.

---

## 1. C4 Level 1 — Systemkontext

Zeigt das Kernsystem im Zusammenspiel mit den beteiligten Personen und externen Diensten.

```mermaid
flowchart LR
    researcher["Forschende:r (Human-in-the-Loop)"]
    reviewer["Gutachter:innen / Replikation"]

    pipeline["ProcessTracing-LLM-Pipeline (cli.py + run_study.py)"]

    kiconnect["KI:Connect NRW (3 LLMs + inferenz-qwen3-embedding-8b / e5-mistral)"]
    ollama["Lokales Ollama (embeddinggemma-2:440m, Offline-Fallback)"]
    clouds["Optionale Cloud-APIs (Gemini, NVIDIA NIM, Mistral)"]
    fs["Dateisystem / Git (Quellen .md/.pdf, config/*.json, runs/)"]

    researcher -->|"Konfiguriert, prüft & modifiziert in HTML-Workbench"| pipeline
    reviewer -->|"Prüft Code, Manifest, dropped_ties, _removed_report & _human_audit_log"| fs
    pipeline -->|"Extraktion (temp=0.0, thinking=false) & Embeddings (4096d)"| kiconnect
    pipeline -.->|"Offline-Embeddings (Datenschutz)"| ollama
    pipeline -.->|"Optionale Alternative"| clouds
    pipeline -->|"Liest Quellen/Config, schreibt SHA-256-Artefakte"| fs
```

---

## 2. C4 Level 2 — Container-Architektur (3-Schichten-Trennung)

Trennt strikt zwischen **Theorie (`config/`)**, **generischem Code (`pipeline/`, `r_analysis/`)** und **fallstudienspezifischen Auswertungen (`studies/`)**.

```mermaid
flowchart TB
    subgraph user_layer["Eingaben & Konfiguration"]
        cfg["config/*.json (Kausalgraph, Phasen, Codierregeln, Priors, regex_exclusion_rules)"]
        src["Quellen (.md / durchsuchbare .pdf + sources_manifest.json)"]
    end

    subgraph orch["Orchestrierung (Python)"]
        run_study["run_study.py (--parallel-models, run_manifest.json)"]
        cli["cli.py (Einheitliche CLI-Schnittstelle)"]
    end

    subgraph core_py["Generische Python-Schicht (pipeline/)"]
        py_lib["pipeline/*.py (Ingest, Embeddings, Extraktion, Backfill, Merge, Clean, Blind-Review, Workbench, Cluster, Bayes, SymPy, Plots)"]
    end

    subgraph core_r["Generische R-Schicht (r_analysis/)"]
        r_lib["bayes_3h.R | run_analysis.R | intercoder_irr.R | evaluate_blind_review.R"]
    end

    subgraph study_layer["Isolierte Fallstudien (studies/)"]
        studies["studies/sahel_v3/ (Vergleichs-, Sensitivitäts-, CausalQueries- & Grafikskripte)"]
    end

    subgraph artifacts["Laufzeit-Artefakte (runs/<lauf>/)"]
        runs["Checkpoints | *_combined.json | quorum2*.json & dropped_ties | _removed_report.md | workbench/ (curated + _human_audit_log) | analysis/figures/ | r_bayes/ | blind_review/"]
    end

    cfg --> run_study
    cfg --> cli
    src --> cli
    run_study -->|"ruft Subkommandos auf"| cli
    cli --> py_lib
    run_study -->|"ruft Rscript auf"| r_lib
    py_lib -->|"schreibt JSON, CSV, HTML, NPZ"| runs
    r_lib -->|"liest verified.json, schreibt LOSO/MC/IRR"| runs
    studies -->|"wertet Lauf-Artefakte fallbezogen aus"| runs
```

---

## 3. C4 Level 3 — Komponenten- & Datenflussdiagramm (`pipeline/`)

Bildet alle produktiven Module unter `pipeline/` und den deterministischen Datenfluss von der Rohtextquelle bis zur verifizierten Auswertung ab.

```mermaid
flowchart TB
    subgraph s_cfg["Konfiguration & Ingest"]
        config_loader["config_loader.py"]
        models["models.py"]
        source_reader["source_reader.py"]
        chunking["chunking.py"]
        provider_env["provider_env.py"]
    end

    subgraph s_ext["Embeddings & Extraktion"]
        embeddings["embeddings.py"]
        dedup_docs["dedup_docs.py"]
        llm_client["llm_client.py"]
        backfill_rationales["backfill_rationales.py"]
        extraction["extraction.py"]
        merge["merge.py"]
    end

    subgraph s_qa["QA, Bereinigung & Human-in-the-Loop"]
        qa_checks["qa_checks.py"]
        clean["clean.py"]
        blind_review["blind_review.py"]
        workbench["workbench.py"]
        audit["audit.py"]
        cluster_check["cluster_check.py"]
    end

    subgraph s_inf["Inferenz, Vergleich, Grafik & Doku"]
        bayes_3h["bayes_3h.py"]
        sympy_verify["sympy_verify.py"]
        report_plots["report_plots.py"]
        intercoder["intercoder.py"]
        codebook["codebook.py"]
    end

    config_loader --> models
    config_loader --> codebook
    config_loader --> llm_client
    provider_env --> llm_client
    provider_env --> embeddings

    source_reader --> chunking
    chunking --> extraction
    dedup_docs --> embeddings
    dedup_docs -->|"bereinigter Korpus"| extraction
    llm_client --> backfill_rationales
    llm_client --> extraction
    extraction --> qa_checks
    extraction -->|"pro Modell *_combined.json"| merge
    embeddings --> merge
    merge -->|"quorum2.json + dropped_ties"| clean
    embeddings --> clean
    clean -->|"quorum2_verified.json + _removed_report.md"| blind_review
    clean -->|"quorum2_verified.json"| workbench
    blind_review -->|"optionaler Seed CSV"| workbench
    workbench -->|"quorum2_human_curated.json + _human_audit_log.json"| audit
    workbench -->|"quorum2_human_curated.json"| bayes_3h
    workbench -->|"quorum2_human_curated.json"| cluster_check
    embeddings --> cluster_check
    merge --> intercoder
    bayes_3h -->|"Paritätsabgleich"| sympy_verify
    bayes_3h --> report_plots
    sympy_verify --> report_plots
    cluster_check --> report_plots
    audit --> report_plots
```

---

## 4. UML-Sequenzdiagramm — Dreistufige Ausführung & Human-in-the-Loop-Gate

Zeigt die zeitliche Abfolge eines vollständigen End-to-End-Laufs inklusive paralleler 3-Modell-Extraktion (`--parallel-models`), vorgeschalteter HTML-Evidenz-Workbench (**Stufe 2**) und finaler Analyse samt Publikationsgrafiken (**Stufe 3**).

```mermaid
sequenceDiagram
    actor F as Forschende:r
    participant O as run_study.py
    participant E as Embedding-API (Qwen3-8B)
    participant L as KI:Connect (3 LLMs)
    participant P as Bereinigung & Workbench
    participant R as Analyse, R, SymPy & Plots

    Note over F,P: Stufe 1 — Vorverarbeitung, Extraktion & Konsolidierung
    F->>O: Stufe 1 starten (dedup,extract,merge,verify)
    O->>E: dedup-docs (read-only, 4096d, inkl. FR<->EN)
    E-->>O: dedup_review_report.{csv,md}

    par Parallele Extraktion (--parallel-models, temp=0.0, require_rationale=True)
        O->>L: extract Qwen38.S (--resume, bibliography_cutoff)
        L-->>O: qwen38s_combined.json + .meta.json
    and
        O->>L: extract Open AI OSS (--resume, bibliography_cutoff)
        L-->>O: openai_oss_combined.json + .meta.json
    and
        O->>L: extract Mistral Small 4 (--resume, bibliography_cutoff)
        L-->>O: mistral_small4_combined.json + .meta.json
    end

    O->>E: merge --embed-merge --spot-check-dropped 30 (Quorum >= 2/3)
    E-->>O: quorum2.json (Match=Lex/Embed/Hybrid) + quorum2_dropped_ties.{json,md}
    O->>P: verify-rules (ohne --mark-verified)
    P-->>O: quorum2_verified.json + _verification_log.json + _removed_report.md

    Note over F,P: Stufe 2 — Human-in-the-Loop & XAI-Kuratierung
    O->>P: blind-review (optionales n=30 gegen Ankereffekt)
    P-->>F: blind_review_arbeitsblatt.html + blind_review_ausgefuellt.csv
    O->>P: workbench (Auto-Seed aus Blind-Review, Bayes-dB-Badges)
    P-->>F: evidenz_workbench.html (alle Belege, XAI-Einzelstimmen, In-Place-Edit)
    F->>P: Kuratierung exportieren (evidenz_freigabe.json / .csv)
    O->>P: apply-workbench (Validierung & KI->Mensch-Diff)
    P-->>O: quorum2_human_curated.json + _human_audit_log.json

    Note over F,R: Stufe 3 — Formale Analyse, Gegenrechnung & Grafik
    F->>O: Stufe 3 starten (--use-curated, audit,analyze,cluster,r_bayes,sympy,report_plots)
    O->>R: audit-corpus + analyze (Python-Bayes, WoE, Robustheitsmatrix)
    O->>E: cluster-check (Lang-Centering -> PCA(10) -> k-Means/HDBSCAN)
    O->>R: run_analysis.R (MC-Bayes, LOSO) + sympy_verify.py (50-stellige Parität)
    O->>R: report_plots.py (fig01 bis fig04, 300 DPI)
    R-->>F: Posteriors, Paritätsnachweis, Publikationsgrafiken, run_manifest.json (SHA-256)
```

---

## 5. UML-Klassendiagramm — Domänen- & Konfigurationsmodell

Zeigt die zentralen Pydantic-Modelle aus `pipeline/config_loader.py` und `pipeline/models.py` samt Kardinalitäten und Validierungsbeziehung.

```mermaid
classDiagram
    class PipelineConfig {
        +str project_name
        +str schema_version
        +Literal analysis_mode
        +Literal iteration_stage
        +str prompt_context
        +List~str~ case_units
        +List~str~ target_case_units
        +List~str~ phases
        +List~str~ target_phases
        +List~str~ process_nodes
        +List~str~ control_nodes
        +List~str~ outcome_nodes
        +List~Tuple~ allowed_edges
        +dict coding_rules
        +dict qa_settings
        +dict provider_defaults
    }

    class NodeDefinition {
        +str include
        +str exclude
    }

    class BayesianConfig {
        +List~str~ hypotheses
        +Dict prior
        +float gamma_within_study
        +Dict likelihoods
        +List~AbsenceRule~ absence_rules
    }

    class AbsenceRule {
        +str name
        +List~Dict~ match_any
        +Dict likelihoods
    }

    class CaseExtractionBatch {
        +str source_document
        +List~ProcessEvidence~ evidences
        +Dict provenance
    }

    class ProcessEvidence {
        +str evidence_id
        +str source_id
        +str case_unit
        +str phase
        +str source_node
        +str target_node
        +str test_type
        +str mechanism_direction
        +Dict rule_flags
        +str evidence_quote
        +str source_citation
        +str ambiguity_note
        +bool verified_by_human
        +validate_against_config(cfg) ProcessEvidence
    }

    class CoverageManifest {
        +str project_name
        +List~CoverageRecord~ records
    }

    class CoverageRecord {
        +str case_unit
        +str phase
        +List~str~ reviewed_source_ids
        +bool complete
    }

    PipelineConfig "1" *-- "0..*" NodeDefinition : node_definitions
    PipelineConfig "1" *-- "0..1" BayesianConfig : bayesian
    BayesianConfig "1" *-- "0..*" AbsenceRule : absence_rules
    CaseExtractionBatch "1" *-- "0..*" ProcessEvidence : evidences
    CoverageManifest "1" *-- "0..*" CoverageRecord : records
    ProcessEvidence ..> PipelineConfig : validate_against_config
    CoverageManifest ..> PipelineConfig : scopes
```

---

## 6. Architektur-Invarianten im Überblick

1. **Separation of Concerns:** Theorie und Fallstudienregeln liegen ausschließlich in `config/*.json`; fallbezogene Skripte bleiben in `studies/`. Die Schichten `pipeline/` und `r_analysis/` sind vollständig domänenagnostisch.
2. **Human-in-the-Loop-Gate:** `verify-rules` belässt `verified_by_human = false` bis zum expliziten `--mark-verified`. Sowohl Python als auch R schließen unbestätigte Belege technisch von jeder Inferenz aus.
3. **Determinismus & Idempotenz:** Alle Extraktionen laufen mit `temperature = 0.0` und `thinking: false`; Dokument-Level-`--resume` und kurze `.chk_<sha1>`-Checkpoints ermöglichen verlustfreie Fortsetzung ohne Windows-`MAX_PATH`-Fehler.
4. **Provider-Abstraktion:** LLM-Extraktion (`kiconnect`, `openai_compatible`, `nvidia`, `gemini`, `mistral`) und Embeddings (`kiconnect`, `openai_compatible`, `ollama`) sind vollständig austauschbar und durch automatisches `.env`-Laden abgesichert.
5. **Vollständige Provenance:** `run_study.py` protokolliert Config-Hash, Binaries, Befehle, Laufzeiten und SHA-256-Hashes aller Ausgaben in `run_manifest.json`.
6. **Durchgehende XAI- & Audit-Transparenz:** Kein stiller Text- oder Entscheidungsverlust — `chunking.py` loggt EN/FR/DE-Bibliographie-Cutoffs (`bibliography_cutoff`), `llm_client.py` erzwingt Begründungen inline (`require_rationale=True`, nachfüllbar via `backfill_rationales.py`), `merge.py` dokumentiert `Match=Lex/Embed/Hybrid` sowie alle verworfenen Patt-/Konfliktfälle (`quorum2_dropped_ties.{json,md}`), `clean.py` protokolliert jeden Ausschluss einzeln (`removed_items` + `_removed_report.md`), und `workbench.py` hält jede menschliche Korrektur als unveränderlichen `Vorher KI → Nachher Mensch`-Diff in `_human_audit_log.json` fest.
