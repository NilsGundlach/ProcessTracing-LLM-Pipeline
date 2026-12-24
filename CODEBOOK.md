# Allgemeines Codebuch: ProcessTracing LLM Pipeline

Dieses Codebuch definiert die **themenunabhängigen Codierregeln** der `ProcessTracing_LLM_Pipeline`. Es gilt für jedes beliebige politik- oder sozialwissenschaftliche Process-Tracing-Projekt (z. B. Gesetzesvorlagen, Reformprozesse, Konfliktdynamiken).

Ein vollständig ausgefülltes Anwendungsbeispiel (inklusive konkretem Quellenregister und Operationalisierung) liegt in [`CODEBOOK_EXAMPLE_SAHEL.md`](CODEBOOK_EXAMPLE_SAHEL.md) vor.

---

## Teil A: Allgemeine Codierlogik & Schema-Felder (`ProcessEvidence`)

### 1. Pflichtfelder jedes Evidenzbelegs

| Feld | Typ / Constraint | Bedeutung & Codieranweisung |
| :--- | :--- | :--- |
| `evidence_id` | `str` | Eindeutige Beleg-ID (wird bei `extract` als `<SOURCE_ID>-0001` und bei `merge` als `MRG-0001` vergeben). |
| `source_id` | `str` | Stabile Quellen-ID ohne Seitenangabe (über `--source-id` erzwungen). Steuert das Within-Study-Pooling ($\gamma$). |
| `case_unit` | `enum` aus `cfg.case_units` | Untersuchungseinheit / Fall. Belege außerhalb von `target_case_units` müssen in die definierte Kontext-/Fallback-Einheit codiert werden. |
| `phase` | `enum` aus `cfg.phases` | Historischer Ereigniszeitraum der beschriebenen Empirie (**nicht** das Publikationsjahr der Quelle). |
| `source_node` | `enum` aus `cfg.process_nodes` | Startknoten der Kausalkante. |
| `target_node` | `enum` aus `cfg.process_nodes` | Zielknoten der Kausalkante. Die Kombination `(source_node, target_node)` muss in `cfg.allowed_edges` stehen. |
| `test_type` | `enum` aus `cfg.bayesian.likelihoods` | **`Hoop`**: notwendige Struktur-/Kontextbedingung (im Zweifel konservativ wählen). **`Smoking_Gun`**: trennscharfer Mechanismenbeleg. |
| `mechanism_direction` | `enum` aus `cfg.bayesian.likelihoods` | Zuordnung zu einer Hypothese oder als Gegenbeleg / ambivalenter Befund. |
| `rule_flags` | `dict[str, bool]` | Projektspezifische Abgrenzungsflags gemäß `cfg.coding_rules.required_flags` (z. B. Ausschluss reiner Rhetorik oder bloßer Gewalt). |
| `evidence_quote` | `str` ($\ge 15$ Zeichen) | Wörtliches Zitat oder eng am Text geführte Paraphrase aus dem zugehörigen Chunk. |
| `source_citation` | `str` | Kurzzitat mit Originalseitenangabe (z. B. `Autor Jahr, S. 14`). |
| `ambiguity_note` | `str \| null` | Dokumentation von Grauzonen, Sekundärzitaten sowie automatischen `[Konsens]`-/`[Konflikt]`-Tags aus `merge`. |
| `verified_by_human` | `bool` | **Gatekeeper:** Startet immer auf `false`. `cli.py verify-rules` setzt `true` nur bei explizitem `--mark-verified`. Nur Belege mit `true` gehen in `cli.py analyze` ein. |

### 2. Übergreifende Codier- & Review-Prinzipien
- **Aufzählungen vs. Wiederholungen:** Mehrere *verschiedene* Kausalkanten, Fälle oder Phasen innerhalb eines Absatzes werden getrennt codiert; rein wiederholende Sätze derselben Kante werden zu einem Beleg gebündelt.
- **Empirie-Gebot:** Reine Literaturüberblicke oder allgemeine Theoriediskussionen ohne eigenen empirischen Prozessbezug werden nicht codiert.
- **Konfliktlösung bei Multi-Modell-Merge (`--min-coders 2`, optional `--embed-merge`):**
  1. Belege in `Zu klärende Kandidaten (Action Required)` werden vorrangig geprüft (Modell-Konflikte, Gegenbelege, Fallback-Einheiten/-Phasen, Ambiguitätsnotizen).
  2. Mit `--conflict-policy majority` verdichtet `merge` jeden Konflikt-Cluster deterministisch auf genau einen Mehrheitskandidaten; die übrigen Varianten bleiben im Review-Protokoll sichtbar.
  3. Besteht bei derselben Textstelle ein Konflikt nur in Testtyp/Phase/Kante, wird im Zweifel die **konservativere Variante** (`Hoop` statt `Smoking_Gun`, Ziel-Phase vor Fallback) gewählt.
- **XAI-Begründungspflicht & Bibliographie-Cutoff:** Fehlende Modellbegründungen (`ambiguity_note`) werden in `llm_client.py` automatisch inline nachgefordert (`require_rationale=True`; Nachfüllung für Altbestände via `pipeline/backfill_rationales.py`). Erkannte EN/FR/DE-Literaturverzeichnisse ab der zweiten Dokumenthälfte werden in `.meta.json` (`bibliography_cutoff`) und Review-MD protokolliert.
- **Konflikt- & Ausschlusstransparenz (`merge` & `verify-rules`):** `merge` dokumentiert die Cluster-Herkunft (`Match=Lex/Embed/Hybrid`), exportiert alle Option-A-Pattfälle vollständig als `*_dropped_ties.{json,md}` und zieht optional eine Gegenbeleg-priorisierte Stichprobe (`--spot-check-dropped`). Vor der menschlichen Freigabe filtert `verify-rules` Ziel-Einheiten/-Phasen, konfigurierte `exclude_source_prefixes`, Zitat-Duplikate sowie `qa_settings.regex_exclusion_rules` (`match_regex` / `unless_regex`) und protokolliert jeden Ausschluss einzeln in `removed_items` (`_verification_log.json`) sowie `*_removed_report.md`.
- **Standard-Adjudikation & vollständige Kuratierung (`blind-review`, `workbench`, `apply-workbench`):** Eine geschichtete Stichprobe (Standard `n = 30`) kann zunächst über ein zweistufiges HTML-Arbeitsblatt mit direkten Quell-Links blind codiert und über `r_analysis/evaluate_blind_review.R` symmetrisch ausgewertet werden (Gwet's `AC1`, Krippendorff's `α`, `DF`). Anschließend ermöglicht `cli.py workbench` vor Stufe 3 die Prüfung, Filterung, Suche und begründete In-Place-Modifikation *aller* Belege (inkl. Einzelstimmen, `Match`-Badge und Bayes-`dB`-Gewicht); `cli.py apply-workbench` validiert jede Korrektur gegen die Config und protokolliert alle Änderungen als unveränderlichen KI→Mensch-Diff in `*_human_audit_log.json`.

---

## Teil B: Vorlage für das Quellen- und ID-Register (`sources/sources_manifest.json`)

Für jedes Projekt müssen alle Quelldokumente in `sources/` eindeutig einer stabilen `source_id` zugeordnet werden, damit das Within-Study-Pooling ($\gamma$) und das Human Review jederzeit nachvollziehbar bleiben:

| `source_id` | Quelldatei in `sources/` | Bibliographische Kurzangabe | Vollbeleg | Chunks | Primärer Fallfokus |
| :--- | :--- | :--- | :--- | :---: | :--- |
| `<ID_1>` | `<ID_1>_Autor_Jahr_Kurztitel.md` | `Autor (Jahr)` | `Autor, V. (Jahr): Titel. Publikation / Verlag / DOI.` | `N` | `<target_case_unit>` |

---

## Teil C: Checkliste für das projektspezifische Codebuch (`config/<projekt>.json`)

1. **Untersuchungseinheiten (`case_units` / `target_case_units`):** Ziel-Einheiten + mindestens eine explizite Kontext-/Fallback-Einheit definieren.
2. **Zeitphasen (`phases` / `target_phases`):** Ziel-Zeiträume + Vor-/Nachzeitraum als Fallback definieren.
3. **Prozessmodell (`process_nodes` & `allowed_edges`):** Gerichtete Kausalkette(n) der konkurrierenden Hypothesen als Whitelist festlegen.
4. **Abgrenzungsregeln (`coding_rules.required_flags` & `no_conflation_note`):** Präzise definieren, wann ein zentraler Mechanismus-Knoten *nicht* codiert werden darf.
5. **Bayesianische Parameter (`bayesian`):** Hypothesenraum (MEE), Priors, Likelihood-Tabelle (`Testtyp|Richtung`), `gamma_within_study` und `absence_rules` begründen und per `cli.py analyze --sensitivity` absichern.
