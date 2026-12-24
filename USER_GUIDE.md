# Nutzeranleitung: Policy Tracing von Rohtext bis Auswertung

## Ablauf im Überblick (3-Stufen-Architektur)

**Stufe 1 — Vorverarbeitung, Extraktion & Konsolidierung**
1. Forschungsfrage, Hypothesen und Prozessmodell festlegen.
2. Projekt-Config erstellen und mit `validate-config` prüfen.
3. Optional: Quellenbestand vorab per `dedup-docs` (Standard: KI:connect `inferenz-qwen3-embedding-8b`, offline: Ollama, inkl. FR↔EN) auf Dubletten prüfen.
4. Markdown oder durchsuchbare PDFs mit einem oder mehreren LLMs in Evidenzkandidaten umwandeln (`extract`, inkl. Bibliographie-Cutoff-Logging und Live-XAI-Begründungspflicht).
5. Mehrere Modellläufe mit `merge` (optional `--embed-merge`, `--min-coders`, `--spot-check-dropped`) konsolidieren (`quorum2.json`, `quorum2_dropped_ties.{json,md}`).
6. Kandidaten deterministisch vorbereinigen (`verify-rules`, Sicherheitsriegel `--mark-verified` standardmäßig aus → erzeugt `quorum2_verified.json`, `_verification_log.json` und `_removed_report.md`).

**Stufe 2 — Human-in-the-Loop & XAI-Kuratierung**
7. Optional: Stichprobe über das zweistufige HTML-Blind-Review (`blind-review` + `r_analysis/evaluate_blind_review.R`) gegen Ankereffekte blind adjudizieren (dient zugleich als Auto-Seed).
8. Alle verifizierten Belege in der interaktiven **HTML-Evidenz-Workbench** (`workbench`) prüfen, filtern, ggf. mit Begründung in-place modifizieren und über `apply-workbench` validiert samt Audit-Trail in `quorum2_human_curated.json` + `_human_audit_log.json` überführen.

**Stufe 3 — Formale Analyse, Gegenrechnung & Grafik**
9. Kuratierte (oder bewusst freigegebene) Evidenzdaten prüfen (`audit-corpus`), Bayesianisch auswerten (`analyze` / `r_analysis/run_analysis.R`), mit `cluster-check` gegenprüfen, optional 50-stellig mit `pipeline/sympy_verify.py` verifizieren und vier 300-DPI-Publikationsgrafiken mit `pipeline/report_plots.py` erzeugen.
10. Alle gewünschten Schritte reproduzierbar über **`run_study.py`** orchestrieren (inkl. SHA-256-Protokoll `run_manifest.json`).

Die Rohtext-Extraktion erstellt **Kandidaten**, keine fertigen Forschungsergebnisse. Ein Mensch muss Zitate, Fundstellen, Codierung und Kontext prüfen, bevor Belege in die Bayes-Auswertung eingehen.

## 1. Was Sie fachlich und an Daten vorbereiten

Vor dem Start benötigen Sie:

- **Forschungsfrage und Hypothesen:** Welche Erklärungen sollen unterschieden werden?
- **Untersuchungseinheiten und Phasen:** Zum Beispiel Länder, Organisationen, Programme oder Gemeinden und die untersuchten Zeiträume.
- **Prozessmodell:** Prozessknoten und gerichtete, zulässige Kausalkanten.
- **Codierregeln:** Testtypen, Evidenzrichtungen und gegebenenfalls Pflichtflags für bestimmte Kanten.
- **Bayesianische Annahmen:** Priors, Likelihoods, `gamma_within_study` sowie gegebenenfalls Abwesenheitsregeln. Diese Annahmen werden nicht aus den Daten gelernt und müssen fachlich begründet werden.
- **Analysemodus:** Für einen deskriptiven Evidenzbericht `analysis_mode: "descriptive"` mit `coding_test_types` und `coding_directions` verwenden. Dieser Modus benötigt und berechnet keine Bayes-Likelihoods.
- **Quelldateien:** Markdown (`.md`, `.markdown`) oder ein PDF mit extrahierbarer Textebene. Die CLI unterstützt derzeit keine gescannten PDFs/OCR.
- **Provider-Zugang:** Für die Extraktion wird ein API-Zugang für `kiconnect`, `openai_compatible`, `nvidia`, `gemini` oder `mistral` benötigt. Der Rohtext wird zur Analyse an den ausgewählten Provider übertragen. Prüfen Sie vorher Datenschutz, Nutzungsbedingungen und Ihre Berechtigung, die Texte dort verarbeiten zu lassen.
- **Embeddings (Standard: KI:connect NRW, optional lokal):** Alle 3 Embedding-Stufen (`dedup-docs`, `--embed-merge`, `cluster-check`, Echo-Dedup in `verify-rules`) nutzen standardmäßig **`inferenz-qwen3-embedding-8b`** (4096d) über `--embed-provider kiconnect` (optionales Zweitmodell: `inferenz-e5-mistral-7b-instruct`). Für sensible/offline Dokumente bleibt lokales **Ollama** (`--embed-provider ollama`, `embeddinggemma-2:440m`) voll unterstützt. Für Monte-Carlo-Bayes, Leave-One-Study-Out (LOSO), `irrCAC` und Blind-Review-Evaluation wird **R** (`Rscript`) benötigt (siehe [`r_analysis/README.md`](r_analysis/README.md)).

## 2. Projektumgebung einrichten

Öffnen Sie PowerShell im Projektordner `ProcessTracing_LLM_Pipeline`. Erstellen Sie bei Bedarf eine virtuelle Umgebung und installieren Sie die Abhängigkeiten:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

`requirements.txt` enthält bereits `pydantic`, `pypdf`, `python-dotenv`, `google-genai` und `numpy`. Für den erweiterten Analyse- und Grafik-Stack (`cluster-check` mit `scikit-learn`, exakte Kontrollrechnungen mit `sympy` sowie die vier 300-DPI-Publikationsgrafiken in `pipeline/report_plots.py` mit `matplotlib`) installieren Sie zusätzlich:

```powershell
python -m pip install -r requirements-analysis.txt
```

Für die **Offline-/Datenschutz-Alternative** über lokales Ollama (`--embed-provider ollama`) installieren Sie Ollama und laden das lokale Standardmodell:

```powershell
ollama pull embeddinggemma-2:440m
```

Die benötigten CRAN-Pakete für die optionale R-Analyse-Schicht sind in [`r_analysis/README.md`](r_analysis/README.md) aufgelistet.

Kopieren Sie die Vorlage und tragen Sie den Schlüssel des gewählten Providers lokal ein:

```powershell
Copy-Item .env.example .env
```

Öffnen Sie `.env` in einem Editor und füllen Sie nur den benötigten Eintrag aus:

| Provider | Umgebungsvariable |
| --- | --- |
| `nvidia` | `NVIDIA_API_KEY` |
| `gemini` | `GEMINI_API_KEY` |
| `mistral` | `MISTRAL_API_KEY` |
| `kiconnect` | `KICONNECT_BASE_URL`, `KICONNECT_API_KEY` |
| `openai_compatible` | `OPENAI_BASE_URL`, `OPENAI_API_KEY` |

Die CLI lädt `.env` beim Befehl `extract` automatisch. Die Datei ist in `.gitignore` ausgeschlossen. Bereits in Windows oder PowerShell gesetzte Umgebungsvariablen haben Vorrang. **Teilen oder committen Sie die echte `.env` niemals**; `.env.example` enthält absichtlich keine Schlüssel.

## 3. Projekt-Config erstellen und prüfen

Kopieren Sie [sahel_final.json](config/sahel_final.json) (oder [example_policy_tracing.json](config/example_policy_tracing.json) / [sahel_study_symmetric.json](config/sahel_study_symmetric.json); die ältere `config/sahel_study.json` dient nur noch dem Abgleich historischer Referenzläufe) als Ausgangspunkt nach `config\mein_projekt.json` und ersetzen Sie alle themenspezifischen Werte. Legen Sie die auszuwertenden Dokumente in [`sources/`](sources/README.md) ab (Dokument-ID-Zuordnung in [`sources_manifest.json`](sources/sources_manifest.json), allgemeines Codebuch in [`CODEBOOK.md`](CODEBOOK.md) und ausgefülltes Beispiel in [`CODEBOOK_EXAMPLE_SAHEL.md`](CODEBOOK_EXAMPLE_SAHEL.md)):

```text
config\mein_projekt.json
sources\study.md
data\
```

Die Config beschreibt:

- optional `analysis_mode`: `bayesian` (Standard) oder `descriptive`. Im deskriptiven Modus entfallen `bayesian`-Parameter; stattdessen sind `coding_test_types` und `coding_directions` erforderlich.
- optional `iteration_stage`: `preregistered` oder `exploratory_revision` (kennzeichnet im `analyze`-Output, ob ein Modellraum prä-spezifiziert oder iterativ erweitert wurde).
- optional `prompt_context`: Forschungsfrage und knapper Hypothesenkontext für den Extraktionsprompt,
- `case_units` und `target_case_units`: alle Fälle und die auszuwertenden Fälle (nicht zu den Ziel-Einheiten gehörende Einträge werden automatisch als Kontext-/Fallback-Einheiten im Prompt deklariert),
- `phases` und `target_phases`: alle Phasen und den Auswertungszeitraum (übrige Phasen dienen automatisch als Fallback),
- `process_nodes` und `allowed_edges`: Prozessmodell und Kausal-Whitelist,
- optional `node_definitions`: per-Knoten-Definitionen (`include`/`exclude`) für trennschärfere Prompts,
- optional `control_nodes` und `outcome_nodes`: markieren Kontroll-/Kontextknoten sowie Endknoten für automatische Moderator- vs. Mediator-Diagnostik (`control_diagnostics`) und prüfen über `validate-config`, ob sowohl eingehende als auch vermittelnde Kanten (`outgoing_bridge`) im Prozessmodell zugelassen sind,
- `coding_rules`: Codierregeln und optional `required_flags`,
- `bayesian.hypotheses`, `prior`, `likelihoods`: Hypothesen und deren Wahrscheinlichkeitsannahmen,
- optional `bayesian.absence_rules`: Regeln für fehlende erwartete Evidenz,
- `qa_settings`: Chunk- und QA-Einstellungen; `corpus_author_keywords` enthält optionale Autorennamen für Sekundärzitat-Hinweise; `exclude_source_prefixes` und `regex_exclusion_rules` (`name`, optionale Feldfilter, `match_regex`, optional `unless_regex`) steuern die deterministische Regelbereinigung in `verify-rules`,
- `provider_defaults`: Modell-, Non-Reasoning- (`thinking: false`) und Verzögerungseinstellungen.

Jeder Likelihood-Schlüssel hat die Form `"Testtyp|Richtung"`, zum Beispiel `"Hoop|supports_H1"`. Für jede tatsächlich verwendete Kombination muss es einen Likelihood-Eintrag geben, der **genau einen Wert für jede Hypothese** enthält. Alle Werte müssen größer als 0 und höchstens 1 sein; die Priors müssen sich zu 1 summieren.

Wenn eine Kante einen Pflichtflag-Eintrag in `coding_rules.required_flags` hat, muss der Beleg das passende Feld in `rule_flags` auf `true` setzen. Fehlen `target_case_units` oder `target_phases`, werden jeweils alle definierten Werte ausgewertet.

Prüfen Sie die Config vor dem kostenpflichtigen Extraktionslauf:

```powershell
python cli.py --config config\mein_projekt.json validate-config
```

Bei Erfolg erscheint `Config OK` mit Projektname, Version und Zahl der erlaubten Kanten.

## 4. Rohtext einlesen, vorprüfen und Kandidaten extrahieren

### Optionaler Vorabschritt: Dokument-Dubletten prüfen (`dedup-docs`)

Vor großen Läufen findet `dedup-docs` (Read-only, Standard `--embed-provider kiconnect` mit `inferenz-qwen3-embedding-8b`; offline mit `--embed-provider ollama`) Mehrfachausgaben und mehrsprachige Übersetzungen (z. B. FR↔EN) im Quellenordner:

```powershell
python cli.py --config config\mein_projekt.json dedup-docs `
  --inputs sources `
  --output-dir runs\dedup_docs `
  --threshold 0.90 `
  --max-words 450
```

Ausgaben sind `dedup_review_report.csv` und `dedup_review_report.md`; Quelldateien werden nicht verändert oder gelöscht.

### Erst ohne API-Kosten testen

`--dry-run` liest die Quelle ein und zeigt, ob Text und Chunks erkannt werden. Dabei erfolgen keine API-Aufrufe und es entstehen keine Ausgabedateien:

```powershell
python cli.py --config config\mein_projekt.json extract `
  --input sources\study.md `
  --output data\study_candidates.json `
  --dry-run
```

Für PDF-Dateien wird die Textebene seitenweise ausgelesen; die Originalseitenzahlen werden den Chunks mitgegeben. Seiten ohne extrahierbaren Text werden gemeldet. Wenn gar keine Textebene vorhanden ist, bricht der Lauf mit einem Hinweis auf die nicht unterstützte OCR ab.

Markdown mit Markern wie `**[Originalseite 12]**` wird seitenbasiert gechunked. Unmarkiertes Markdown wird nach Zeichenlänge, bevorzugt an Absatz- und Zeilengrenzen, aufgeteilt. Die Einstellungen `pages_per_chunk`, `overlap_pages`, `max_chars` und optional `overlap_chars` in `qa_settings` steuern das Chunking; Chunks unter `min_chunk_chars` (Standard: 300 Zeichen) werden übersprungen.

Die QA vergleicht Zitatwörter heuristisch mit dem jeweiligen Chunk und sucht optional nach Namen aus `corpus_author_keywords`. Ein positiver Zitat-Check beweist nicht, dass die Interpretation oder Seitenangabe stimmt.
Kann ein kurzes Zitat nicht sicher automatisch geprüft werden, erscheint im Review `ZU KURZ`; diese Stellen müssen manuell kontrolliert werden.

### Extraktion starten

Wählen Sie einen unterstützten Provider und geben Sie Eingabe und Ausgabe an:

```powershell
python cli.py --config config\mein_projekt.json extract `
  --input sources\study.md `
  --output data\study_candidates.json `
  --provider nvidia `
  --source-id Study_2025
```

PDF-Beispiel:

```powershell
python cli.py --config config\mein_projekt.json extract `
  --input sources\study.pdf `
  --output data\study_candidates.json `
  --provider gemini
```

Unterstützte Provider sind `nvidia`, `gemini`, `mistral`, `kiconnect` und `openai_compatible`. `--model` überschreibt das konfigurierte Modell (z. B. `gemma-4-31b-it` über `--provider gemini` oder `inferenz-mistral-small-4-119b` über `--provider kiconnect`); für NVIDIA und `openai_compatible` ist ein Modell entweder hier oder unter `provider_defaults` erforderlich. `--delay` setzt die Pause zwischen Anfragen. `--source-id` wird einheitlich auf alle extrahierten Belege der Quelle gesetzt, damit das Within-Study-Pooling konsistent bleibt; ohne Angabe wird sie aus dem Dateinamen abgeleitet.

Für gezielte Teil- oder Supplement-Läufe (z. B. eine einzelne neu spezifizierte Kante) filtert `--edge SRC->DST` die aktive Kantenmenge ohne zweite Config. Wird `--input` auf ein Quellenverzeichnis gesetzt, verarbeitet `extract` alle `.md`/`.markdown`/`.pdf`-Dateien (außer `README.md`) im Batch. Jede Datei erhält eine normalisierte `source_id`; kollidierende Dateinamen werden vor dem Lauf abgewiesen. Mit `--no-per-file-review` verzichten Sie bei Batch-Läufen auf hunderte einzelne `_review.md`-Dateien. Ein aggregiertes Duplikat wird standardmäßig nicht erzeugt. Wenn es ausdrücklich benötigt wird, kann es mit `--combined-output data\all_candidates.json` angefordert werden; das Aggregat wird nur bei vollständig erfolgreichen Läufen atomar aktualisiert.

Bei langen Dateinamen (Dateiname > 32 Zeichen) legt `extract` automatisch kurze Checkpoint-Ordner (`.chk_<sha1[:12]>`) an, um Windows-`MAX_PATH`-Fehler zu vermeiden.

Die extrahierten Chunks werden an den gewählten Provider übertragen. Die CLI unterstützt derzeit keinen lokalen LLM-Provider. Bei `gemini` muss das optionale SDK aus Schritt 2 installiert sein.

Der Lauf erzeugt:

- die angegebene Kandidaten-JSON,
- eine Metadaten-Datei mit `.meta.json`-Endung (zum Beispiel `study_candidates.meta.json`) mit SHA-256-Hashes von Quelle und Config, Provider, Modell, `source_id`, Prompt-Version, `bibliography_cutoff` (erkanntes EN/FR/DE-Literaturverzeichnis ab der zweiten Dokumenthälfte), `missing_rationale_count` sowie Erstellungszeit,
- eine Review-Datei mit `_review.md` vor der Dateiendung, zum Beispiel `study_candidates_review.md` (inkl. protokolliertem Bibliographie-Cutoff),
- einen Checkpoint-Ordner neben der Ausgabe.

**XAI-Begründungspflicht:** `extract_with_retry(..., require_rationale=True)` in `pipeline/llm_client.py` fordert fehlende oder Platzhalter-Begründungen (`ambiguity_note`) bereits während der laufenden Extraktion automatisch inline nach. Für ältere Bestandsdateien ohne vollständige Begründungen steht das separate Nachfüll-Skript `pipeline/backfill_rationales.py` bereit (mutiert ausschließlich leere `ambiguity_note`-Felder und lässt Klassifikationen, Kanten, Testtypen und Zitate unverändert).

Bei längeren Dateien können Sie mit `--resume` gültige Chunks wiederverwenden. Stimmen Chunk, Config, Provider, Modell oder Prompt-Version nicht mit dem Checkpoint überein, wird der Chunk neu verarbeitet. Fehlgeschlagene Chunks werden im Review-Bericht aufgeführt; ein Lauf mit Fehlern endet mit Exit-Code 3 und behält die Checkpoints zur Fortsetzung. Nach vollständigem Erfolg werden Checkpoints standardmäßig entfernt; `--keep-checkpoints` erhält sie ausdrücklich. Die Kandidaten-JSON enthält einen Analyse-Fingerprint und den SHA-256-Hash der Quelle.

### Provider-Modelle konfigurieren

`provider_defaults` in der Projekt-Config legt unter anderem Standardmodelle und Anfragepausen fest. NVIDIA und Gemini nutzen ihre dort vorhandenen Defaults. Mistral verwendet ohne `--model` das Modell `mistral-small-latest`.

## 5. Kandidaten prüfen und freigeben

Öffnen Sie die `_review.md`-Datei und die Kandidaten-JSON. Die automatische QA markiert insbesondere:

- ob genügend Wörter des extrahierten Zitats im zugehörigen Chunk vorkommen; `ZU KURZ` markiert nicht sicher automatisch prüfbare Zitate,
- ob konfigurierte Korpus-Autoren als mögliche Sekundärzitate erkannt wurden,
- ob ein Chunk keine Evidenz geliefert hat.

Diese Checks sind Hinweise, keine fachliche Verifikation. Prüfen Sie für jeden Kandidaten insbesondere:

1. Stimmt das Zitat mit der Quelle überein, und ist die Seitenangabe richtig?
2. Gehört der Beleg zur richtigen Untersuchungseinheit und Phase?
3. Belegt der Text tatsächlich die codierte Kausalkante?
4. Sind Testtyp, Richtung und erforderliche `rule_flags` korrekt?
5. Handelt es sich um ein Sekundärzitat, einen Gegenbeleg oder einen mehrdeutigen Fall?

Kandidaten starten immer mit `verified_by_human: false`. Ändern Sie den Wert in der JSON-Datei **nur für fachlich geprüfte Belege** auf `true`. Lassen Sie verworfene oder ungeprüfte Belege auf `false` oder entfernen Sie sie. Die Bayes-Auswertung ignoriert Belege, die nicht verifiziert sind.

### Deterministische Regelbereinigung (`verify-rules`)

Für größere Korpora wendet `verify-rules` (themenunabhängig in `pipeline/clean.py`) alle formalen Filter reproduzierbar aus der Config an: Ziel-Einheiten/-Phasen, `exclude_source_prefixes` (plus optional `--exclude-prefix`), exakte Zitat-Deduplizierung innerhalb derselben Quelle, `qa_settings.regex_exclusion_rules` sowie optional eine Cross-Study-Echo-Deduplizierung (`--echo-dedup-threshold 0.90`).

```powershell
python cli.py --config config\mein_projekt.json verify-rules `
  --input data\merged_quorum2.json `
  --output data\merged_quorum2_verified.json `
  --echo-dedup-threshold 0.0
```

Aus Sicherheitsgründen bleibt `verified_by_human` dabei standardmäßig **`false`**; erst das explizite Flag `--mark-verified` setzt es auf `true`. Zusätzlich erzeugt `verify-rules`:
- **`*_verification_log.json`** mit Zusammenfassung, Beispielen und vollständiger Einzelliste `removed_items` (jeder ausgeschlossene Beleg inkl. Regelname, Zitat, Begründung und ggf. exaktem `cos=`-Wert bei Echo-Deduplizierung),
- **`*_removed_report.md`** als menschenlesbaren False-Positive-Prüfbericht über alle Ausschlüsse.

### Zweistufiges HTML-Blind-Review (`blind-review`)

Als optionaler Schritt gegen Ankereffekte erzeugt `blind-review` ein interaktives HTML-Arbeitsblatt für eine geschichtete Stichprobe (Standard `n = 30`) mit direkten Quell-Links sowie Bogen- und Schlüssel-CSVs:

```powershell
python cli.py --config config\mein_projekt.json blind-review `
  --corpus c1=data\merged_quorum2_verified.json `
  --sources-dir sources `
  --output-dir runs\blind_review `
  --sample 30
```

Die Auswertung des ausgefüllten CSV-Bogens erfolgt symmetrisch in R:

```powershell
Rscript r_analysis/evaluate_blind_review.R runs\blind_review\blind_review_ausgefuellt.csv runs\mein_lauf runs\blind_review
```

### Vollständige Kuratierung & Modifikation: HTML-Evidenz-Workbench (`workbench` & `apply-workbench`)

Die Workbench (`pipeline/workbench.py`) verlegt die finale menschliche Prüfung **vor Stufe 3** und bündelt *alle* verifizierten Belege über beliebig viele Korpora hinweg in einer einzigen interaktiven, durchsuch- und editierbaren HTML-Datei:

```powershell
python cli.py --config config\mein_projekt.json workbench `
  --corpus c1=runs\mein_lauf\c1\quorum2_verified.json `
  --sources-dir sources `
  --blind-review-csv runs\mein_lauf\blind_review\blind_review_ausgefuellt.csv `
  --output-dir runs\mein_lauf\workbench `
  --alpha 0.7
```

**Kernfunktionen:**
- **Transparenz & Navigation:** Konzeptbaum-Navigator (`allowed_edges`, `control_nodes`, `outcome_nodes`), Volltextsuche mit Hervorhebung, 13 Filter (u. a. Modifikation, Cluster-Match, Konsens/Abweichung), 8 Sortiermodi (u. a. Konzeptbaum-Kette und `Bayes-Gewicht |dB|`), lokale Auto-Speicherung.
- **XAI-Anzeige je Beleg:** Alle Einzelmodell-Stimmen und -Begründungen in eigenen Absätzen, `Match`-Herkunfts-Badge (`Lex` / `Embed(...)` / `Hybrid(...)`), deterministisches Bayes-Gewicht (`dB`, Studien-Decay $\alpha \cdot \gamma^r$) sowie direkte PDF- (`#page=N`) und Markdown-Links.
- **In-Place-Modifikation & Audit-Trail:** 8 Felder editierbar (`region`, `phase`, `kante`, `richtung`, `testtyp`, `quelle`, `page`, `zitat`) mit unveränderlicher Diff-Box (`Vorher KI → Nachher Mensch`), Änderungsbegründung und Wiederherstellung der KI-Ausgangswerte.
- **Exporte:** Erweiterte CSV, JSON-Freigabe (`evidenz_freigabe.json`), Änderungsprotokoll (`.md`) und Markdown-Exzerpt.

Anschließend übernimmt `apply-workbench` den exportierten Status (`evidenz_freigabe.json` oder `.csv`) deterministisch, validiert alle manuellen Korrekturen gegen die Projekt-Config, taggt die Änderungen in `ambiguity_note` und schreibt ein eigenes Audit-Log (`*_human_audit_log.json`):

```powershell
python cli.py --config config\mein_projekt.json apply-workbench `
  --input runs\mein_lauf\c1\quorum2_verified.json `
  --workbench runs\mein_lauf\workbench\evidenz_freigabe.json `
  --output runs\mein_lauf\c1\quorum2_human_curated.json `
  --corpus-label c1 `
  --keep-open
```

Ohne `--keep-open` werden nur ausdrücklich freigegebene Belege in die kuratierte Datei übernommen; mit `--keep-open` bleiben offene/zurückgestellte Belege mit `verified_by_human: false` enthalten (und werden von Python/R-Bayes weiterhin ausgeschlossen).

Bei Extraktionsfehlern oder auffälligen Zitaten korrigieren Sie zuerst Quelle, Config oder Prompt-Annahmen und führen Sie den Lauf gegebenenfalls mit `--resume` erneut aus.

## 6. Verifizierte Evidenz auswerten

Die Kandidaten-JSON hat die Form `{"source_document": "...", "evidences": [...]}`. Nach der Prüfung verwenden Sie dieselbe Datei als Eingabe:

```powershell
python cli.py --config config\mein_projekt.json analyze `
  --input data\study_candidates.json
```

Optional können Sie die Evidenzstärke konservativer gewichten oder zusätzlich **Weight of Evidence (dB)** sowie **Alpha-, Gamma- und Prior-Sensitivitätsanalysen** ausgeben lassen:

```powershell
python cli.py --config config\mein_projekt.json analyze `
  --input data\study_candidates.json `
  --alpha 0.7 `
  --sensitivity `
  --robustness `
  --output data\report_verified.json
```

Die Befehle `analyze`, `audit-corpus` und `intercoder` unterstützen alle das Flag `--output <datei.json>` für atomares **UTF-8 ohne BOM** (vermeidet UTF-16-BOM-Dateien durch PowerShell-Umleitung `>`).

Ein optionales Coverage-Manifest dokumentiert, welche Quellen in jeder Ziel-Phasen-Kombination vollständig geprüft wurden:

```json
{
  "project_name": "mein_projekt",
  "records": [
    {
      "case_unit": "Fall_A",
      "phase": "2012-2016",
      "reviewed_source_ids": ["Study_2024"],
      "complete": true
    }
  ]
}
```

Übergeben Sie es mit `--coverage data\coverage.json`. Abwesenheits-Likelihoods werden nur dann angewendet, wenn **alle** `target_phases` der Untersuchungseinheit als vollständig abgedeckt markiert sind. Ohne vollständige Abdeckung wird die Regel nicht als Evidenz gewertet; `absence_not_assessed` nennt die fehlenden Phasen. Positive verifizierte Evidenz aktualisiert weiterhin normal. Das Manifest ist eine menschliche Aussage zur Vollständigkeit des Korpus, kein automatisch aus einer Extraktion ableitbarer QA-Wert.

Für Einzelquellen-Ausgaben kann `--source sources\study.md` zusätzlich prüfen, ob der aktuelle Quell-Hash zur gespeicherten Provenienz passt. Aggregierte oder ältere JSON-Dateien ohne Provenienz können diese Einzelquellenprüfung nicht leisten; bei älteren Dateien gibt die Pipeline eine Warnung aus, bei einem abweichenden Analyse-Fingerprint bricht sie ab.

Das JSON-Ergebnis im Bayes-Modus enthält je Ziel-Untersuchungseinheit `probs`, `study_count`, ausgelöste `absence`-Regeln und `absence_not_assessed`. Mit `--sensitivity` kommen `net_woe_db`, `study_woe_db`, `alpha_sensitivity`, `gamma_sensitivity`, `prior_sensitivity` und `top_hypothesis_stable` hinzu. Mit `--max-per-study N` werden Belege deterministisch und gleichmäßig verteilt auf höchstens `N` je `(case_unit, source_id)` begrenzt; mit `--robustness` ergänzt die Ausgabe eine Robustheitsmatrix (`equal_test_type`, `capped_per_study`, `capped_equal_test_type`, `one_vote_per_study`). Mit `--compare-config <alt.json>` werden zwei begründete Likelihood-Matrizen direkt verglichen (`stable_across_configs`). Zur vorgelagerten Qualitäts- und Bias-Prüfung stehen `cli.py audit-corpus --input <verified.json>` sowie `cli.py coverage-template --input <verified.json> --output <coverage.json>` (`complete: false` als Sicherheitsriegel) bereit. Innerhalb derselben Studie werden Belege über Phasen und Testtypen hinweg gemeinsam diskontiert. Im `descriptive`-Modus gibt `analyze` ausschließlich verifizierte Belegzahlen nach Fall, Phase, Test und Richtung aus; ein Posterior wird technisch verweigert. Bayesianische Resultate bleiben bedingt auf Modellannahmen und sind kein automatischer Kausalitätsnachweis.

## 7. Multi-Coder-Vergleich und Konsolidierung (`intercoder` & `merge`)

Wenn mehrere Personen oder Modelle (z. B. `nvidia`, `gemini`, `gemma4`) dieselben Quellen codiert haben, vergleichen Sie zunächst paarweise die Kanten- und Richtungsübereinstimmung. `direction_agreement` zählt nur identische Richtungs-Sets; Teilüberschneidungen (`direction_partial_agreement`) und widersprüchliche Richtungen (`direction_conflict_rate`) werden separat ausgewiesen:

```powershell
python cli.py --config config\mein_projekt.json intercoder `
  --file-a data\coder_a.json `
  --file-b data\coder_b.json
```

Anschließend können Sie beliebig viele Extraktions-JSONs (Quellen und/oder Modelle) mit `merge` konsolidieren. Empfohlen wird ein heterogenes Ensemble aus mindestens einem **High-Precision**-Modell (z. B. `Qwen38.S`, `Open AI OSS`, `gemma-4-31b-it`, `gemini-3.5-flash-lite`) und einem **High-Recall**-Modell (z. B. `inferenz-mistral-small-4-119b`, `minimax-m3.1-flash`) – z. B. vollständig über den Hochschul-Endpoint `--provider kiconnect` reproduzierbar. Über Textvergleich und Token-Overlap ($\ge 65\,\%$) werden identische Stellen geclustert und im erzeugten `*_review.md` priorisiert unter **`Zu klärende Kandidaten (Action Required)`** (Konflikte, Gegenbelege, Fallback-Einheiten/-Phasen, Ambiguitätsnotizen) ausgewiesen. Die Clusterbildung ist unabhängig von der Reihenfolge der Eingabedateien. Mit `--min-coders 2` aktivieren Sie ein Quorum, sodass nur Stellen übernommen werden, die von mindestens zwei unabhängigen Codern erkannt wurden. `--quote-similarity` muss zwischen 0 und 1 und `--min-coders` mindestens 1 liegen. Die JSON-Ausgabe und der Review-Bericht dürfen keine der Eingabedateien überschreiben:

```powershell
python cli.py --config config\mein_projekt.json merge `
  --inputs model_a=data\coder_a.json model_b=data\coder_b.json model_c=data\coder_c.json `
  --output data\merged_quorum2.json `
  --min-coders 2 `
  --conflict-policy majority `
  --embed-merge `
  --embed-threshold 0.88
```

Mit `--embed-merge` aktiviert `merge` optionales **Hybrid-Matching** (Token-Overlap **oder** Embedding-Cosine ≥ `--embed-threshold` innerhalb derselben Quelle; Standard: `--embed-provider kiconnect`), sodass auch leicht paraphrasierte Zitate zwischen verschiedenen Modellen zusammengeführt werden. Jedes Cluster protokolliert die Herkunft des Matches direkt in `ambiguity_note` (`Match=Lex`, `Match=Embed(0.xx)` oder `Match=Hybrid(...)`). Mit `--conflict-policy majority` wird bei Modell-Dissens (z. B. abweichender Phase oder Untersuchungseinheit) genau 1 Mehrheitskandidat pro Zitat-Cluster ausgegeben (Standard: `all` gibt alle Varianten aus), während alle abweichenden Codierungen in der Review-Datei erhalten bleiben.

Darüber hinaus exportiert `merge` automatisch **alle** per symmetrischem Option-A-Quorum verworfenen Patt-/Konfliktfälle als **`*_dropped_ties.json`** und **`*_dropped_ties.md`** (inkl. `tie_type`, konkurrierenden Paaren, Zitat, `Match`-Typ sowie allen Einzelstimmen und Begründungen). Mit `--spot-check-dropped N` wird zusätzlich eine deterministische Stichprobe (`*_dropped_spotcheck.md`, Gegenbelege priorisiert) der per Quorum ausgefilterten `1/N`-Kandidaten erzeugt.

## 8. Projekt-Codebuch automatisch erzeugen (`codebook`)

Am Abschluss eines Projekts erzeugt `codebook` automatisch ein vollständiges Markdown-Codebuch aus der Projekt-Config und (falls vorhanden) `sources\sources_manifest.json`:

```powershell
python cli.py --config config\mein_projekt.json codebook
```

Ohne `--output` entsteht `CODEBOOK_<project_name>.md`. Mit `--sources-manifest` lässt sich ein abweichender Manifest-Pfad angeben. Ein explizit angegebener, nicht existierender Manifest-Pfad wird als Fehler gemeldet; das Codebuch kann das Manifest nicht überschreiben.

## 9. Unüberwachter Cluster-Gegencheck (`cluster-check`)

Zur post-hoc-Strukturprüfung gegen bestätigende Codier-Biases und Sprach-Confounding clustert `cluster-check` (benötigt `requirements-analysis.txt`; Standard: `--embed-provider kiconnect` mit `inferenz-qwen3-embedding-8b`, optional `inferenz-e5-mistral-7b-instruct` oder `--embed-provider ollama`) alle Zitate ohne Nutzung der vergebenen Labels — global und innerhalb jeder Ziel-Einheit:

```powershell
python cli.py --config config\mein_projekt.json cluster-check `
  --inputs c1=data\merged_quorum2_verified.json `
  --output-dir runs\analysis `
  --method both `
  --hdbscan-pca 10 `
  --cache runs\analysis\embeddings_cache.npz
```

Standardmäßig wird vor dem Clustering unüberwachtes **Per-Language Mean-Centering** angewendet (deaktivierbar über `--no-language-center`), um FR↔EN-Sprachtrennung im Embedding-Raum zu neutralisieren. Ausgegeben werden `CLUSTER_CHECK_*.md` sowie CSV-Dateien zu Confounder-NMI, k-Grid, Cluster-Profilen (inkl. c-TF-IDF-Begriffen) und 2D-Projektion.

## 10. R-Analyse-Schicht (`r_analysis/`) & SymPy-Kontrollrechnung

Die themenunabhängige R-Schicht reproduziert `pipeline/bayes_3h.py` exakt und ergänzt **Monte-Carlo-Bayes**, **Leave-One-Study-Out (LOSO)** sowie **`irrCAC`-Metriken**:

```powershell
Rscript r_analysis/run_analysis.R config\mein_projekt.json data\merged_quorum2_verified.json runs\r_bayes 0.7 5000
```

Ausgaben sind `r_analysis_results.json` und `r_loso.csv`. Details zu weiteren generischen Skripten (`intercoder_irr.R`, `evaluate_blind_review.R`) stehen in [`r_analysis/README.md`](r_analysis/README.md).

Für eine exakte 50-stellige symbolische Gegenrechnung gegen Python und R (benötigt `sympy`):

```powershell
python pipeline/sympy_verify.py --config config\mein_projekt.json --run-dir runs\mein_lauf --parity-csv runs\mein_lauf\analysis\parity.csv --out-md runs\mein_lauf\analysis\SYMPY_VERIFY.md --alpha 0.7
```

Für vier datengetriebene 300-DPI-Publikationsgrafiken aus einem abgeschlossenen Lauf (benötigt `matplotlib`):

```powershell
python pipeline/report_plots.py --config config\mein_projekt.json --run-dir runs\mein_lauf --out-dir runs\mein_lauf\analysis\figures --alpha 0.7
```

Erzeugt werden `fig01_cluster_und_validierung.png`, `fig02_posteriors_und_mc_intervalle.png`, `fig03_interaktionskorridor_und_kippschwellen.png` und `fig04_robustheit_und_audit.png`.

## 11. End-to-End-Orchestrierung mit `run_study.py`

`run_study.py` führt beliebige Teilmengen der **13 kanonischen Schritte** in fester 3-Stufen-Reihenfolge aus (`dedup → extract → merge → verify → blind_review → workbench → apply_workbench → audit → analyze → cluster → r_bayes → sympy → report_plots`) und schreibt ein SHA-256-Protokoll (`run_manifest.json`):

```powershell
# Stufe 1 + 2 vorbereiten (Dry-Run)
python run_study.py `
  --config config\sahel_final.json `
  --run-dir runs\mein_lauf `
  --corpora c1=sources `
  --steps dedup,extract,merge,verify,blind_review,workbench `
  --provider kiconnect `
  --models "qwen38s=Qwen38.S" "openai_oss=Open AI OSS kreativ student" "mistral_small4=inferenz-mistral-small-4-119b" `
  --embed-merge --spot-check-dropped 30 --echo-dedup-threshold 0.0 --delay 1.0 --blind-sample 30 --dry-run

# Stufe 2b + 3 nach Export aus der HTML-Workbench (Dry-Run)
python run_study.py `
  --config config\sahel_final.json `
  --run-dir runs\mein_lauf `
  --corpora c1=sources `
  --steps apply_workbench,audit,analyze,cluster,r_bayes,sympy,report_plots `
  --workbench-export runs\mein_lauf\workbench\evidenz_freigabe.json `
  --use-curated --keep-open --alpha 0.7 --dry-run
```

Entfernen Sie `--dry-run`, um den Lauf real auszuführen. Wichtige Steuerflags für den Human-in-the-Loop-Übergang sind `--spot-check-dropped N` (Standard `30`), `--workbench-export <pfad>` (explizite JSON-/CSV-Freigabe), `--keep-open` (behält offene Belege mit `verified_by_human=false`) und `--use-curated` (nutzt `quorum2_human_curated.json` in Stufe 3; bei enthaltenem `apply_workbench` automatisch aktiv). Ohne `--mark-verified` belässt `verify` `verified_by_human` auf `false`.

## Grenzen und Checkliste

- PDFs benötigen eine Textebene. Gescannte PDFs/OCR, DOCX und HTML werden nicht unterstützt.
- Die CLI extrahiert mit einem LLM; Sie müssen die Kandidaten dennoch selbst prüfen und freigeben.
- Der gewählte Provider erhält den jeweiligen Chunk des Quelltexts. Prüfen Sie Datenschutz- und Nutzungsbedingungen.
- Begründen Sie Prozessmodell, Priors, Likelihoods, `gamma_within_study` und Abwesenheitstests methodisch.
- Prüfen Sie Zitate, Seiten, Quellen-IDs, Fälle, Phasen, Kanten, Testtypen, Richtungen und Pflichtflags vor `verified_by_human: true`.
