# Nutzeranleitung: Policy Tracing von Rohtext bis Auswertung

## Ablauf im Überblick

1. Forschungsfrage, Hypothesen und Prozessmodell festlegen.
2. Projekt-Config erstellen und prüfen.
3. Markdown oder ein durchsuchbares PDF mit einem LLM in Evidenzkandidaten umwandeln.
4. Kandidaten und QA-Hinweise fachlich prüfen; nur freigegebene Belege verifizieren.
5. Verifizierte JSON-Datei Bayesianisch auswerten oder Codierungen vergleichen.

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
- **Provider-Zugang:** Für die Extraktion wird ein API-Schlüssel für NVIDIA, Gemini oder Mistral benötigt. Der Rohtext wird zur Analyse an den ausgewählten Provider übertragen. Prüfen Sie vorher Datenschutz, Nutzungsbedingungen und Ihre Berechtigung, die Texte dort verarbeiten zu lassen.

## 2. Projektumgebung einrichten

Öffnen Sie PowerShell im Projektordner `ProcessTracing_LLM_Pipeline`. Erstellen Sie bei Bedarf eine virtuelle Umgebung und installieren Sie die Abhängigkeiten:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Gemini benötigt zusätzlich das optionale SDK:

```powershell
python -m pip install google-genai
```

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

Kopieren Sie [sahel_study.json](config/sahel_study.json) als Ausgangspunkt nach `config\mein_projekt.json` und ersetzen Sie alle themenspezifischen Werte. Legen Sie die auszuwertenden Dokumente in [`sources/`](sources/README.md) ab (Dokument-ID-Zuordnung in [`sources_manifest.json`](sources/sources_manifest.json), allgemeines Codebuch in [`CODEBOOK.md`](CODEBOOK.md) und ausgefülltes Beispiel in [`CODEBOOK_EXAMPLE_SAHEL.md`](CODEBOOK_EXAMPLE_SAHEL.md)):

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
- `qa_settings`: Chunk- und QA-Einstellungen; `corpus_author_keywords` enthält optionale Autorennamen für Sekundärzitat-Hinweise,
- `provider_defaults`: Modell- und Verzögerungseinstellungen.

Jeder Likelihood-Schlüssel hat die Form `"Testtyp|Richtung"`, zum Beispiel `"Hoop|supports_H1"`. Für jede tatsächlich verwendete Kombination muss es einen Likelihood-Eintrag geben, der **genau einen Wert für jede Hypothese** enthält. Alle Werte müssen größer als 0 und höchstens 1 sein; die Priors müssen sich zu 1 summieren.

Wenn eine Kante einen Pflichtflag-Eintrag in `coding_rules.required_flags` hat, muss der Beleg das passende Feld in `rule_flags` auf `true` setzen. Fehlen `target_case_units` oder `target_phases`, werden jeweils alle definierten Werte ausgewertet.

Prüfen Sie die Config vor dem kostenpflichtigen Extraktionslauf:

```powershell
python cli.py --config config\mein_projekt.json validate-config
```

Bei Erfolg erscheint `Config OK` mit Projektname, Version und Zahl der erlaubten Kanten.

## 4. Rohtext einlesen und Kandidaten extrahieren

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

Für gezielte Teil- oder Supplement-Läufe (z. B. eine einzelne neu spezifizierte Kante) filtert `--edge SRC->DST` die aktive Kantenmenge ohne zweite Config. Wird `--input` auf ein Quellenverzeichnis gesetzt, verarbeitet `extract` alle `.md`/`.markdown`/`.pdf`-Dateien (außer `README.md`) im Batch. Jede Datei erhält eine normalisierte `source_id`; kollidierende Dateinamen werden vor dem Lauf abgewiesen. Ein aggregiertes Duplikat wird standardmäßig nicht erzeugt. Wenn es ausdrücklich benötigt wird, kann es mit `--combined-output data\all_candidates.json` angefordert werden; der Aggregate wird nur bei vollständig erfolgreichen Läufen atomar aktualisiert.

Die extrahierten Chunks werden an den gewählten Provider übertragen. Die CLI unterstützt derzeit keinen lokalen LLM-Provider. Bei `gemini` muss das optionale SDK aus Schritt 2 installiert sein.

Der Lauf erzeugt:

- die angegebene Kandidaten-JSON,
- eine Metadaten-Datei mit `.meta.json`-Endung (zum Beispiel `study_candidates.meta.json`) mit SHA-256-Hashes von Quelle und Config sowie Provider, Modell, `source_id`, Prompt-Version und Erstellungszeit,
- eine Review-Datei mit `_review.md` vor der Dateiendung, zum Beispiel `study_candidates_review.md`,
- einen Checkpoint-Ordner neben der Ausgabe.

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
  --sensitivity
```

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
  --conflict-policy majority
```

Mit `--conflict-policy majority` wird bei Modell-Dissens (z. B. abweichender Phase oder Untersuchungseinheit) genau 1 Mehrheitskandidat pro Zitat-Cluster ausgegeben (Standard: `all` gibt alle Varianten aus), während alle abweichenden Codierungen in der Review-Datei erhalten bleiben. Mit `--spot-check-dropped N` wird zusätzlich eine deterministische Stichprobe (`*_dropped_spotcheck.md`, Gegenbelege priorisiert) der per Quorum ausgefilterten `1/N`-Kandidaten erzeugt.

## 8. Projekt-Codebuch automatisch erzeugen (`codebook`)

Am Abschluss eines Projekts erzeugt `codebook` automatisch ein vollständiges Markdown-Codebuch aus der Projekt-Config und (falls vorhanden) `sources\sources_manifest.json`:

```powershell
python cli.py --config config\mein_projekt.json codebook
```

Ohne `--output` entsteht `CODEBOOK_<project_name>.md`. Mit `--sources-manifest` lässt sich ein abweichender Manifest-Pfad angeben. Ein explizit angegebener, nicht existierender Manifest-Pfad wird als Fehler gemeldet; das Codebuch kann das Manifest nicht überschreiben.

## Grenzen und Checkliste

- PDFs benötigen eine Textebene. Gescannte PDFs/OCR, DOCX und HTML werden nicht unterstützt.
- Die CLI extrahiert mit einem LLM; Sie müssen die Kandidaten dennoch selbst prüfen und freigeben.
- Der gewählte Provider erhält den jeweiligen Chunk des Quelltexts. Prüfen Sie Datenschutz- und Nutzungsbedingungen.
- Begründen Sie Prozessmodell, Priors, Likelihoods, `gamma_within_study` und Abwesenheitstests methodisch.
- Prüfen Sie Zitate, Seiten, Quellen-IDs, Fälle, Phasen, Kanten, Testtypen, Richtungen und Pflichtflags vor `verified_by_human: true`.
