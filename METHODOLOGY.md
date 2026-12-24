# Methodik, Validität und Kritisierbarkeit der LLM-Process-Tracing-Pipeline

Dieses Dokument legt die methodischen Grundlagen, Designentscheidungen und expliziten Grenzen der `ProcessTracing_LLM_Pipeline` offen, damit Dritte (z. B. Gutachter:innen und Fachkolleg:innen) jeden Auswertungsschritt vom Rohtext bis zur Posteriori-Wahrscheinlichkeit nachvollziehen und gezielt kritisieren können.

---

## 1. Methodischer Rahmen: Bayesian Process Tracing

Die Auswertung folgt dem formalisierten **Bayesian Process Tracing** (vgl. Fairfield & Charman 2022) und trennt strikt zwischen **theoretischem Design** (`config/*.json`) und **generischer Auswertungslogik** (`pipeline/`):

1. **Kausale Mechanismus-Tests (`Hoop` vs. `Smoking_Gun` – Anti-Inflation-Regel):**
   - **`Hoop`-Evidenz** ist der konservative Standard für notwendige Struktur-/Kontextbedingungen, allgemeine Einschätzungen oder Zusammenfassungen (hohe Likelihood unter $H_1$ und $H_2$, geringe Trennschärfe allein).
   - **`Smoking_Gun`-Evidenz** darf nur vergeben werden, wenn das wörtliche Zitat selbst einen **konkreten, beobachtbaren Mechanismus** (*Akteur + konkrete Handlung/Verfahren + Wirkung*) beschreibt, der unter den Alternativhypothesen deutlich unplausibler ist. Die Zugehörigkeit zu `coding_rules.smoking_gun_edges` ist ausdrücklich **kein Automatismus** für `Smoking_Gun` (Prompt-Härtung in `pipeline/llm_client.py`, Warnhinweis in `validate-config` und nachgelagerte Prüfung via `audit-corpus` / `--robustness`).
2. **Within-Study-Pooling ($\gamma \in (0, 1]$):**
   Mehrere Belege derselben Quelle (`source_id`) innerhalb einer Untersuchungseinheit sind abhängig – auch wenn sie in verschiedenen Phasen oder als verschiedene Testtypen codiert sind. Die Belege werden zunächst dedupliziert und anschließend über die gesamte Studie nach ihrer diskriminierenden Stärke sortiert; zusätzliche Evidenzbeiträge werden mit $\gamma^k$ diskontiert. Gleich starke Belege teilen sich symmetrisch die Gewichte ihrer Rangplätze, sodass ihre Reihenfolge das Ergebnis nicht verändert. Phasen- oder Testtypwechsel starten die Gewichtung nicht erneut. Damit hängt das Ergebnis nicht davon ab, wie viele technische Strata eine Studie belegt. Die korrekte Gruppierung hängt dennoch an `source_id`: zusammenhängende Berichtsserien müssen nach begründeter Entscheidung ggf. dieselbe Quellen-/Studien-ID erhalten.
3. **Absence-of-Evidence-Updating:**
   Abwesenheit ist nur interpretierbar, wenn die Möglichkeit zur Beobachtung gegeben war. Regeln aus `bayesian.absence_rules` werden deshalb nur angewendet, wenn ein separates Coverage-Manifest für die Ziel-Einheit **jede Zielphase** als vollständig geprüft ausweist. Sonst wird kein Abwesenheits-Likelihood-Update vorgenommen und `absence_not_assessed` ausgewiesen. Diese menschliche Korpusabdeckung darf nicht mit „Extraktion fand keinen Beleg“ verwechselt werden.
4. **Sensitivitätsanalyse & Weight of Evidence (`--sensitivity`):**
   Da die in `config/*.json` gesetzten Likelihoods theoretisch-konzeptionelle Annahmen darstellen, berechnet `cli.py analyze --sensitivity` gemäß **Fairfield & Charman (2022, Kap. 4.2–4.3 & 7.2.3)** automatisch:
   - **Weight of Evidence ($\text{WoE}$ in Dezibel, $\text{dB}$):** Netto-Evidenzgewicht sowie Einzelbeitrag je Studie (`study_woe_db`), um sichtbar zu machen, wie stark jede Quelle zwischen Hypothesen diskriminiert.
   - **$\alpha$-, $\gamma$- & Prior-Sensitivitätsmatrix:** Prüfung über $\alpha \in \{1.0, 0.7, 0.5\}$, $\gamma \in \{0, 0.25, 0.5, 0.75, 1\}$ sowie unter skeptischen Priors ($60\,\%$ Gewicht auf jeweils eine Hypothese), inkl. Stabilitätsflag `top_hypothesis_stable`. $\gamma=0$ ist ein Maximalstärke-Benchmark: Es bleibt nur die stärkste Rangposition pro Studie wirksam; Gleichstände teilen dieses Gewicht symmetrisch. Das ist kein empirisch geschätzter Parameter.
   - **Kausale Rechtfertigung (Humphreys & Jacobs 2023, Kap. 15–17):** Probative Werte folgen aus theoretischen Annahmen des Kausalmodells (*„no causes in, no causes out“*) und müssen daher im Untersuchungsdesign begründet und gegen Prior- sowie Likelihood-Variationen getestet werden.

### Evidenz-Abhängigkeit, dB-Asymmetrie & Robustheitsmatrix (`--max-per-study`, `--robustness`)

Aus den beiden methodischen Referenzwerken folgen drei allgemeine Schutzmechanismen, die direkt in der Pipeline (`pipeline/bayes_3h.py`, `cli.py analyze`) implementiert sind:

1. **Vermeidung abhängiger Mehrfachzählung („more of the same“):**
   Nach **Fairfield & Charman (2022, Kap. 3.6.3, S. 111–116 & Kap. 3.7, S. 116)** müssen zusätzliche Hinweise derselben Erhebung oder Quelle bedingt auf bereits berücksichtigte Evidenz bewertet werden; pures „Zeugenzählen“ wird ausdrücklich abgelehnt (Kap. 7.2, S. 271). Neben dem Within-Study-Pooling ($\gamma$) stellt `--max-per-study N` daher eine deterministische **Pro-Studie-Deckelung** bereit, sodass umfangreiche Langberichte kleine Artikel nicht unverhältnismäßig dominieren.
2. **Prüfung der `dB`-Gewichte & Testtyp-Gleichgewichtung (`--robustness`):**
   Auf der logarithmischen `dB`-Skala (**Fairfield & Charman 2022, Kap. 4.2–4.3, S. 126–131, Abb. 4.3; Kap. 7.2.2–7.2.3, S. 271–281**) zählt allein das begründete Likelihood-Verhältnis $P(E \mid H_j, I)/P(E \mid H_k, I)$, nicht das Etikett `Smoking_Gun`. Die Robustheitsmatrix prüft deshalb standardmäßig:
   - **`equal_test_type`:** setzt alle Belege auf den schwächsten konfigurierten Testtyp (z. B. `Hoop`), um systematische `Smoking_Gun`-Inflation durch LLMs auszuschalten;
   - **`capped_per_study` & `capped_equal_test_type`:** kombiniert Pro-Studie-Deckelung und Testtyp-Gleichgewichtung;
   - **`one_vote_per_study` & `by_phase_pooled`:** liefern eine gleichgewichtete `1`-Stimme-pro-Studie-Mehrheitsbilanz sowie einen Parsing-Konsistenz-Check je `(case_unit, source_id, phase)` (**Fairfield & Charman 2022, Kap. 4.4, S. 137**).
   Zusätzlich prüft `validate-config` (`pipeline/config_loader.py`) automatisch auf starke `dB`-Asymmetrien (`> 5×`) zwischen Hypothesenpaaren sowie auf fehlende Komplexitäts-Abschläge bei kombinierten/Interaktionshypothesen (**Fairfield & Charman 2022, Kap. 4.5.4, S. 155 ff.**). Über `analyze --compare-config <alt.json>` lassen sich zwei begründete Likelihood-Matrizen direkt vergleichen (`stable_across_configs`).
   Mit dem optionalen Config-Feld `iteration_stage` (`"preregistered"` vs. `"exploratory_revision"`) wird zudem transparent ausgewiesen, ob ein Modellraum *a priori* festgelegt oder iterativ weiterentwickelt wurde (**Fairfield & Charman 2022, Kap. 10.4, S. 482–487**).
3. **Messfehler, Berichterstattungs-Bias & Modellstruktur:**
   **Humphreys & Jacobs (2023, Kap. 9.4.2, S. 249)** zeigen, dass ungleichmäßige Datenerfassung zu Verzerrungen führt, wenn beobachtete Daten naiv als fehlerfrei gelten. Der Befehl `cli.py audit-corpus` (`pipeline/audit.py`) prüft deshalb automatisch auf Phasenschiefe (`> 80 %`), Einzelquellen-Konzentration (`> 40 %`), `Smoking_Gun`-Inflation (`> 1,5×`), quellenübergreifende Zitat-Dubletten, Sprach-Richtungs-Confounding sowie **absoluten Model-Fit (`model_fit_check`, Warnung bei `> 40 %` ambivalent/gegenläufig, vgl. Humphreys & Jacobs 2023, Kap. 16, PDF S. 389)**. Für dokumentierte Abwesenheitstests (*evidence of absence*, **Fairfield & Charman 2022, S. 108**) erzeugt `cli.py coverage-template` ein vorbefülltes Manifest-Gerüst (`complete: false` als Sicherheitsriegel). Zudem betonen **Humphreys & Jacobs (2023)**, dass bereits das Weglassen einer Kausalkante eine starke Annahme darstellt (ebd., Kap. 2 / PDF S. 57) und Sensitivitätsanalysen genau jene Modellannahmen offenlegen, die ein Ergebnis tragen (Kap. 17, S. 399). Dies begründet die optionale Moderator-/Mediator-Prüfung über `control_nodes` und `outcome_nodes` (`compute_control_node_diagnostics`).

### 2H-Bayes-Faktor, 3H-Interaktionskorridor & exakte SymPy-Verifikation

Ein häufiges Interpretationsmissverständnis entsteht beim Vergleich eines **paarweisen 2H-Bayes-Faktors** ($\log_{10}(\text{BF}_{12}) = \log_{10}\frac{P(E \mid H_1)}{P(E \mid H_2)}$; vgl. Jeffreys 1961; Kass & Raftery 1995) mit einem **3H-Interaktionsmodell** (`H1_rein`, `H2_rein`, `H1xH2_interaktion`):
- Der 2H-Bayes-Faktor misst ausschließlich die relative Evidenzstärke zwischen den beiden Reintypen.
- Ob im 3H-Modell die Interaktionshypothese gewinnt, hängt analytisch empfindlich von der gewählten Interaktions-Likelihood $p^* = P(E \mid H_1 \times H_2)$ ab — der entstehende **Interaktionskorridor** ist bei festen Daten unabhängig vom Konservativitätsfaktor $\alpha$ ($\partial p^*/\partial \alpha = 0$).
- Um numerische Rundungs- und Portierungsfehler zwischen Python und R auszuschließen, prüft **`pipeline/sympy_verify.py`** alle Posteriors und Schwellenwerte in **50-stelliger exakter Rationalarithmetik** (SymPy, Meurer et al. 2017) nach. Ergänzend quantifiziert `r_analysis/bayes_3h.R` die Quellen-Sensitivität über **Monte-Carlo-Bayes** (Standard bis `10.000` Ziehungen) und **Leave-One-Study-Out (LOSO)**.

### H3 und die Wahl zwischen Bayes- und deskriptiver Auswertung

Eine Theorie kann begründen, warum ein beobachteter Prozessbeleg unter einer Hypothese erwartbarer ist als unter einer Alternative. Sie liefert dadurch eine **Rangordnung bzw. qualitative Begründung von Likelihood-Verhältnissen**, aber normalerweise keine empirisch kalibrierten Zahlenwerte wie `0.4` oder `0.8`. Konkrete Werte bleiben explizite, zu rechtfertigende Setzungen; sie dürfen nicht so gewählt werden, dass ein erwünschter Posterior entsteht. Wo keine begründete Likelihood-Matrix oder belastbare Kalibrierung vorliegt, ist eine deskriptive Evidenzbilanz methodisch ehrlicher.

H3 (staatliche Repression/reaktive Mobilisierung) kann gleichzeitig mit H1 oder H2 wirken und ist daher nicht automatisch eine vierte, gegenseitig ausschließende Erklärung neben `H1_rein`, `H2_rein` und `H1xH2_interaktion`. Ein gemeinsamer Bayesianischer Vergleich muss zuerst seinen Modellraum definieren: Bei drei binären Mechanismen wären beispielsweise die acht Kombinationen (einschließlich eines Null-/Restmodells) mögliche Modellzustände. Für jeden Zustand müssen Prior und `P(E | Modellzustand)` für jede Evidenzart theoretisch begründet werden. Sind solche Zustände oder Wahrscheinlichkeiten nicht vertretbar, H3 separat mit zeitlicher Sequenz, Akteursbezug, Gegenbelegen und Evidenzdichte berichten; H3-Belege neutral in ein anderes Modell einzuschleusen ist keine H3-Prüfung.

Die Config `sahel_h3_supplement.json` nutzt deshalb `analysis_mode: "descriptive"`: Belege werden als `stuetzt_H3`, `spricht_gegen_H3` oder ambivalent erfasst und nach Fall/Phase/Testtyp gezählt; die CLI verweigert für diese Config Bayesianische Posterioren. Für andere Projekte bleibt das Verfahren generisch: Jede Config kann explizite Modellzustände und begründete Likelihoods bereitstellen oder unabhängig davon deskriptiv auswerten.

---

## 2. Schutz gegen LLM-Fehlerquellen & Confirmation Bias

LLMs dürfen in dieser Pipeline **keine** ungeprüften Endergebnisse erzeugen:

- **Deterministische Schema-Härtung:** `build_json_schema_from_config()` injiziert alle erlaubten `case_unit`-, `phase`-, Knoten-, `test_type`- und `mechanism_direction`-Werte dynamisch als JSON-`enum` sowie projektspezifische `rule_flags`. `ProcessEvidence.validate_against_config()` verwirft zudem unzulässige Kausalkanten, fehlende Abgrenzungsflags und logische Widersprüche über generische `edge_direction_rules` (für beliebig viele Hypothesen und deren theoretische Verschränkungen direkt zu Projektbeginn). Mit `extract --edge SRC->DST` lassen sich bei Bedarf auch einzelne Kanten oder spätere Hypothesen-Supplements gezielt nachziehen, ohne das gesamte Modell neu zu extrahieren.
- **Zitat-Verifikation & Sekundärzitat-Warnung (`pipeline/qa_checks.py`):** Jedes extrahierte Zitat wird gegen den Quelltext auf Token-Überlappung geprüft (`quote_threshold`) und auf Sekundärzitat-Marker gescannt, damit Literaturüberblicke nicht still als Primärempirie gezählt werden.
- **Konservative Extraktionsleitplanken (`build_prompt_from_config()`):**
  - *Kontext- & Phasen-Fallbacks:* Einheiten/Phasen außerhalb `target_case_units` bzw. `target_phases` werden dynamisch als Fallback-Kategorien deklariert, um künstliches Hineinpressen zu verhindern.
  - *Empirie-Gebot & Granularität:* Reine Forschungsstand-Referate werden ausgeschlossen; Aufzählungen unterschiedlicher Kanten/Fälle bleiben erhalten, während rein wiederholende Sätze derselben Kante gebündelt werden.
- **Non-Reasoning-Einstellung (`thinking: false` / `enable_thinking: false`):** Für die Extraktion gegen strikte JSON-Schemas deaktiviert `pipeline/llm_client.py` (sofern vom Provider unterstützt) offene Reasoning-/Thinking-Ketten. Strukturierte Extraktion profitiert kaum von langem CoT-Text; deterministische Validatoren erzwingen Schema-, Kanten- und Flag-Regeln zuverlässiger, schneller und ohne unnötige Token-/Timeout-Last.
- **Protokollierter EN/FR/DE-Bibliographie-Cutoff (`pipeline/chunking.py`):** Literaturverzeichnisse (`References`, `Bibliographie`, `Literaturverzeichnis`, `Quellenverzeichnis`, inkl. Kursiv-/Fett-Markdown) werden ausschließlich ab der zweiten Dokumenthälfte abgetrennt, damit keine Eigenzitate aus fremden Quellentiteln fälschlich extrahiert werden; jeder Schnitt wird explizit als `bibliography_cutoff` in `.meta.json` und Review-MD protokolliert.
- **100-%-XAI-Begründungspflicht (`require_rationale=True`):** `pipeline/llm_client.py` vervollständigt fehlende oder Platzhalter-Begründungen (`ambiguity_note`) automatisch inline während der Extraktion (`missing_rationale_count` in `.meta.json`). Ältere Läufe lassen sich über `pipeline/backfill_rationales.py` provider-agnostisch nachfüllen, ohne Klassifikationen, Kanten, Testtypen oder Zitate zu verändern.
- **Human-in-the-Loop-Gatekeeper:** Alle LLM-Ausgaben tragen `verified_by_human = false`. `pipeline/clean.py` (`verify-rules`) belässt dieses Flag standardmäßig auf `false` (erst `--mark-verified` oder eine explizite Freigabe in `workbench` → `apply-workbench` setzt es auf `true`); `pipeline/bayes_3h.py` berücksichtigt ausschließlich Belege mit `verified_by_human = true`.

---

## 3. Multi-Coder-Reliabilität: Unitizing vs. Coding

Alle Extraktionen laufen mit `temperature = 0.0` (Reproduzierbarkeit / *Intra-Coder-Reliabilität*). Um echte **Inter-Coder-Reliabilität** abzubilden, werden mehrere unabhängige Modellfamilien als getrennte Coder eingesetzt (im Referenztest: `gemini-3.5-flash-lite`, `gemma-4-31b-it`, `minimaxai/minimax-m3.1-flash`).

In Anlehnung an die sozialwissenschaftliche Inhaltsanalyse unterscheidet die Pipeline zwei Ebenen:
1. **Unitizing Reliability (Segmentierung):** Unterschiedliche Modellgewichte führen zu verschiedenen Entscheidungsschwellen (Precision-vs.-Recall-Trade-off) und damit zu unterschiedlichen Rohmengen. Empirisch lassen sich zwei komplementäre **Coder-Klassen** unterscheiden:
   - **Klasse A (`High-Precision`, selektiv):** Modelle wie `Open AI OSS kreativ student` (`36`), `gemini-3.5-flash-lite` (`45`), `Qwen38.S` (`65`, `enable_thinking=false`) und `gemma-4-31b-it` (`75`) legen die Kausal-Whitelist sowie das Empirie-Gebot streng aus und minimieren *False Positives*.
   - **Klasse B (`High-Recall / Explorer`, feingranular):** Modelle wie `minimaxai/minimax-m3.1-flash` (`111`) und `inferenz-mistral-small-4-119b` (`232`) zerlegen Absätze tief und erfassen besonders viele Rand- sowie `ambivalent_oder_gegenbeleg`-Stellen (`53` bei Mistral Small 4), was *False Negatives* und Confirmation Bias entgegenwirkt.
2. **Coding Reliability (Klassifikation):** Auf gemeinsamen Kanten misst `pipeline/intercoder.py` die Kanten-Überlappung (Jaccard) sowie drei Richtungs-Kategorien. `direction_agreement` zählt nur identische Richtungs-Sets; `direction_partial_agreement` erfasst eine nicht-identische Teilüberschneidung und `direction_conflict_rate` vollständig disjunkte Richtungen. Die Kategorien beziehen sich jeweils auf gemeinsame Kanten und summieren sich bei mindestens einer gemeinsamen Kante zu 1. Frühere `direction_agreement`-Werte, die jede Teilüberschneidung als Übereinstimmung zählten, sind mit der strengeren Kennzahl nicht direkt vergleichbar.

### Heterogenes Coder-Ensemble & Reproduzierbarkeit im Hochschulkontext
Statt Modelle zufällig auszuwählen, kombiniert die Pipeline bewusst beide Klassen:
- **Standard-Ensemble (`2× Klasse A + 1× Klasse B` mit `--min-coders 2`):** Einzelmodell-Übercodierungen aus Klasse B (`1/3`) werden durch das Quorum automatisch ausgefiltert; sobald jedoch mindestens ein strenges Klasse-A-Modell dieselbe Stelle bestätigt (oder beide Klasse-A-Modelle allein), bleibt sie erhalten.
- **Minimal-Ensemble (`1× Klasse A + 1× Klasse B`):** Die `2/2`-Schnittmenge bildet die hoch-reliable Kern-Evidenz; der `1/2`-Überschuss von Klasse B dient im Review als gezielte Gegenbeleg- und Recall-Reserve.
- **Hochschul-Referenzprofil (`--provider kiconnect`):** Über **KI:connect NRW** (u. a. zugänglich im Kontext der FernUniversität in Hagen) lässt sich ein vollständiges `2× Klasse A + 1× Klasse B`-Ensemble (`Open AI OSS kreativ student` + `Qwen38.S` + `inferenz-mistral-small-4-119b`) auf **einem einheitlichen Hochschul-Endpoint** betreiben. Dies erhöht die **institutionelle Reproduzierbarkeit** und Datenschutzkonformität, da Fachkolleg:innen und Prüfer:innen derselben Hochschule grundsätzlich Zugang zu identischen Modellen haben; daneben lassen sich externe Provider (`gemini`, `nvidia`, `mistral`) beliebig kombinieren.

### Konsolidierung & Quorum-Filter (`pipeline/merge.py`)
Da verschiedene LLMs aus demselben Absatz oft unterschiedlich lange Zitatausschnitte wählen, kombiniert `merge` exakten/Fuzzy-Textvergleich (`SequenceMatcher`) mit **Token-Overlap** ($\ge 65\,\%$ der Wörter des kürzeren Zitats innerhalb derselben Quelle). Eingaben werden vor der deterministischen Clusterbildung kanonisch sortiert, sodass die Reihenfolge der Eingabedateien das Ergebnis nicht verändert:
- **`Konsens`:** Mehrere Modelle finden dieselbe Textstelle mit identischer Codierung (`case_unit`, `phase`, Kante, `test_type`, `mechanism_direction`).
- **`Konflikt` (`--conflict-policy all` vs. `majority`):** Mehrere Modelle finden dieselbe Textstelle, weichen aber in mindestens einem Codierfeld ab → automatische Ausweisung in der Sektion **`Zu klärende Kandidaten (Action Required)`** mit Angabe des exakten Konfliktfelds. Standardmäßig (`all`) bleiben alle Varianten im Output; mit `--conflict-policy majority` verdichtet `merge` jeden Konflikt-Cluster auf genau **1 kanonischen Mehrheitskandidaten** (`verified_by_human = false`, vollständiger Dissens im Review-Text protokolliert), damit weder Dubletten noch Einzel-Ausreißer das spätere Within-Study-Pooling verzerren.
- **Optionales Quorum (`--min-coders 2`):** Behält nur Textstellen, die von mindestens zwei unabhängigen Modellen identifiziert wurden, um Einzelmodell-Halluzinationen und Übercodierung systematisch auszufiltern. Mit `--spot-check-dropped N` wird zusätzlich eine reproduzierbare Zufallsstichprobe (Gegenbelege priorisiert, Seed `42`) der ausgefilterten `1/N`-Kandidaten als `*_dropped_spotcheck.md` ausgegeben, um das Recall-Risiko systematisch gegenprüfen zu können.

### Symmetrische Intercoder-Adjudikation (`blind-review` & `evaluate_blind_review.R`)

Ein zentraler Kritikpunkt an rein menschlichen Kodierungen ist der eigene Bestätigungs- und Kontext-Bias. Die Pipeline behandelt den Vergleich zwischen menschlicher Erstbewertung und LLM-Quorum deshalb **nicht** als Abgleich gegen einen „unfehlbaren Goldstandard“, sondern als **symmetrische Intercoder-Adjudikation**:
- **Zweistufiges HTML-Arbeitsblatt (`cli.py blind-review`):** Eine geschichtete Zufallsstichprobe (Standard `n = 30`) wird zunächst mit Kontext und direktem Quell-Link blind bewertet; die KI-Begründung ist zur Begrenzung von Automation Bias / Ankereffekten zunächst verdeckt.
- **Statistische Auswertung (`r_analysis/evaluate_blind_review.R`):** Berechnet neben der exakten Übereinstimmung **Gwet's `AC1`** (Gwet 2008, 2014; robust gegen Prävalenz-Paradoxon), **Krippendorff's `α`** (Krippendorff 2011), klassenspezifische Precision/Recall/F1-Werte, Einzelmodell-Übereinstimmungen sowie das gemeinsame Abweichungsmaß **`DF` (Double Fault, Mitchell 2026)**. Abweichungen werden einzeln am Originaltext adjudiziert, statt sie blind einer Seite als Fehler anzulasten.

### Explainable AI (XAI), Konflikt-/Ausschluss-Audit & menschliche Kuratierung (`workbench` / `apply-workbench`)

Um nicht nur positive Konsens-Belege, sondern jede Selektions- und Ausschlussentscheidung kritisierbar zu machen, verknüpft Stufe 2 fünf deterministische XAI-Mechanismen:
1. **Einzelmodell-Stimmen & Begründungen:** Jeder Beleg führt sämtliche beteiligten (und fehlenden) LLM-Stimmen samt eigener Begründung in getrennten Absätzen, sodass abweichende Minderheitsmeinungen sichtbar bleiben.
2. **Cluster-Match-Provenance (`pipeline/merge.py`):** Jedes geclusterte Zitat dokumentiert über `Match=Lex`, `Match=Embed(0.xx)` oder `Match=Hybrid(...)`, ob die Zusammenführung lexikalisch oder über Embedding-Ähnlichkeit zustande kam.
3. **Konflikt- & Patt-Transparenz (`quorum2_dropped_ties.{json,md}`):** Alle durch das symmetrische Option-A-Quorum verworfenen Pattfälle werden vollständig mit `tie_type`, konkurrierenden Paaren, Zitat, `Match`-Typ und allen Coder-Begründungen protokolliert (ergänzt durch `--spot-check-dropped`).
4. **False-Positive-Ausschlussprotokoll (`_removed_report.md`):** Jeder durch `verify-rules` ausgeschlossene Beleg wird in `removed_items` (`_verification_log.json`, inkl. exaktem `cos=`-Wert bei Echo-Dedup) und `_removed_report.md` ausgewiesen.
5. **Vollständige Kuratierung mit deterministischem Bayes-Gewicht & Diff-Audit (`pipeline/workbench.py`):** Vor Stufe 3 ermöglicht die HTML-Evidenz-Workbench das Durchsuchen, Filtern (u. a. nach Konzeptbaum, `Match`-Typ und Konsensstatus), Sortieren nach exaktem Bayes-Gewicht (`|dB|`, Studien-Decay $\alpha \cdot \gamma^r$) sowie die In-Place-Modifikation einzelner Belege. Jede menschliche Korrektur wird über `cli.py apply-workbench` gegen die Config validiert und als unveränderlicher `Vorher KI → Nachher Mensch`-Diff in `*_human_audit_log.json` archiviert.

### Dreistufige Embedding-Qualitätssicherung (`inferenz-qwen3-embedding-8b` / Ollama-Fallback)

Ergänzend zur lexikalischen Zitat- und Token-Prüfung nutzt die Pipeline provider-agnostische Embeddings (Standard: KI:connect `inferenz-qwen3-embedding-8b`, `4096d`, L2-normiert; optionales Zweitmodell `inferenz-e5-mistral-7b-instruct` für Modellfamilien-Checks; lokales Ollama `embeddinggemma-2:440m` als Offline-Alternative) an drei klar getrennten Stellen:
1. **Stufe 1 — Pre-Extraction (`cli.py dedup-docs`):** Read-only Dubletten- und Übersetzungsprüfung (inkl. FR↔EN) auf Dokumentebene vor der Extraktion.
2. **Stufe 2 — Merge & Bereinigung (`--embed-merge`, `--echo-dedup-threshold`):** Optionales Hybrid-Matching im Merge (rettet paraphrasiert identische Zitate zwischen verschiedenen Modellen) sowie optionale Cross-Study-Echo-/Zitierketten-Sensitivitätsprüfung in `verify-rules`.
3. **Stufe 3 — Post-Extraction (`cli.py cluster-check`):** Unüberwachter Cluster-Gegencheck ohne Codier-Labels (global und je Ziel-Einheit). **Wichtiger Befund für mehrsprachige Korpora:** Im rohen Embedding-Raum dominiert häufig die Dokumentsprache (**Sprach-Confounding**, z. B. FR↔EN-Trennung stärker als die Hypothesenrichtung). Deshalb wendet `cluster-check` standardmäßig unüberwachtes **Per-Language Mean-Centering** sowie eine **PCA-Dimensionsreduktion** (Standard: `10` Komponenten) vor `HDBSCAN` / Spherical k-Means an und protokolliert die verbleibende NMI-Korrelation zu Sprache, Quelle und Phase explizit.

---

## 4. Bekannte methodische Grenzen & Ansatzpunkte für Kritik

1. **Recall-Risiko durch Quorum-Filter:** Ein strenges `>= 2/3`-Quorum erhöht die Precision deutlich, kann aber seltene Einzelbelege (insbesondere vereinzelte Gegenbelege oder schwach belegte Alternativhypothesen) ausschließen. **Gegenmaßnahme:** Die herausgefilterten `1/N`-Kandidaten sollten im Review stichprobenartig auf Gegenbelege (`ambivalent`/`gegenbeleg`) und Absence-relevante Kanten geprüft werden.
2. **Konzeptionelle Setzung der Likelihoods:** Die Likelihood-Werte und $\gamma$ sind keine datengetrieben geschätzten Parameter, sondern theoretische Operationalisierungen. Alpha-/Prior-Sensitivität allein prüft keine alternative Likelihood-Theorie; der begründete Modellraum und alternative Likelihood-Matrizen müssen zusätzlich im Forschungsdesign dokumentiert und verglichen werden.
3. **Grenze reiner Text-Extraktion bei Mixed-Methods-Designs:** Quantitative Vorstufen-Indikatoren oder Ereignisdatensätze (z. B. ACLED) werden von der LLM-Textextraktion nicht automatisch eingelesen. In Mixed-Methods-Arbeiten müssen solche Belege explizit als eigene validierte JSON-Quelle dokumentiert und vor `analyze` eingespeist werden.
4. **Eingeschränkte Unabhängigkeit von LLMs:** Auch verschiedene LLM-Architekturen können ähnliche Trainingsbiases teilen; ein Modell-Konsens ersetzt daher **keine** fachwissenschaftliche Endkontrolle (`verified_by_human`).

---

## 5. Literatur (Methodische Grundlagen)

- **Beach, Derek, & Pedersen, Rasmus Brun (2013):** *Process-Tracing Methods: Foundations and Guidelines*. Ann Arbor: University of Michigan Press.
- **Fairfield, Tasha, & Charman, Andrew E. (2022):** *Social Inquiry and Bayesian Inference: Rethinking Qualitative Research*. Cambridge: Cambridge University Press (Strategies for Social Inquiry). ISBN 978-1-108-42164-5 / 978-1-108-43335-8, DOI: `10.1017/9781108377522`.
- **Gwet, Kilem L. (2008):** Computing inter-rater reliability and its variance in the presence of high agreement. *British Journal of Mathematical and Statistical Psychology*, 61(1), 29–48. DOI: `10.1348/000711006X126600`.
- **Gwet, Kilem L. (2014):** *Handbook of Inter-Rater Reliability* (4th ed.). Gaithersburg, MD: Advanced Analytics, LLC.
- **Humphreys, Macartan, & Jacobs, Alan M. (2023):** *Integrated Inferences: Causal Models for Qualitative and Mixed-Method Research*. Cambridge: Cambridge University Press (Strategies for Social Inquiry). ISBN 978-1-107-16962-3, DOI: `10.1017/9781316718636`.
- **Jeffreys, Harold (1961):** *Theory of Probability* (3rd ed.). Oxford: Clarendon Press.
- **Kass, Robert E., & Raftery, Adrian E. (1995):** Bayes Factors. *Journal of the American Statistical Association*, 90(430), 773–795. DOI: `10.1080/01621459.1995.10476572`.
- **Krippendorff, Klaus (2011):** Computing Krippendorff's Alpha-Reliability. *ScholarlyCommons*, University of Pennsylvania.
- **Meurer, Aaron, et al. (2017):** SymPy: symbolic computing in Python. *PeerJ Computer Science*, 3:e103. DOI: `10.7717/peerj-cs.103`.
- **Mitchell (2026):** Referenz für das gemeinsame Abweichungsmaß *Double Fault* (`DF`) im Rahmen der Blind-Review-Evaluation (`r_analysis/evaluate_blind_review.R`); vollständige bibliographische Angabe projektspezifisch in der begleitenden Hausarbeit dokumentieren.
