# Methodik, Validität und Kritisierbarkeit der LLM-Process-Tracing-Pipeline

Dieses Dokument legt die methodischen Grundlagen, Designentscheidungen und expliziten Grenzen der `ProcessTracing_LLM_Pipeline` offen, damit Dritte (z. B. Gutachter:innen und Fachkolleg:innen) jeden Auswertungsschritt vom Rohtext bis zur Posteriori-Wahrscheinlichkeit nachvollziehen und gezielt kritisieren können.

---

## 1. Methodischer Rahmen: Bayesian Process Tracing

Die Auswertung folgt dem formalisierten **Bayesian Process Tracing** (vgl. Fairfield & Charman 2022) und trennt strikt zwischen **theoretischem Design** (`config/*.json`) und **generischer Auswertungslogik** (`pipeline/`):

1. **Kausale Mechanismus-Tests (`Hoop` vs. `Smoking_Gun`):**
   - **`Hoop`-Evidenz** bildet notwendige Struktur- oder Kontextbedingungen ab (hohe Likelihood unter $H_1$ und $H_2$, geringe Trennschärfe allein).
   - **`Smoking_Gun`-Evidenz** bildet trennscharfe Mechanismenbelege ab; bei Unklarheit weist der Prompt das Modell an, konservativ `Hoop` zu wählen.
2. **Within-Study-Pooling ($\gamma \in (0, 1]$):**
   Mehrere Belege aus derselben Quelle (`source_id`) innerhalb derselben Untersuchungseinheit, Phase und desselben Testtyps sind nicht stochastisch unabhängig. Zusätzliche Belege derselben Studie werden innerhalb dieser Gruppe exponentiell mit $\gamma$ diskontiert; für eine andere Phase oder einen anderen Testtyp beginnt die Gewichtung erneut bei 1. So werden unterschiedliche Zeitphasen und Evidenztests nicht gegenseitig abgewertet, während lange Artikel mit vielen ähnlichen Einzelbelegen die Posteriori-Wahrscheinlichkeiten nicht künstlich dominieren.
3. **Absence-of-Evidence-Updating:**
   Fehlen in einer Ziel-Einheit belegte Kernmechanismen (definiert über `bayesian.absence_rules`), aktualisiert die Pipeline die Hypothesen anhand expliziter Abwesenheits-Likelihoods.
4. **Sensitivitätsanalyse & Weight of Evidence (`--sensitivity`):**
   Da die in `config/*.json` gesetzten Likelihoods theoretisch-konzeptionelle Annahmen darstellen, berechnet `cli.py analyze --sensitivity` gemäß **Fairfield & Charman (2022, Kap. 4.2–4.3 & 7.2.3)** automatisch:
   - **Weight of Evidence ($\text{WoE}$ in Dezibel, $\text{dB}$):** Netto-Evidenzgewicht sowie Einzelbeitrag je Studie (`study_woe_db`), um sichtbar zu machen, wie stark jede Quelle zwischen Hypothesen diskriminiert.
   - **$\alpha$- & Prior-Sensitivitätsmatrix:** Prüfung über $\alpha \in \{1.0, 0.7, 0.5\}$ sowie unter skeptischen Priors ($60\,\%$ Gewicht auf jeweils eine Hypothese), inkl. Stabilitätsflag `top_hypothesis_stable`.
   - **Kausale Rechtfertigung (Humphreys & Jacobs 2023, Kap. 15–17):** Probative Werte folgen aus theoretischen Annahmen des Kausalmodells (*„no causes in, no causes out“*) und müssen daher im Untersuchungsdesign begründet und gegen Prior- sowie Likelihood-Variationen getestet werden.

---

## 2. Schutz gegen LLM-Fehlerquellen & Confirmation Bias

LLMs dürfen in dieser Pipeline **keine** ungeprüften Endergebnisse erzeugen:

- **Deterministische Schema-Härtung:** `build_json_schema_from_config()` injiziert alle erlaubten `case_unit`-, `phase`-, Knoten-, `test_type`- und `mechanism_direction`-Werte dynamisch als JSON-`enum` sowie projektspezifische `rule_flags`. `ProcessEvidence.validate_against_config()` verwirft zudem unzulässige Kausalkanten und fehlende Abgrenzungsflags (z. B. Schutz vor Vermischung theoretisch getrennter Konzepte).
- **Zitat-Verifikation & Sekundärzitat-Warnung (`pipeline/qa_checks.py`):** Jedes extrahierte Zitat wird gegen den Quelltext auf Token-Überlappung geprüft (`quote_threshold`) und auf Sekundärzitat-Marker gescannt, damit Literaturüberblicke nicht still als Primärempirie gezählt werden.
- **Konservative Extraktionsleitplanken (`build_prompt_from_config()`):**
  - *Kontext- & Phasen-Fallbacks:* Einheiten/Phasen außerhalb `target_case_units` bzw. `target_phases` werden dynamisch als Fallback-Kategorien deklariert, um künstliches Hineinpressen zu verhindern.
  - *Empirie-Gebot & Granularität:* Reine Forschungsstand-Referate werden ausgeschlossen; Aufzählungen unterschiedlicher Kanten/Fälle bleiben erhalten, während rein wiederholende Sätze derselben Kante gebündelt werden.
- **Human-in-the-Loop-Gatekeeper:** Alle LLM-Ausgaben tragen `verified_by_human = false`. `pipeline/bayes_3h.py` berücksichtigt ausschließlich Belege mit `verified_by_human = true`.

---

## 3. Multi-Coder-Reliabilität: Unitizing vs. Coding

Alle Extraktionen laufen mit `temperature = 0.0` (Reproduzierbarkeit / *Intra-Coder-Reliabilität*). Um echte **Inter-Coder-Reliabilität** abzubilden, werden mehrere unabhängige Modellfamilien als getrennte Coder eingesetzt (im Referenztest: `gemini-3.5-flash-lite`, `gemma-4-31b-it`, `minimaxai/minimax-m3.1-flash`).

In Anlehnung an die sozialwissenschaftliche Inhaltsanalyse unterscheidet die Pipeline zwei Ebenen:
1. **Unitizing Reliability (Segmentierung):** Unterschiedliche Modellgewichte führen zu verschiedenen Entscheidungsschwellen (Precision-vs.-Recall-Trade-off) und damit zu unterschiedlichen Rohmengen (im Sahel-Referenztest: `45` vs. `75` vs. `111` Kandidaten).
2. **Coding Reliability (Klassifikation):** Auf gemeinsamen Kanten misst `pipeline/intercoder.py` die Kanten-Überlappung (Jaccard) sowie drei Richtungs-Kategorien. `direction_agreement` zählt nur identische Richtungs-Sets; `direction_partial_agreement` erfasst eine nicht-identische Teilüberschneidung und `direction_conflict_rate` vollständig disjunkte Richtungen. Die Kategorien beziehen sich jeweils auf gemeinsame Kanten und summieren sich bei mindestens einer gemeinsamen Kante zu 1. Frühere `direction_agreement`-Werte, die jede Teilüberschneidung als Übereinstimmung zählten, sind mit der strengeren Kennzahl nicht direkt vergleichbar.

### Konsolidierung & Quorum-Filter (`pipeline/merge.py`)
Da verschiedene LLMs aus demselben Absatz oft unterschiedlich lange Zitatausschnitte wählen, kombiniert `merge` exakten/Fuzzy-Textvergleich (`SequenceMatcher`) mit **Token-Overlap** ($\ge 65\,\%$ der Wörter des kürzeren Zitats innerhalb derselben Quelle). Eingaben werden vor der deterministischen Clusterbildung kanonisch sortiert, sodass die Reihenfolge der Eingabedateien das Ergebnis nicht verändert:
- **`Konsens`:** Mehrere Modelle finden dieselbe Textstelle mit identischer Codierung (`case_unit`, `phase`, Kante, `test_type`, `mechanism_direction`).
- **`Konflikt`:** Mehrere Modelle finden dieselbe Textstelle, weichen aber in mindestens einem Codierfeld ab → automatische Ausweisung in der Sektion **`Zu klärende Kandidaten (Action Required)`** mit Angabe des exakten Konfliktfelds.
- **Optionales Quorum (`--min-coders 2`):** Behält nur Textstellen, die von mindestens zwei unabhängigen Modellen identifiziert wurden, um Einzelmodell-Halluzinationen und Übercodierung systematisch auszufiltern.

---

## 4. Bekannte methodische Grenzen & Ansatzpunkte für Kritik

1. **Recall-Risiko durch Quorum-Filter:** Ein strenges `>= 2/3`-Quorum erhöht die Precision deutlich, kann aber seltene Einzelbelege (insbesondere vereinzelte Gegenbelege oder schwach belegte Alternativhypothesen) ausschließen. **Gegenmaßnahme:** Die herausgefilterten `1/N`-Kandidaten sollten im Review stichprobenartig auf Gegenbelege (`ambivalent`/`gegenbeleg`) und Absence-relevante Kanten geprüft werden.
2. **Konzeptionelle Setzung der Likelihoods:** Die Likelihood-Werte und $\gamma$ sind keine datengetrieben geschätzten Parameter, sondern theoretische Operationalisierungen. Veränderungen an diesen Parametern können Posteriori-Verhältnisse verschieben und müssen per `--alpha` transparent dokumentiert werden.
3. **Grenze reiner Text-Extraktion bei Mixed-Methods-Designs:** Quantitative Vorstufen-Indikatoren oder Ereignisdatensätze (z. B. ACLED) werden von der LLM-Textextraktion nicht automatisch eingelesen. In Mixed-Methods-Arbeiten müssen solche Belege explizit als eigene validierte JSON-Quelle dokumentiert und vor `analyze` eingespeist werden.
4. **Eingeschränkte Unabhängigkeit von LLMs:** Auch verschiedene LLM-Architekturen können ähnliche Trainingsbiases teilen; ein Modell-Konsens ersetzt daher **keine** fachwissenschaftliche Endkontrolle (`verified_by_human`).

---

## 5. Literatur (Methodische Grundlagen)

- **Fairfield, Tasha, & Charman, Andrew E. (2022):** *Social Inquiry and Bayesian Inference: Rethinking Qualitative Research*. Cambridge: Cambridge University Press (Strategies for Social Inquiry). ISBN 978-1-108-42164-5 / 978-1-108-43335-8, DOI: `10.1017/9781108377522`.
- **Humphreys, Macartan, & Jacobs, Alan M. (2023):** *Integrated Inferences: Causal Models for Qualitative and Mixed-Method Research*. Cambridge: Cambridge University Press (Strategies for Social Inquiry). ISBN 978-1-107-16962-3, DOI: `10.1017/9781316718636`.
