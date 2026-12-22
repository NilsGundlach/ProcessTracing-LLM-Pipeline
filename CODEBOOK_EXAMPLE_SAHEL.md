# Projekt-Codebuch: sahel_mv1_final (v2.0.0)

Dieses Dokument wurde automatisch aus der Projektkonfiguration auf Basis des [allgemeinen Pipeline-Codebuchs](CODEBOOK.md) erzeugt.

## Forschungsfrage & Hypothesenkontext

Untersucht Mali und Niger (2012-2020): Stützen empirische Prozessbelege H1 (endogenes neopatrimoniales Defizit -> Legitimitätserosion -> Elitenspaltung -> Governance-Substitution [Schutz, Schlichtung, Zakat] -> Gewaltkonkurrenz) oder H2 (exogener Spillover aus Nachbarstaaten)? Richte 'phase' strikt nach dem beschriebenen historischen Ereigniszeitraum.

---

## Teil A: Angewandte Pipeline-Regeln

Es gelten die allgemeinen, themenunabhängigen Regeln aus [`CODEBOOK.md`](CODEBOOK.md) (Teil A).

---

## Teil B: Quellen- und ID-Register

| `source_id` | Quelldatei | Bibliographische Kurzangabe | Vollbeleg | Chunks | Primärer Fallfokus |
| :--- | :--- | :--- | :--- | :---: | :--- |
| **`TSCH23`** | `TSCH23_Tschoerner_2023_Tillaberi.md` | Tschörner (2023) | Tschörner, L. (2023): Jihadism as a Driver of Local Conflicts: Examining Non-State Violent Orders in Tillabéri, Niger. Megatrends Afrika Working Paper 06, July 2023, Berlin (SWP). | 8 | Tillaberi |
| **`POLL21`** | `POLL21_Pollichieni_2021_JNIM_Mali.md` | Pollichieni (2021) | Pollichieni, L. (2021): A case of violent corruption: JNIM’s insurgency in Mali (2017–2019). In: Small Wars & Insurgencies, 32(7), S. 1092–1116, DOI: 10.1080/09592318.2021.1902630. | 10 | Zentralmali / Kontext |
| **`BENJ19`** | `BENJ19_Benjaminsen_Ba_2019_Pastoralists_Mali.md` | Benjaminsen & Ba (2019) | Benjaminsen, T. A., & Ba, B. (2019): Why do pastoralists in Mali join jihadist groups? A political ecological explanation. In: The Journal of Peasant Studies, 46(1), S. 1–20, DOI: 10.1080/03066150.2018.1474457. | 9 | Zentralmali |
| **`IOCC24`** | `IOCC24_Iocchi_Baldaro_2024_Northern_Mali_Niger.md` | Iocchi & Baldaro (2024) | Iocchi, A., & Baldaro, E. (2024): Informality and insecurity in the Sahel: unravelling the hybrid political orders of Northern Mali and Northern Niger. In: Third World Quarterly, 45(17–18), S. 2430–2447, DOI: 10.1080/01436597.2024.2341917. | 7 | Zentralmali / Kontext |

---

## Teil C: Projektspezifische Operationalisierung

### 1. Untersuchungseinheiten & Zeitphasen
- **`target_case_units`:** `Zentralmali`, `Tillaberi`, `Diffa`
- **Fallback-Einheiten:** `Andere_Region_Kontext`
- **`target_phases`:** `2012-2016`, `2017-2020`
- **Fallback-Phasen:** `Vorzeitraum_vor_2012`, `Nachzeitraum_ab_2021`

### 2. Prozessknoten & Kausal-Whitelist (`allowed_edges`)
- **Prozessknoten:** `1_Selektive_Allokation`, `2_Legitimitaetserosion`, `3_Elitenkooptation_Spaltung`, `4_Governance_Substitution`, `5_Territoriale_Gewaltkonkurrenz`, `H2_Exogener_Spillover`, `H3_Staatliche_Repression`

1. `1_Selektive_Allokation -> 2_Legitimitaetserosion` *(Hoop-Kante)*
2. `2_Legitimitaetserosion -> 3_Elitenkooptation_Spaltung`
3. `3_Elitenkooptation_Spaltung -> 4_Governance_Substitution` *(Smoking-Gun-Kante, erfordert `governance_not_violence=true`)*
4. `4_Governance_Substitution -> 5_Territoriale_Gewaltkonkurrenz` *(erfordert `governance_not_violence=true`)*
5. `H2_Exogener_Spillover -> 3_Elitenkooptation_Spaltung` *(verboten mit `stuetzt_H1`)*
6. `H2_Exogener_Spillover -> 4_Governance_Substitution` *(erfordert `governance_not_violence=true`, verboten mit `stuetzt_H1`)*
7. `H2_Exogener_Spillover -> 5_Territoriale_Gewaltkonkurrenz` *(verboten mit `stuetzt_H1`)*
8. `H3_Staatliche_Repression -> 5_Territoriale_Gewaltkonkurrenz`

### 3. Abgrenzungsregeln
Codiere 4_Governance_Substitution nur bei Schutz, Schlichtung oder Zakat-Abgaben (rule_flag_checked=true), niemals bei reinen Kampfhandlungen. In diesem H1/H2-Modell werden H3-Belege nur neutral als ambivalent_oder_gegenbeleg geführt; das ist keine Feststellung gegen H1. Für eine eigenständige H3-Codierung die Config sahel_h3_supplement.json im deskriptiven Modus verwenden.

**Knoten-Definitionen (`node_definitions`):**
- `H2_Exogener_Spillover`: Einschluss: Grenzüberschreitende Diffusion bewaffneter Gruppen, Kämpfer, Waffen oder Finanzströme aus Nachbarstaaten (z. B. Libyen, Burkina Faso, Nigeria, Tschadsee, oder Mali -> Niger). | Ausschluss: Keine rein innerstaatliche Verlagerung innerhalb desselben Landes (z. B. Nordmali -> Zentralmali) und keine rein lokalen interkommunalen Vergeltungsschläge ohne Auslandsbezug.
- `H3_Staatliche_Repression`: Einschluss: Willkürliche Verhaftungen, extralegale Übergriffe, Ausnahmezustand oder Gewalt durch staatliche Sicherheitskräfte (FAMa/FDS) sowie verbündete Selbstverteidigungsmilizen (z. B. Dozos/Dan Nan Ambassagou). | Ausschluss: Nicht als 4_Governance_Substitution durch Aufständische codieren.

**Deterministische Ausschlussregeln (`verify-rules` / `regex_exclusion_rules`):**
- `inner_mali_as_h2` (Scope: `case_unit=Zentralmali`, `source_node=H2_Exogener_Spillover`): Ausschluss über `match_regex` (mit `unless_regex`-Ausnahme); exakte Muster in der Projekt-Config.

### 4. Bayesianische Parameter (`gamma_within_study = 0.5`)
- **Prior:** `H1_rein`=0.333, `H2_rein`=0.333, `H1xH2_interaktion`=0.333

| Evidenztyp \| Richtung | `H1_rein` | `H2_rein` | `H1xH2_interaktion` |
| :--- | :---: | :---: | :---: |
| `Hoop|stuetzt_H1` | `0.70` | `0.30` | `0.55` |
| `Hoop|stuetzt_H2` | `0.30` | `0.70` | `0.55` |
| `Smoking_Gun|stuetzt_H1` | `0.80` | `0.20` | `0.60` |
| `Smoking_Gun|stuetzt_H2` | `0.20` | `0.80` | `0.60` |
| `Smoking_Gun|ambivalent_oder_gegenbeleg` | `0.40` | `0.40` | `0.40` |
| `Hoop|ambivalent_oder_gegenbeleg` | `0.45` | `0.45` | `0.45` |

**Absence-of-Evidence-Regeln:**
- `missing_governance_substitution`: `H1_rein`=0.20, `H2_rein`=0.85, `H1xH2_interaktion`=0.30
- `missing_h2_spillover`: `H1_rein`=0.85, `H2_rein`=0.20, `H1xH2_interaktion`=0.30
