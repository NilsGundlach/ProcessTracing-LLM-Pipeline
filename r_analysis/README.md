# Themenunabhängige R-Analyse-Schicht (`r_analysis/`)

Ausschließlich **domänenagnostische R-Auswertungs- und Visualisierungsskripte** (keine Python- oder Fallstudien-Skripte; Sahel-Spezifika liegen unter `studies/sahel_v3/`, der HTML-Blind-Review-Generator unter `pipeline/blind_review.py` bzw. `cli.py blind-review`).

## Dateien
- `bayes_3h.R`: Exakter Port von `pipeline/bayes_3h.py` (inkl. `(case_unit, source_id)`-Abkling-Pooling `γ`, Tie-Averaging, Robustheitsmatrix, Richtungsanteilen, **10.000× Monte-Carlo-Bayes** und **Leave-One-Study-Out [LOSO]**).
- `run_analysis.R`: Generischer CLI-Einstiegspunkt für beliebige Projekt-Configs:
  ```powershell
  Rscript r_analysis/run_analysis.R config/<projekt>.json runs/<run>/verified.json [out_dir] [alpha] [mc_draws]
  ```
- `intercoder_irr.R`: Wiederverwendbare `irrCAC`-Hilfsfunktionen (Gwet's `AC1`, Krippendorff's `α`, paarweise Agreement-Matrizen, Parsing der 3-Modell-Einzelstimmen aus `quorum2_verified.json`).
- `evaluate_blind_review.R`: Themenunabhängige R-Auswertung des ausgefüllten Blind-Reviews (`Exact`, Gwet's `AC1`, Krippendorff's `α`, klassenspezifische `Precision / Recall / F1`, Einzelmodell-Übereinstimmung, gemeinsames Abweichungsmaß `DF` nach Mitchell 2026, Abweichungsliste, Bericht & `ggplot2`/`cairo_pdf`-Grafik):
  ```powershell
  Rscript r_analysis/evaluate_blind_review.R [review.csv] [run_dir] [out_dir] [method_note]
  ```

## 3-Ordner-Architektur
1. **`pipeline/` + `cli.py`** — generisches Python: Einlesen, Chunking, `dedup-docs`, LLM-Extraktion, `merge [--embed-merge]`, `verify-rules`, `audit-corpus`, `cluster-check`, `blind-review`, `sympy_verify.py`.
2. **`r_analysis/`** — generisches R: `bayes_3h.R`, `run_analysis.R`, `intercoder_irr.R`, `evaluate_blind_review.R`.
3. **`studies/sahel_v3/`** — fallstudienspezifische Skripte (`run_sahel_v3_*.R`, `plot_sahel_v3_cluster_check.R`, `dedup5_check.py`, `cross_study_echo_check.py`, `embedding_audit.py`, `sympy_likelihood_check.py`).
4. **`run_study.py`** — reproduzierbarer End-to-End-Orchestrierer inkl. `run_manifest.json` (SHA-256).

## Benötigte CRAN-Pakete
- **Kernpakete (`r_analysis/`):** `jsonlite`, `stringi`, `dplyr`, `tidyr`, `readr`, `ggplot2`, `patchwork`, `scales`, `irrCAC`, `irr`
- **Optionale Pakete (nur für Fallstudien-Skripte in `studies/`):** `CausalQueries`, `dagitty`, `ggdag`
