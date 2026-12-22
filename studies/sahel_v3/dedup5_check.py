"""sahel_v3_dedup5_check.py — Trockene, lesende Gegenrechnung ohne die 5
eindeutigen Doppel-Studien (6 doppelte source_ids, 137 Belege) in sahel_v3.
Nutzt exakte 50-stellige SymPy-Arithmetik (sympy_verify.exact_posterior_sympy).
Veraendert KEINE bestehenden quorum2_verified.json!
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
from pipeline.sympy_verify import exact_posterior_sympy, to_rat

DROP_SOURCE_IDS = {
    "01_peer_reviewed": {
        "CRAV18a_Craven-Matthews_C._et_Englebert_P_2018_--_A_Potemkin_state_in_the_Sahel_The_empirical_and",
        "SAND17_Sandor_2017_Insecurity_Trust_Mali",
        "RUPE19_Rupesinghe_Boas_2019_Central_Mali",
    },
    "02_policy_thinktank": {
        "ICG_16a_ICG_2016_--_Central_Mali_An_Uprising_in_the_Making_RW-1598656",
        "ICG_16b_ICG_2016_--_Mali_central_la_fabrique_d_une_insurrection_RW-1598661",
        "SIPR19b_SIPRI_2019_--_Impacts_des_groupes_arm_s_sur_les_populations_au_nord_et_au_centr_RW-3377848",
    },
    "03_humanitarian_primary": set(),
}


def _short(w: str) -> str:
    return w.replace("_interaktion", "").replace("_rein", "")


def main():
    repo = REPO_ROOT
    cfg_base = json.loads((repo / "config" / "sahel_study_symmetric.json").read_text(encoding="utf-8"))
    run_dir = repo / "runs" / "sahel_v3"
    out_dir = run_dir / "r_comparison"
    out_dir.mkdir(parents=True, exist_ok=True)

    alpha = to_rat("0.7")
    gamma = to_rat(cfg_base["bayesian"]["gamma_within_study"])
    hyps = list(cfg_base["bayesian"]["hypotheses"])
    h1, h2, hint = hyps[0], hyps[1], hyps[2]

    cfg_coin = json.loads(json.dumps(cfg_base))
    cfg_coin["bayesian"]["likelihoods"]["Hoop|stuetzt_H1"][hint] = "0.50"
    cfg_coin["bayesian"]["likelihoods"]["Hoop|stuetzt_H2"][hint] = "0.50"
    cfg_coin["bayesian"]["likelihoods"]["Smoking_Gun|stuetzt_H1"][hint] = "0.50"
    cfg_coin["bayesian"]["likelihoods"]["Smoking_Gun|stuetzt_H2"][hint] = "0.50"

    corpora = ["01_peer_reviewed", "02_policy_thinktank", "03_humanitarian_primary"]
    dropped_counts = {}
    rows = []

    for corp in corpora:
        raw_evs = json.loads((run_dir / corp / "quorum2_verified.json").read_text(encoding="utf-8"))["evidences"]
        drop_set = DROP_SOURCE_IDS[corp]
        clean_evs = [e for e in raw_evs if str(e.get("source_id", "")).strip() not in drop_set]
        dropped_counts[corp] = len(raw_evs) - len(clean_evs)

        for unit in cfg_base["target_case_units"]:
            # Vorher
            p3_b, l3_b, nev_b, nst_b = exact_posterior_sympy(cfg_base, raw_evs, unit, alpha, gamma)
            p3c_b, _, _, _ = exact_posterior_sympy(cfg_coin, raw_evs, unit, alpha, gamma)
            bf_b = float(((l3_b[h1] - l3_b[h2]) / sp.log(10).evalf(50)).evalf(10))
            w3_b = max(hyps, key=lambda h: float(p3_b[h]))
            w3c_b = max(hyps, key=lambda h: float(p3c_b[h]))
            h1_sh_b = sum(1 for e in raw_evs if e.get("case_unit") == unit and e.get("phase") in cfg_base["target_phases"] and e.get("mechanism_direction") == "stuetzt_H1")
            h2_sh_b = sum(1 for e in raw_evs if e.get("case_unit") == unit and e.get("phase") in cfg_base["target_phases"] and e.get("mechanism_direction") == "stuetzt_H2")
            pct_h1_b = h1_sh_b / max(h1_sh_b + h2_sh_b, 1) * 100.0

            # Nachher
            p3_a, l3_a, nev_a, nst_a = exact_posterior_sympy(cfg_base, clean_evs, unit, alpha, gamma)
            p3c_a, _, _, _ = exact_posterior_sympy(cfg_coin, clean_evs, unit, alpha, gamma)
            bf_a = float(((l3_a[h1] - l3_a[h2]) / sp.log(10).evalf(50)).evalf(10))
            w3_a = max(hyps, key=lambda h: float(p3_a[h]))
            w3c_a = max(hyps, key=lambda h: float(p3c_a[h]))
            h1_sh_a = sum(1 for e in clean_evs if e.get("case_unit") == unit and e.get("phase") in cfg_base["target_phases"] and e.get("mechanism_direction") == "stuetzt_H1")
            h2_sh_a = sum(1 for e in clean_evs if e.get("case_unit") == unit and e.get("phase") in cfg_base["target_phases"] and e.get("mechanism_direction") == "stuetzt_H2")
            pct_h1_a = h1_sh_a / max(h1_sh_a + h2_sh_a, 1) * 100.0

            rows.append({
                "corpus": corp, "unit": unit,
                "n_ev_before": nev_b, "n_ev_after": nev_a, "delta_n_ev": nev_a - nev_b,
                "n_st_before": nst_b, "n_st_after": nst_a,
                "h1_pct_before": round(pct_h1_b, 1), "h1_pct_after": round(pct_h1_a, 1),
                "bf2h_before": round(bf_b, 2), "bf2h_after": round(bf_a, 2),
                "dir_changed_2h": (bf_b >= 0) != (bf_a >= 0),
                "w3_before": f"{_short(w3_b)} ({float(p3_b[w3_b])*100:.1f}%)",
                "w3_after": f"{_short(w3_a)} ({float(p3_a[w3_a])*100:.1f}%)",
                "w3_changed": w3_b != w3_a,
                "w3_coin_before": f"{_short(w3c_b)} ({float(p3c_b[w3c_b])*100:.1f}%)",
                "w3_coin_after": f"{_short(w3c_a)} ({float(p3c_a[w3c_a])*100:.1f}%)",
                "w3_coin_changed": w3c_b != w3c_a,
            })

    total_dropped = sum(dropped_counts.values())
    csv_path = out_dir / "sahel_v3_dedup5_compare.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(rows)

    n_dir_chg = sum(1 for r in rows if r["dir_changed_2h"])
    n_w3_chg = sum(1 for r in rows if r["w3_changed"])
    n_w3c_chg = sum(1 for r in rows if r["w3_coin_changed"])

    md = [
        "# Trockene Gegenrechnung: `sahel_v3` ohne die 5 eindeutigen Doppel-Studien (SymPy, read-only)",
        "",
        "Es wurden **keine** bestehenden `quorum2_verified.json` verändert — die 6 doppelten `source_id`s wurden nur im Speicher ausgeblendet:",
        f"- **`01_peer_reviewed`:** `−{dropped_counts['01_peer_reviewed']}` Belege (`CRAV18a`, `SAND17`, `RUPE19` ausgeblendet; `CRAV18`, `SAND17a`, `RUPE19a` in `02` bleiben)",
        f"- **`02_policy_thinktank`:** `−{dropped_counts['02_policy_thinktank']}` Belege (`ICG_16a`, `ICG_16b` [FR], `SIPR19b` [FR] ausgeblendet; `ICG_16` [EN], `SIPR19c` [EN], `SIPR19a` bleiben)",
        f"- **`03_humanitarian_primary`:** `−{dropped_counts['03_humanitarian_primary']}` Belege",
        f"- **Gesamt ausgeblendet:** **`−{total_dropped}`** Belege",
        "",
        f"**Bilanz:** Richtungswechsel `2H (H1 ↔ H2)`: **`{n_dir_chg} / 9`** | Wechsel `3H (0.55/0.60)`: **`{n_w3_chg} / 9`** | Wechsel `3H (0.50/0.50)`: **`{n_w3c_chg} / 9`**.",
        "",
        "| Korpus | Region | `n_ev` (vor→nach) | Stud. | `H1 %` (vor→nach) | `2H log₁₀(BF)` | `3H` (`0.55/0.60`) vor → nach | `3H` (`0.50/0.50`) vor → nach |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        md.append(
            f"| `{r['corpus']}` | {r['unit']} | {r['n_ev_before']} → **{r['n_ev_after']}** (`{r['delta_n_ev']}`) | "
            f"{r['n_st_before']}→{r['n_st_after']} | {r['h1_pct_before']:.1f}→{r['h1_pct_after']:.1f}% | "
            f"`{r['bf2h_before']:+.2f}`→`{r['bf2h_after']:+.2f}` | "
            f"{r['w3_before']} → **{r['w3_after']}** | {r['w3_coin_before']} → **{r['w3_coin_after']}** |"
        )
    md.append("")
    md.append("CSV: `sahel_v3_dedup5_compare.csv`")
    md_path = out_dir / "VERGLEICH_DEDUP5_SAHEL_V3.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"OK: {md_path}")
    print(f"Dropped: {dropped_counts} | Total = {total_dropped}")
    print(f"Changes: 2H_dir={n_dir_chg}/9 | 3H_055={n_w3_chg}/9 | 3H_050={n_w3c_chg}/9")
    for r in rows:
        if r["delta_n_ev"] != 0 or r["w3_changed"] or r["w3_coin_changed"] or r["dir_changed_2h"]:
            print(f"  {r['corpus']} | {r['unit']}: n {r['n_ev_before']}->{r['n_ev_after']} | BF {r['bf2h_before']:+.2f}->{r['bf2h_after']:+.2f} | 3H {r['w3_before']}->{r['w3_after']} | coin {r['w3_coin_before']}->{r['w3_coin_after']}")


if __name__ == "__main__":
    main()
