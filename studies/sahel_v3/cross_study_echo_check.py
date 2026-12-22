"""cross_study_echo_check.py — Read-only Sensitivitaetspruefung fuer
Sekundaerzitate & semantische Cross-Study-Zitatuebernahmen (Echokammer-Test).

Laeuft auf den 2.419 Belegen von sahel_v3 + embeddings_sahel_v3.npz (Cache),
blendet zuerst die 5 bekannten Doppel-Studien (6 source_ids, -137 Belege) aus
und testet dann 4 strenge Varianten in exakter 50-stelliger SymPy-Arithmetik:
  - dedup5 (Basis): nur die 5 Doppel-Studien entfernt
  - echo_gamma_090: Cross-Study-Zwillinge (cos >= 0.90) auf gemeinsame Echo-ID gepoolt (gamma-Rabatt)
  - echo_dedup_090: pro Cross-Study-Echo-Cluster (cos >= 0.90) nur 1 Beleg gewertet (Worst Case)
  - echo_dedup_088: pro Cross-Study-Echo-Cluster (cos >= 0.88) nur 1 Beleg gewertet (sehr breiter Worst Case)
  - no_secondary_cites: dedup5 ohne Belege mit explizitem Sekundaerzitat-Muster

Veraendert KEINE bestehenden quorum2_verified.json oder Quelldateien!
"""
from __future__ import annotations

import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import sympy as sp

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pipeline.embeddings import l2_normalize
from dedup5_check import DROP_SOURCE_IDS
from pipeline.sympy_verify import exact_posterior_sympy, to_rat

SEC_CITE_RE = re.compile(
    r"(\baccording to\b|\bcited in\b|\bas reported by\b|\bquoted in\b|"
    r"\bselon\b|\bd['’]apr[eè]s\b|\bcité par\b|\bvoir\b|"
    r"\blaut\b|\bvgl\.\b|\bzitiert nach\b|"
    r"\([A-ZÄÖÜ][A-Za-zÀ-ÿ\-]+(?:\s+et\s+al\.?|\s+and\s+[A-Z][A-Za-z\-]+)?,?\s*(?:19|20)\d{2}[a-z]?\))",
    flags=re.IGNORECASE,
)


class UnionFind:
    def __init__(self, n: int):
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            if ra < rb:
                self.parent[rb] = ra
            else:
                self.parent[ra] = rb


def _short(w: str) -> str:
    return w.replace("_interaktion", "").replace("_rein", "")


def _is_secondary_cite(ev: dict) -> tuple[bool, str]:
    q = str(ev.get("evidence_quote") or "")
    note = str(ev.get("ambiguity_note") or "").lower()
    reasons = []
    if any(k in note for k in ("sekund", "zitiert", "secondary")):
        reasons.append("note_flag")
    m = SEC_CITE_RE.search(q)
    if m:
        reasons.append(f"text:{m.group(0)[:32]}")
    return (bool(reasons), "; ".join(reasons))


def _build_echo_components(records: list[dict], E: np.ndarray, threshold: float) -> tuple[list[int], list[dict]]:
    """Verbindet Belege aus *verschiedenen* Studien in derselben case_unit bei cosine >= threshold."""
    n = len(records)
    uf = UnionFind(n)
    sims = E @ E.T
    np.fill_diagonal(sims, -1.0)
    iu, ju = np.triu_indices(n, k=1)
    pair_sims = sims[iu, ju]
    mask = pair_sims >= threshold
    pairs_info = []

    idx_a, idx_b, sc_sel = iu[mask], ju[mask], pair_sims[mask]
    order = np.argsort(-sc_sel)
    for pos in order:
        a, b = int(idx_a[pos]), int(idx_b[pos])
        ra, rb = records[a], records[b]
        if ra["source_id"] == rb["source_id"]:
            continue
        if ra["case_unit"] != rb["case_unit"]:
            continue
        uf.union(a, b)
        pairs_info.append({
            "cosine": round(float(sc_sel[pos]), 4),
            "unit": ra["case_unit"],
            "corp_a": ra["corpus"], "src_a": ra["source_id"], "dir_a": ra["direction"], "id_a": ra["evidence_id"],
            "corp_b": rb["corpus"], "src_b": rb["source_id"], "dir_b": rb["direction"], "id_b": rb["evidence_id"],
            "quote_a": ra["quote"][:140], "quote_b": rb["quote"][:140],
        })
    roots = [uf.find(i) for i in range(n)]
    return roots, pairs_info


def _filter_one_per_echo_cluster(evs: list[dict], roots: list[int], cfg_liks: dict, hyps: list[str]) -> list[dict]:
    """Behaelt pro Echo-Cluster genau 1 Beleg (deterministisch: groesster log-Likelihood-Span, dann ID)."""
    groups: dict[int, list[dict]] = defaultdict(list)
    for ev, r in zip(evs, roots):
        groups[r].append(ev)
    out = []
    for r in sorted(groups.keys()):
        members = groups[r]
        if len(members) == 1:
            out.append(members[0])
            continue
        def _rank_key(e):
            lk = f"{e.get('test_type')}|{e.get('mechanism_direction')}"
            lm = cfg_liks.get(lk, {})
            vals = [float(lm.get(h, 0.5)) for h in hyps]
            import math
            sp_val = max(math.log(v) for v in vals) - min(math.log(v) for v in vals) if vals else 0.0
            return (-round(sp_val, 8), str(e.get("source_id", "")), str(e.get("evidence_id", "")))
        members.sort(key=_rank_key)
        out.append(members[0])
    return out


def _relabel_echo_source(evs: list[dict], roots: list[int]) -> list[dict]:
    """Ordnet Multi-Studien-Echo-Clustern eine gemeinsame source_id zu (gamma-Rabatt in Bayes)."""
    comp_sizes = Counter(roots)
    out = []
    for ev, r in zip(evs, roots):
        if comp_sizes[r] > 1:
            cp = dict(ev)
            cp["source_id"] = f"ECHO_{r:04d}"
            out.append(cp)
        else:
            out.append(ev)
    return out


def main():
    repo = REPO_ROOT
    cfg = json.loads((repo / "config" / "sahel_study_symmetric.json").read_text(encoding="utf-8"))
    run_dir = repo / "runs" / "sahel_v3"
    out_dir = run_dir / "r_comparison"
    cache_path = out_dir / "embeddings_sahel_v3.npz"

    alpha = to_rat("0.7")
    gamma = to_rat(cfg["bayesian"]["gamma_within_study"])
    hyps = list(cfg["bayesian"]["hypotheses"])
    h1, h2, _hint = hyps[0], hyps[1], hyps[2]
    corpora = ["01_peer_reviewed", "02_policy_thinktank", "03_humanitarian_primary"]

    # Cache laden (muss exakt zur Reihenfolge der 2.419 Belege passen)
    z = np.load(cache_path, allow_pickle=True)
    E_all = l2_normalize(z["embeddings"].astype(np.float32))
    cached_ids = z["ids"].astype(str)

    all_records = []
    pos = 0
    for corp in corpora:
        raw_evs = json.loads((run_dir / corp / "quorum2_verified.json").read_text(encoding="utf-8"))["evidences"]
        drop_set = DROP_SOURCE_IDS[corp]
        for ev in raw_evs:
            q = re.sub(r"\s+", " ", (ev.get("evidence_quote") or "").strip())
            if not q:
                continue
            eid = str(ev.get("evidence_id", ""))
            assert cached_ids[pos] == eid, f"Cache-ID-Mismatch an Position {pos}: {cached_ids[pos]} != {eid}"
            if str(ev.get("source_id", "")).strip() not in drop_set:
                is_sec, sec_why = _is_secondary_cite(ev)
                all_records.append({
                    "emb_idx": pos,
                    "corpus": corp,
                    "evidence_id": eid,
                    "source_id": str(ev.get("source_id", "")).strip(),
                    "case_unit": str(ev.get("case_unit", "")),
                    "direction": str(ev.get("mechanism_direction", "")),
                    "quote": q,
                    "is_sec": is_sec,
                    "sec_why": sec_why,
                    "ev": ev,
                })
            pos += 1
    assert pos == E_all.shape[0], f"Erwartet {E_all.shape[0]} Belege, erhalten {pos}"

    n_dedup5 = len(all_records)
    n_sec_total = sum(1 for r in all_records if r["is_sec"])
    sec_by_reason = Counter(
        ("note_flag" if "note_flag" in r["sec_why"] else "text_pattern")
        for r in all_records if r["is_sec"]
    )
    print(f"Nach Abzug 5 Doppel-Studien: n={n_dedup5} | Explizite Sekundaerzitate: {n_sec_total} ({dict(sec_by_reason)})")

    # Pro Korpus Echo-Cluster bauen (aber auch korpusübergreifend zählen!)
    E_sub = E_all[[r["emb_idx"] for r in all_records]]
    roots_090_global, pairs_090_global = _build_echo_components(all_records, E_sub, 0.90)
    roots_088_global, pairs_088_global = _build_echo_components(all_records, E_sub, 0.88)

    c090_multi = sum(1 for _r, cnt in Counter(roots_090_global).items() if cnt > 1)
    n090_in_multi = sum(cnt for cnt in Counter(roots_090_global).values() if cnt > 1)
    c088_multi = sum(1 for _r, cnt in Counter(roots_088_global).items() if cnt > 1)
    n088_in_multi = sum(cnt for cnt in Counter(roots_088_global).values() if cnt > 1)

    print(f"Global nach dedup5 | cos>=0.90: {len(pairs_090_global)} Paare, {c090_multi} Echo-Cluster ({n090_in_multi} Belege)")
    print(f"Global nach dedup5 | cos>=0.88: {len(pairs_088_global)} Paare, {c088_multi} Echo-Cluster ({n088_in_multi} Belege)")

    # Auswertung je Korpus x Region
    liks = cfg["bayesian"]["likelihoods"]
    comp_rows = []
    for corp in corpora:
        c_idx = [i for i, r in enumerate(all_records) if r["corpus"] == corp]
        c_recs = [all_records[i] for i in c_idx]
        c_evs = [r["ev"] for r in c_recs]
        c_E = E_sub[c_idx]
        c_roots_090, _ = _build_echo_components(c_recs, c_E, 0.90)
        c_roots_088, _ = _build_echo_components(c_recs, c_E, 0.88)

        variants = {
            "dedup5": c_evs,
            "echo_gamma_090": _relabel_echo_source(c_evs, c_roots_090),
            "echo_dedup_090": _filter_one_per_echo_cluster(c_evs, c_roots_090, liks, hyps),
            "echo_dedup_088": _filter_one_per_echo_cluster(c_evs, c_roots_088, liks, hyps),
            "no_secondary_cites": [r["ev"] for r in c_recs if not r["is_sec"]],
        }

        for unit in cfg["target_case_units"]:
            row = {"corpus": corp, "unit": unit}
            base_bf = None
            base_w3 = None
            for vname, v_evs in variants.items():
                p3, l3, nev, _nst = exact_posterior_sympy(cfg, v_evs, unit, alpha, gamma)
                bf = float(((l3[h1] - l3[h2]) / sp.log(10).evalf(50)).evalf(10))
                w3 = max(hyps, key=lambda h: float(p3[h]))
                wp = float(p3[w3]) * 100.0
                row[f"{vname}_n"] = nev
                row[f"{vname}_bf"] = round(bf, 2)
                row[f"{vname}_w3"] = f"{_short(w3)} ({wp:.1f}%)"
                row[f"{vname}_w2"] = "H1" if bf >= 0 else "H2"
                if vname == "dedup5":
                    base_bf = bf
                    base_w3 = w3
                else:
                    row[f"{vname}_flip2h"] = (bf >= 0) != (base_bf >= 0)
                    row[f"{vname}_flip3h"] = w3 != base_w3
            comp_rows.append(row)

    csv_path = out_dir / "sahel_v3_zitierketten_compare.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(comp_rows[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(comp_rows)

    def _cnt_flips(vname, kind):
        return sum(1 for r in comp_rows if r.get(f"{vname}_{kind}"))

    md = [
        "# Sensitivitätstest: Gegenseitige Zitationen & Cross-Study-Echokammern (`sahel_v3`, read-only)",
        "",
        "Basis: `sahel_v3` **nach** Abzug der `5` bekannten Doppel-Studien (`−137` Belege, verbleiben **`" + str(n_dedup5) + "`** Belege). Alle Rechnungen exakt 50-stellig mit `SymPy` (`alpha = 0,7`, `gamma = 0,5`). **Keine** Dateien in `quorum2_verified.json` verändert.",
        "",
        "## 1. Befund: Wie viele potenzielle Zitierketten / Echo-Übernahmen gibt es wirklich?",
        f"- **Explizite Sekundärzitat-Signale (`dedup5`):** **`{n_sec_total}` / `{n_dedup5}`** ({n_sec_total/n_dedup5*100:.1f} %; davon `{sec_by_reason.get('note_flag',0)}` per Review-Flag, `{sec_by_reason.get('text_pattern',0)}` per Textmuster wie *selon/according to/cited in/(Autor 201x)*).",
        f"- **Semantische Cross-Study-Echo-Cluster (`cos ≥ 0,90`, selbe Region, nach `dedup5`):** **`{len(pairs_090_global)}`** Paare in **`{c090_multi}`** Clustern (**`{n090_in_multi}`** Belege).",
        f"- **Breite Echo-Cluster (`cos ≥ 0,88`, selbe Region, nach `dedup5`):** **`{len(pairs_088_global)}`** Paare in **`{c088_multi}`** Clustern (**`{n088_in_multi}`** Belege).",
        "",
        "## 2. Auswirkung auf alle `9` Zellen (`2H log₁₀(BF₁₂)` & `3H 0,55/0,60`)",
        "",
        f"- **Richtungswechsel `2H (H₁ ↔ H₂)`:** `echo_gamma_090`: **`{_cnt_flips('echo_gamma_090','flip2h')}/9`** | `echo_dedup_090`: **`{_cnt_flips('echo_dedup_090','flip2h')}/9`** | `echo_dedup_088`: **`{_cnt_flips('echo_dedup_088','flip2h')}/9`** | `no_secondary_cites`: **`{_cnt_flips('no_secondary_cites','flip2h')}/9`**",
        f"- **Wechsel `3H (0,55/0,60)`:** `echo_gamma_090`: **`{_cnt_flips('echo_gamma_090','flip3h')}/9`** | `echo_dedup_090`: **`{_cnt_flips('echo_dedup_090','flip3h')}/9`** | `echo_dedup_088`: **`{_cnt_flips('echo_dedup_088','flip3h')}/9`** | `no_secondary_cites`: **`{_cnt_flips('no_secondary_cites','flip3h')}/9`**",
        "",
        "| Korpus | Region | `dedup5` (`n`, `BF`, `3H`) | `echo_gamma_090` (`BF`, `3H`) | `echo_dedup_090` (`n`, `BF`, `3H`) | `echo_dedup_088` (`n`, `BF`, `3H`) | `no_sec_cites` (`n`, `BF`, `3H`) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in comp_rows:
        md.append(
            f"| `{r['corpus'][:2]}` | {r['unit']} | `{r['dedup5_n']}` / `{r['dedup5_bf']:+.2f}` / {r['dedup5_w3']} | "
            f"`{r['echo_gamma_090_bf']:+.2f}` / {r['echo_gamma_090_w3']} | "
            f"`{r['echo_dedup_090_n']}` / `{r['echo_dedup_090_bf']:+.2f}` / {r['echo_dedup_090_w3']} | "
            f"`{r['echo_dedup_088_n']}` / `{r['echo_dedup_088_bf']:+.2f}` / {r['echo_dedup_088_w3']} | "
            f"`{r['no_secondary_cites_n']}` / `{r['no_secondary_cites_bf']:+.2f}` / {r['no_secondary_cites_w3']} |"
        )

    md += [
        "",
        "## 3. Top-15 stärkste *echte* Cross-Study-Zitatübernahmen (nach `dedup5`, `cos ≥ 0,90`)",
        "",
        "| Cosine | Region | Studie A (`Korpus / Dir`) | Studie B (`Korpus / Dir`) | Zitat A (Anfang) |",
        "| :---: | :--- | :--- | :--- | :--- |",
    ]
    for pinfo in pairs_090_global[:15]:
        md.append(
            f"| `{pinfo['cosine']:.3f}` | {pinfo['unit']} | "
            f"`{pinfo['src_a'][:26]}` ({pinfo['corp_a'][:2]}/{pinfo['dir_a'].replace('stuetzt_','')[:3]}) | "
            f"`{pinfo['src_b'][:26]}` ({pinfo['corp_b'][:2]}/{pinfo['dir_b'].replace('stuetzt_','')[:3]}) | "
            f"{pinfo['quote_a'].replace('|','/')[:85]}… |"
        )

    md_path = out_dir / "VERGLEICH_ZITIERKETTEN_SAHEL_V3.md"
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"OK: {md_path}")
    for vn in ("echo_gamma_090", "echo_dedup_090", "echo_dedup_088", "no_secondary_cites"):
        print(f"  {vn:20s}: flip2h={_cnt_flips(vn,'flip2h')}/9 | flip3h={_cnt_flips(vn,'flip3h')}/9")


if __name__ == "__main__":
    main()
