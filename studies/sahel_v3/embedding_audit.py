"""embedding_audit.py — Themenunabhaengiges lokales Embedding-Audit (Ollama).

Vektorisiert alle extrahierten Belege (quorum2_verified.json) lokal ueber
Ollama (/api/embed, Standard: embeddinggemma-2:440m, mehrsprachig DE/EN/FR)
und fuehrt 4 Auswertungs-Audits durch (read-only, veraendert keine Laufdaten):
  1. Studienuebergreifende Dubletten & Echokammer-Check (FR<->EN & Paraphrasen)
  2. Label-Ausreisser-Fahndung (LOO-Zentroid & k-NN-Gegenrichtung + BR-Check)
  3. Semantische Korpus-Ueberlappung (Zentroide & Cross-Corpus Top-1-Nachbar)
  4. Kompakte Narrativ-Cluster (NumPy k-Means) mit H1/H2- und Studien-Dichte

Aufruf:
    python pipeline/embedding_audit.py ^
      --run-dir runs/sahel_v3 ^
      --out-dir runs/sahel_v3/r_comparison ^
      --model embeddinggemma-2:440m ^
      --batch-size 32
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import time
import urllib.request
from collections import Counter
from pathlib import Path

import numpy as np


def ollama_embed_batch(texts: list[str], model: str, url: str, keep_alive: str = "10m") -> np.ndarray:
    payload = json.dumps({
        "model": model,
        "input": texts,
        "keep_alive": keep_alive,
    }).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=payload,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    arr = np.asarray(data["embeddings"], dtype=np.float32)
    norms = np.linalg.norm(arr, axis=1, keepdims=True)
    norms = np.where(norms == 0, 1.0, norms)
    return arr / norms


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def lexical_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"\w+", a.lower()))
    tb = set(re.findall(r"\w+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def numpy_kmeans(X: np.ndarray, k: int = 12, seed: int = 42, iters: int = 30) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    # k-means++ init (cosine on L2-normalized vectors)
    idx = [int(rng.integers(0, n))]
    for _ in range(1, k):
        sims = X @ X[idx].T
        dist = np.clip(1.0 - sims.max(axis=1), 0.0, 2.0)
        probs = dist * dist
        s = probs.sum()
        if s == 0:
            idx.append(int(rng.integers(0, n)))
        else:
            idx.append(int(rng.choice(n, p=probs / s)))
    C = X[idx].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        sims = X @ C.T
        new_labels = np.argmax(sims, axis=1)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if mask.any():
                c = X[mask].mean(axis=0)
                nrm = np.linalg.norm(c)
                C[j] = c / (nrm if nrm > 0 else 1.0)
    return labels, C


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--model", default="embeddinggemma-2:440m")
    ap.add_argument("--url", default="http://localhost:11434/api/embed")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--dupe-thr", type=float, default=0.86)
    ap.add_argument("--cache", default="embeddings_sahel_v3.npz")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_path = out_dir / args.cache

    # 1. Alle Belege laden
    corpora = sorted([
        p.name for p in run_dir.iterdir()
        if p.is_dir() and (p / "quorum2_verified.json").exists()
    ])
    records = []
    for corp in corpora:
        evs = json.loads((run_dir / corp / "quorum2_verified.json").read_text(encoding="utf-8")).get("evidences", [])
        for ev in evs:
            q = norm_text(ev.get("evidence_quote", ""))
            if not q:
                continue
            records.append({
                "corpus": corp,
                "evidence_id": str(ev.get("evidence_id", "")),
                "source_id": str(ev.get("source_id", "")).strip() or str(ev.get("source_citation", "")).split(",", 1)[0].strip(),
                "citation": str(ev.get("source_citation", ""))[:100],
                "case_unit": str(ev.get("case_unit", "")),
                "phase": str(ev.get("phase", "")),
                "direction": str(ev.get("mechanism_direction", "")),
                "test_type": str(ev.get("test_type", "")),
                "source_node": str(ev.get("source_node", "")),
                "target_node": str(ev.get("target_node", "")),
                "quote": q,
            })
    n = len(records)
    print(f"Geladen: {n} Belege aus {len(corpora)} Korpi: {corpora}", flush=True)

    # 2. Embeddings berechnen oder aus Cache laden
    if cache_path.exists():
        z = np.load(cache_path, allow_pickle=True)
        if z["embeddings"].shape[0] == n and str(z["model"]) == args.model:
            E = z["embeddings"].astype(np.float32)
            print(f"Cache geladen: {cache_path} ({E.shape})", flush=True)
        else:
            E = None
    else:
        E = None

    if E is None:
        t0 = time.time()
        chunks = []
        bs = args.batch_size
        for start in range(0, n, bs):
            end = min(start + bs, n)
            texts = [records[i]["quote"] for i in range(start, end)]
            emb = ollama_embed_batch(texts, args.model, args.url)
            chunks.append(emb)
            if (start // bs) % 10 == 0 or end == n:
                elapsed = time.time() - t0
                rate = end / max(elapsed, 0.1)
                print(f"  Embedded {end}/{n} ({rate:.1f}/s, {elapsed:.1f}s)", flush=True)
        E = np.vstack(chunks).astype(np.float32)
        np.savez_compressed(cache_path, embeddings=E, model=args.model, ids=np.array([r["evidence_id"] for r in records]))
        print(f"Fertig in {time.time()-t0:.1f}s -> Cache: {cache_path} ({E.shape})", flush=True)

    # 3. Vollstaendige Cosine-Matrix
    S = E @ E.T
    np.fill_diagonal(S, -1.0)
    sids = np.array([r["source_id"] for r in records])
    corps = np.array([r["corpus"] for r in records])
    dirs = np.array([r["direction"] for r in records])
    units = np.array([r["case_unit"] for r in records])

    # --- Audit 1: Studienuebergreifende Dubletten / Paraphrasen / FR<->EN ---
    iu, ju = np.triu_indices(n, k=1)
    pair_sims = S[iu, ju]
    hi_mask = pair_sims >= args.dupe_thr
    hi_i, hi_j, hi_s = iu[hi_mask], ju[hi_mask], pair_sims[hi_mask]

    same_study = sids[hi_i] == sids[hi_j]
    cross_study_mask = ~same_study
    cs_i, cs_j, cs_s = hi_i[cross_study_mask], hi_j[cross_study_mask], hi_s[cross_study_mask]
    ord_cs = np.argsort(-cs_s)
    cs_i, cs_j, cs_s = cs_i[ord_cs], cs_j[ord_cs], cs_s[ord_cs]

    # Zähle einzigartige Belege mit mindestens einem Cross-Study-Zwilling
    def count_nodes_with_twin(thr: float) -> tuple[int, int, int]:
        m = cs_s >= thr
        pairs = int(m.sum())
        nodes = len(set(cs_i[m].tolist()) | set(cs_j[m].tolist()))
        cc = int((corps[cs_i[m]] != corps[cs_j[m]]).sum())
        return pairs, nodes, cc

    d_92 = count_nodes_with_twin(0.92)
    d_90 = count_nodes_with_twin(0.90)
    d_88 = count_nodes_with_twin(0.88)
    d_86 = count_nodes_with_twin(0.86)
    n_within_hi = int(same_study.sum())

    # Cross-study Paare speichern (inkl. lexikalischer Jaccard zur Trennung von Exakt vs. FR<->EN/Paraphrase!)
    dupe_rows = []
    for k_idx in range(min(len(cs_i), 400)):
        a, b = int(cs_i[k_idx]), int(cs_j[k_idx])
        ra, rb = records[a], records[b]
        jac = lexical_jaccard(ra["quote"], rb["quote"])
        dupe_rows.append({
            "cosine": round(float(cs_s[k_idx]), 4),
            "jaccard_lex": round(jac, 4),
            "typ": "Paraphrase/EN↔FR" if jac < 0.35 else "Nahezu-Wortlaut",
            "same_corpus": ra["corpus"] == rb["corpus"],
            "same_dir": ra["direction"] == rb["direction"],
            "corp_a": ra["corpus"], "id_a": ra["evidence_id"], "src_a": ra["source_id"],
            "unit_a": ra["case_unit"], "dir_a": ra["direction"],
            "corp_b": rb["corpus"], "id_b": rb["evidence_id"], "src_b": rb["source_id"],
            "unit_b": rb["case_unit"], "dir_b": rb["direction"],
            "quote_a": ra["quote"][:220], "quote_b": rb["quote"][:220],
        })
    dupe_csv = out_dir / "embedding_audit_cross_study_dupes.csv"
    with dupe_csv.open("w", encoding="utf-8-sig", newline="") as f:
        if dupe_rows:
            w = csv.DictWriter(f, fieldnames=list(dupe_rows[0].keys()), delimiter=";")
            w.writeheader()
            w.writerows(dupe_rows)

    # Anzahl "echter" Paraphrasen/Uebersetzungen (cosine >= 0.88 & jaccard < 0.35)
    n_xling = sum(1 for r in dupe_rows if r["cosine"] >= 0.88 and r["jaccard_lex"] < 0.35)
    # Top Quellpaare (wie oft tauchen zwei Studien gemeinsam auf?)
    src_pair_cnt = Counter()
    for a, b in zip(cs_i[cs_s >= 0.88], cs_j[cs_s >= 0.88]):
        key = tuple(sorted([f"{records[a]['source_id']}", f"{records[b]['source_id']}"]))
        src_pair_cnt[key] += 1

    # --- Audit 2: Label-Ausreisser (LOO-Zentroid + k-NN Gegenrichtung) ---
    m_h1 = dirs == "stuetzt_H1"
    m_h2 = dirs == "stuetzt_H2"
    sum_h1 = E[m_h1].sum(axis=0)
    cnt_h1 = int(m_h1.sum())
    sum_h2 = E[m_h2].sum(axis=0)
    cnt_h2 = int(m_h2.sum())

    outlier_rows = []
    k_nn = 15
    for i in range(n):
        if dirs[i] not in ("stuetzt_H1", "stuetzt_H2"):
            continue
        # Leave-one-out Zentroiden
        c1 = (sum_h1 - E[i]) / (cnt_h1 - 1) if dirs[i] == "stuetzt_H1" else sum_h1 / cnt_h1
        c2 = (sum_h2 - E[i]) / (cnt_h2 - 1) if dirs[i] == "stuetzt_H2" else sum_h2 / cnt_h2
        c1 = c1 / np.linalg.norm(c1)
        c2 = c2 / np.linalg.norm(c2)
        s1 = float(E[i] @ c1)
        s2 = float(E[i] @ c2)
        margin = (s1 - s2) if dirs[i] == "stuetzt_H1" else (s2 - s1)  # negativ = naeher an Gegenzentroid!

        # k-NN aus *anderen* Studien (verhindert Same-Study-Echo!)
        row_s = S[i].copy()
        row_s[sids == sids[i]] = -1.0
        # nur gerichtete Nachbarn
        valid_nn = (dirs == "stuetzt_H1") | (dirs == "stuetzt_H2")
        row_s[~valid_nn] = -1.0
        top_idx = np.argpartition(-row_s, k_nn)[:k_nn]
        opp_share = float((dirs[top_idx] != dirs[i]).mean())
        r = records[i]
        outlier_rows.append({
            "evidence_id": r["evidence_id"],
            "corpus": r["corpus"],
            "source_id": r["source_id"],
            "case_unit": r["case_unit"],
            "phase": r["phase"],
            "direction": r["direction"],
            "test_type": r["test_type"],
            "centroid_margin": round(margin, 4),
            "knn15_opp_share": round(opp_share, 4),
            "max_cross_sim": round(float(row_s.max()), 4),
            "quote": r["quote"][:240],
        })
    # Sortiere nach staerkster Abweichung (k-NN Gegenanteil desc, dann margin asc)
    outlier_rows.sort(key=lambda x: (-x["knn15_opp_share"], x["centroid_margin"]))
    out_csv = out_dir / "embedding_audit_outliers.csv"
    with out_csv.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(outlier_rows[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(outlier_rows)

    # Check ob Blind-Review-Faelle (insb. BR-15, BR-19, BR-28) oben landen!
    br_check = []
    br_csv = out_dir / "blind_review_ausgefuellt_v1_20261220.csv"
    if br_csv.exists():
        rank_map = {r["evidence_id"]: (idx + 1, r) for idx, r in enumerate(outlier_rows)}
        with br_csv.open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, delimiter=";"):
                eid = row["evidence_id"]
                if row["review_nr"] in ("BR-13", "BR-15", "BR-19", "BR-28", "BR-08", "BR-14", "BR-22") and eid in rank_map:
                    rk, o = rank_map[eid]
                    br_check.append((row["review_nr"], eid, rk, len(outlier_rows), o["direction"], o["knn15_opp_share"], o["centroid_margin"]))

    # --- Audit 3: Korpus-Ueberlappung ---
    corp_centroids = {}
    for c in corpora:
        v = E[corps == c].mean(axis=0)
        corp_centroids[c] = v / np.linalg.norm(v)
    corp_cross = []
    for i, c1 in enumerate(corpora):
        for c2 in corpora[i + 1:]:
            c_sim = float(corp_centroids[c1] @ corp_centroids[c2])
            # avg top-1 neighbor similarity from c1 -> c2
            m1, m2 = corps == c1, corps == c2
            sub_s = E[m1] @ E[m2].T
            t1_12 = float(sub_s.max(axis=1).mean())
            t1_21 = float(sub_s.max(axis=0).mean())
            corp_cross.append((c1, c2, c_sim, t1_12, t1_21))

    # --- Audit 4: 12 Narrativ-Cluster (NumPy k-Means) ---
    cl_k = 12
    cl_lbl, cl_C = numpy_kmeans(E, k=cl_k, seed=42)
    cluster_rows = []
    for j in range(cl_k):
        m = cl_lbl == j
        if not m.any():
            continue
        sub_idx = np.where(m)[0]
        # Repraesentativstes Zitat (naechster zum Cluster-Zentroid)
        rep_local = int(np.argmax(E[m] @ cl_C[j]))
        rep_rec = records[sub_idx[rep_local]]
        n_cl = int(m.sum())
        n_st = len(set(sids[m].tolist()))
        n_h1 = int((dirs[m] == "stuetzt_H1").sum())
        n_h2 = int((dirs[m] == "stuetzt_H2").sum())
        u_top = Counter(units[m].tolist()).most_common(1)[0]
        c_top = Counter(corps[m].tolist()).most_common(1)[0]
        cluster_rows.append((j, n_cl, n_st, n_h1, n_h2, f"{u_top[0]} ({u_top[1]})", f"{c_top[0][:2]} ({c_top[1]})", rep_rec["quote"][:130]))
    cluster_rows.sort(key=lambda x: -x[1])

    # --- Markdown-Bericht schreiben ---
    md = [
        f"# Lokales Embedding-Audit (`{run_dir.name}`, `{args.model}`, `dim = {E.shape[1]}`)",
        "",
        f"Read-only Qualitätsprüfung über alle **`{n}` extrahierten Belege** (`{len(set(sids.tolist()))}` Studien, `{len(corpora)}` Korpi). Keine Laufdaten verändert.",
        "",
        "## 1. Studienübergreifende Dubletten & Echokammer-Check",
        "",
        "Paarweise Cosine-Ähnlichkeit zwischen **verschiedenen Studien** (`same_study` ausgeschlossen; innerhalb derselben Studie liegen zusätzlich **`" + str(n_within_hi) + "`** Paare `≥ " + f"{args.dupe_thr:.2f}" + "`):",
        "",
        "| Schwelle (Cosine) | Cross-Study-Paare | Betroffene Belege | Anteil am Korpus | Davon korpusübergreifend |",
        "| :---: | :---: | :---: | :---: | :---: |",
        f"| `≥ 0.92` | **{d_92[0]}** | {d_92[1]} | {d_92[1]/n*100:.1f} % | {d_92[2]} |",
        f"| `≥ 0.90` | **{d_90[0]}** | {d_90[1]} | {d_90[1]/n*100:.1f} % | {d_90[2]} |",
        f"| `≥ 0.88` | **{d_88[0]}** | {d_88[1]} | {d_88[1]/n*100:.1f} % | {d_88[2]} |",
        f"| `≥ 0.86` | **{d_86[0]}** | {d_86[1]} | {d_86[1]/n*100:.1f} % | {d_86[2]} |",
        "",
        f"- **Echte Paraphrasen / FR↔EN-Übersetzungen in den Top-400 (`cosine ≥ 0.88` & lexik. `Jaccard < 0.35`):** **`{n_xling}`** Paare!",
        "- **Top-5 häufigste Studien-Paare (`cosine ≥ 0.88`):** " + (", ".join(f"`{a} ↔ {b}` ({cnt}×)" for (a, b), cnt in src_pair_cnt.most_common(5)) if src_pair_cnt else "keine"),
        "",
        "### Top-10 ähnlichste Cross-Study-Paare (Auswahl zur Sichtprüfung)",
        "",
        "| Cosine | Jaccard | Typ | Studie A (`Region / Dir`) | Studie B (`Region / Dir`) | Zitat A (Anfang) |",
        "| :---: | :---: | :--- | :--- | :--- | :--- |",
    ]
    for dr in dupe_rows[:10]:
        qa = dr["quote_a"].replace("|", "/")[:90]
        md.append(
            f"| `{dr['cosine']:.3f}` | `{dr['jaccard_lex']:.2f}` | {dr['typ']} | "
            f"`{dr['src_a']}` ({dr['unit_a'][:4]}/{dr['dir_a'].replace('stuetzt_','')[:3]}) | "
            f"`{dr['src_b']}` ({dr['unit_b'][:4]}/{dr['dir_b'].replace('stuetzt_','')[:3]}) | {qa}… |"
        )

    md += [
        "",
        "## 2. Label-Ausreißer-Fahndung (Cross-Study `k=15`-Nachbarn + LOO-Zentroid)",
        "",
        f"Geprüft wurden alle **`{len(outlier_rows)}`** gerichteten Belege (`H1` / `H2`; Nachbarn aus derselben Studie ausgeschlossen).",
        "",
        "### Wo landen unsere bekannten Blind-Review-Abweichungen im Ausreißer-Ranking?",
        "",
    ]
    if br_check:
        md += ["| Review-Nr | ID | Rang | Label | `k=15` Gegendir. | Zentroid-Margin |", "| :--- | :--- | :---: | :--- | :---: | :---: |"]
        for nr, eid, rk, tot, dr, opp, mg in sorted(br_check, key=lambda x: x[2]):
            md.append(f"| `{nr}` | `{eid}` | **`{rk}` / {tot}** | `{dr}` | `{opp*100:.0f} %` | `{mg:+.3f}` |")
    else:
        md.append("*(Keine Blind-Review-Abweichungen in den gerichteten Belegen.)*")

    md += [
        "",
        "### Top-12 stärkste semantische Label-Ausreißer (Kandidaten für gezieltes Review)",
        "",
        "| ID | Korpus / Studie | Region | Label | `k=15` Gegendir. | Margin | Zitat (Anfang) |",
        "| :--- | :--- | :--- | :--- | :---: | :---: | :--- |",
    ]
    for o in outlier_rows[:12]:
        qt = o["quote"].replace("|", "/")[:95]
        md.append(
            f"| `{o['evidence_id']}` | `{o['corpus'][:2]}` / `{o['source_id']}` | {o['case_unit']} | `{o['direction'].replace('stuetzt_','')}` | "
            f"**`{o['knn15_opp_share']*100:.0f} %`** | `{o['centroid_margin']:+.3f}` | {qt}… |"
        )

    md += [
        "",
        "## 3. Semantische Korpus-Überlappung (`01` vs. `02` vs. `03`)",
        "",
        "| Korpus A | Korpus B | Zentroid-Cosine | Ø Top-1 (A→B) | Ø Top-1 (B→A) |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    for c1, c2, csim, t12, t21 in corp_cross:
        md.append(f"| `{c1}` | `{c2}` | **`{csim:.3f}`** | `{t12:.3f}` | `{t21:.3f}` |")

    md += [
        "",
        "## 4. `12` semantische Narrativ-Cluster (NumPy `k-Means`)",
        "",
        "| # | Belege | Studien | `H1 / H2` | Hauptregion | Hauptkorpus | Repräsentatives Zitat (Anfang) |",
        "| :---: | :---: | :---: | :---: | :--- | :--- | :--- |",
    ]
    for j, n_cl, n_st, n_h1, n_h2, ut, ct, rq in cluster_rows:
        md.append(f"| `{j}` | {n_cl} | {n_st} | `{n_h1} / {n_h2}` | {ut} | {ct} | {rq.replace('|','/')}… |")

    md += [
        "",
        "## Dateien",
        f"- Cache (Vektoren `{E.shape}`): `{cache_path.name}`",
        f"- Cross-Study-Dubletten: `{dupe_csv.name}`",
        f"- Label-Ausreißer: `{out_csv.name}`",
    ]

    md_path = out_dir / "EMBEDDING_AUDIT_SAHEL_V3.md"
    md_path.write_text("\n".join(md), encoding="utf-8")
    print(f"\nOK: {md_path}")
    print(f"Cross-study >=0.92: {d_92} | >=0.90: {d_90} | >=0.88: {d_88} | >=0.86: {d_86} | xling_top400(>=0.88, jac<0.35)={n_xling}")
    print("Top src pairs (>=0.88):", src_pair_cnt.most_common(5))
    print("BR check:", br_check)


if __name__ == "__main__":
    main()
