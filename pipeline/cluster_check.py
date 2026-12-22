"""cluster_check.py — Stufe 3: Themenunabhaengiger Unsupervised Cluster-Gegencheck.

Kombination C (Epistemik + Exploration) ohne Hypothesen-/Regions-Labels:
  - Deterministisches Spherical k-Means (reines NumPy) ueber ein k-Raster mit
    Cosine-Silhouette-Score und Seed-Stabilitaet (paarweiser ARI).
  - Optional dichtebasiertes HDBSCAN (via sklearn.cluster.HDBSCAN auf exakter
    Cosine-Distanzmatrix) inkl. expliziter Noise-Klasse (-1).
  - Global UND getrennt innerhalb jeder target_case_unit (schaltet Ortsnamen-
    Konfundierung aus).
  - Confounder-Audit (reines NumPy): NMI und Cramér's V von Cluster gegen
    Sprache, Fallregion, Korpus und Erklaerungsrichtung (inkl. Within-Unit).
  - Automatische Steckbriefe: mehrsprachige c-TF-IDF-Schluesselwoerter,
    3 Medoid-Zitate, Richtungsverteilung und Echokammer-Score (Top-2 / HHI).
  - Optionales Verworfen-Audit (--rejected-inputs): lesende Projektion
    ausgefilterter 1/3-Kandidaten gegen bereinigte Cluster-Zentroide.
  - Deterministische 2D-Projektion (SVD/PCA in reinem NumPy) fuer ggplot2.
"""
from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from pipeline.config_loader import PipelineConfig
from pipeline.embeddings import (
    DEFAULT_EMBED_PROVIDER,
    EmbedFn,
    detect_language_heuristic,
    embed_texts,
    l2_normalize,
    load_or_compute_embeddings,
    resolve_embed_settings,
)
from pipeline.helpers import is_non_directional
from pipeline.qa_checks import atomic_write_text, read_text_long

_TOKEN_RE = re.compile(r"[a-zàâçéèêëîïôûùüÿñæœäöß]{3,}", flags=re.IGNORECASE)

_STOPWORDS_ALL = {
    # EN
    "the", "and", "for", "with", "that", "from", "are", "was", "were", "has",
    "have", "had", "been", "not", "their", "this", "these", "those", "which",
    "into", "also", "more", "than", "after", "before", "when", "while", "such",
    "many", "most", "other", "over", "between", "against", "under", "about",
    "they", "them", "who", "its", "but", "both", "some", "can", "could", "would",
    "should", "may", "might", "only", "very", "because", "through", "during",
    "where", "since", "well", "own", "all", "any", "each", "even", "being",
    "become", "became", "often", "then", "there", "here", "one", "two", "three",
    # FR
    "les", "des", "une", "est", "sont", "dans", "pour", "par", "sur", "avec",
    "qui", "que", "plus", "aux", "ces", "cette", "ont", "été", "pas", "leur",
    "leurs", "mais", "entre", "contre", "après", "avant", "selon", "sans",
    "comme", "aussi", "tout", "tous", "toutes", "dont", "vers", "chez", "sous",
    "être", "avoir", "fait", "faire", "faites", "ainsi", "alors", "donc", "peut",
    "peuvent", "son", "ses", "nos", "vos", "elle", "elles", "ils", "nous", "vous",
    "car", "deux", "trois", "depuis", "pendant", "notamment", "parmi", "plusieurs",
    "certain", "certaine", "certains", "certaines", "autre", "autres", "même",
    # DE
    "der", "die", "das", "und", "den", "dem", "ein", "eine", "einer", "eines",
    "einem", "einen", "ist", "sind", "war", "waren", "für", "mit", "von", "auf",
    "aus", "bei", "nach", "über", "unter", "durch", "nicht", "auch", "als",
    "dass", "sich", "wird", "werden", "wurde", "wurden", "aber", "oder", "wie",
    "zum", "zur", "vom", "beim", "noch", "nur", "schon", "sehr", "mehr", "jedoch",
    "diese", "dieser", "dieses", "diesen", "sowie", "zwischen", "gegen", "während",
}


def _norm_str(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _canonical_source(ev: dict) -> str:
    sid = str(ev.get("source_id") or "").strip()
    if sid:
        return re.sub(r"\.(md|markdown|pdf|txt)$", "", sid, flags=re.IGNORECASE)
    cit = str(ev.get("source_citation") or "")
    return cit.split(",", 1)[0].strip() or str(ev.get("evidence_id") or "")


def _parse_labeled_inputs(specs: Sequence[str | Tuple[str, str | Path]]) -> list[Tuple[str, Path]]:
    out: list[Tuple[str, Path]] = []
    for spec in specs:
        if isinstance(spec, tuple):
            out.append((str(spec[0]), Path(spec[1])))
            continue
        s = str(spec)
        if "=" in s and not Path(s).exists():
            lbl, path = s.split("=", 1)
            out.append((lbl.strip(), Path(path.strip())))
        else:
            p = Path(s)
            lbl = p.parent.name if p.stem in {"quorum2_verified", "verified", "all_candidates"} else p.stem
            out.append((lbl, p))
    return out


# --- Reine NumPy-Metriken (NMI, Cramér's V, ARI, Silhouette, PCA) -------------

def _encode_labels(labels: Sequence) -> Tuple[np.ndarray, int]:
    uniq = {}
    out = np.empty(len(labels), dtype=np.int32)
    for i, val in enumerate(labels):
        if val not in uniq:
            uniq[val] = len(uniq)
        out[i] = uniq[val]
    return out, len(uniq)


def _contingency(a: np.ndarray, b: np.ndarray, na: int, nb: int) -> np.ndarray:
    mat = np.zeros((na, nb), dtype=np.float64)
    np.add.at(mat, (a, b), 1.0)
    return mat


def normalized_mutual_info_np(labels_a: Sequence, labels_b: Sequence) -> float:
    """Normalized Mutual Information (geometrisch / arithmetisch gemittelt, [0, 1])."""
    n = len(labels_a)
    if n <= 1:
        return 0.0
    a, na = _encode_labels(labels_a)
    b, nb = _encode_labels(labels_b)
    if na <= 1 or nb <= 1:
        return 0.0
    cm = _contingency(a, b, na, nb)
    pa = cm.sum(axis=1) / n
    pb = cm.sum(axis=0) / n
    pab = cm / n

    ha = -float(np.sum(pa[pa > 0] * np.log(pa[pa > 0])))
    hb = -float(np.sum(pb[pb > 0] * np.log(pb[pb > 0])))
    denom = 0.5 * (ha + hb)
    if denom <= 1e-12:
        return 0.0
    nz = pab > 0
    expected = (pa[:, None] * pb[None, :])[nz]
    mi = float(np.sum(pab[nz] * np.log(pab[nz] / expected)))
    return max(0.0, min(1.0, mi / denom))


def cramers_v_np(labels_a: Sequence, labels_b: Sequence) -> float:
    """Bias-unkorrigiertes Cramér's V in [0, 1]."""
    n = len(labels_a)
    if n <= 1:
        return 0.0
    a, na = _encode_labels(labels_a)
    b, nb = _encode_labels(labels_b)
    k = min(na, nb)
    if k <= 1:
        return 0.0
    cm = _contingency(a, b, na, nb)
    ra = cm.sum(axis=1, keepdims=True)
    cb = cm.sum(axis=0, keepdims=True)
    exp = (ra @ cb) / n
    mask = exp > 0
    chi2 = float(np.sum(((cm[mask] - exp[mask]) ** 2) / exp[mask]))
    return max(0.0, min(1.0, math.sqrt(chi2 / (n * (k - 1)))))


def adjusted_rand_index_np(labels_a: Sequence, labels_b: Sequence) -> float:
    """Adjusted Rand Index (reines NumPy, [-1, 1])."""
    n = len(labels_a)
    if n <= 1:
        return 1.0
    a, na = _encode_labels(labels_a)
    b, nb = _encode_labels(labels_b)
    if na == 1 and nb == 1:
        return 1.0
    cm = _contingency(a, b, na, nb)

    def _c2(x: np.ndarray) -> float:
        return float(np.sum(x * (x - 1.0) * 0.5))

    sum_comb_c = _c2(cm)
    sum_comb_a = _c2(cm.sum(axis=1))
    sum_comb_b = _c2(cm.sum(axis=0))
    total_comb = n * (n - 1.0) * 0.5
    if total_comb <= 0.0:
        return 0.0
    expected = (sum_comb_a * sum_comb_b) / total_comb
    max_idx = 0.5 * (sum_comb_a + sum_comb_b)
    denom = max_idx - expected
    if abs(denom) <= 1e-12:
        return 0.0
    return float((sum_comb_c - expected) / denom)


def cosine_silhouette_np(E: np.ndarray, labels: np.ndarray) -> float:
    """Mittlerer Cosine-Silhouette-Score (ignoriert Noise -1)."""
    valid = labels >= 0
    if int(valid.sum()) < 3:
        return float("nan")
    Ev = E[valid]
    lv = labels[valid]
    uniq = np.unique(lv)
    if len(uniq) < 2:
        return float("nan")

    D = np.clip(1.0 - (Ev @ Ev.T), 0.0, 2.0)
    n = Ev.shape[0]
    sil = np.zeros(n, dtype=np.float64)
    masks = {c: (lv == c) for c in uniq}
    counts = {c: int(m.sum()) for c, m in masks.items()}

    for c in uniq:
        idx_c = np.where(masks[c])[0]
        cnt_c = counts[c]
        if cnt_c <= 1:
            sil[idx_c] = 0.0
            continue
        # mittlere Distanz im eigenen Cluster (ohne Selbst-Distanz 0)
        a_vals = D[np.ix_(idx_c, idx_c)].sum(axis=1) / (cnt_c - 1)
        b_vals = np.full(cnt_c, np.inf, dtype=np.float64)
        for other in uniq:
            if other == c:
                continue
            d_other = D[np.ix_(idx_c, np.where(masks[other])[0])].mean(axis=1)
            b_vals = np.minimum(b_vals, d_other)
        denom = np.maximum(a_vals, b_vals)
        with np.errstate(divide="ignore", invalid="ignore"):
            sil[idx_c] = np.where(denom > 1e-12, (b_vals - a_vals) / denom, 0.0)
    return float(sil.mean())


def reduce_pca_np(E: np.ndarray, n_components: int) -> np.ndarray:
    """Deterministische SVD-PCA auf zentrierten Vektoren + L2-Renormalisierung."""
    n, d = E.shape
    if n == 0:
        return np.zeros((0, 0), dtype=np.float32)
    nc = max(1, min(int(n_components), n - 1, d))
    centered = E - E.mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:nc].T
    for col in range(nc):
        pivot = int(np.argmax(np.abs(coords[:, col])))
        if coords[pivot, col] < 0:
            coords[:, col] *= -1.0
    return l2_normalize(coords)


def center_by_language(E: np.ndarray, languages: Sequence[str], min_group: int = 5) -> np.ndarray:
    """Unueberwachtes Per-Language Mean-Centering (entfernt Sprach-Offset, ohne Ziel-Labels)."""
    out = np.asarray(E, dtype=np.float32).copy()
    langs_arr = np.asarray([str(x) for x in languages])
    for lg in np.unique(langs_arr):
        mask = langs_arr == lg
        if int(mask.sum()) >= min_group:
            out[mask] = l2_normalize(out[mask] - out[mask].mean(axis=0, keepdims=True))
    return out


def project_pca_2d(E: np.ndarray) -> np.ndarray:
    """Deterministische 2D-Projektion (SVD auf zentrierten Vektoren)."""
    n = E.shape[0]
    if n == 0:
        return np.zeros((0, 2), dtype=np.float32)
    if n == 1 or E.shape[1] < 2:
        return np.zeros((n, 2), dtype=np.float32)
    centered = E - E.mean(axis=0, keepdims=True)
    _u, _s, vt = np.linalg.svd(centered, full_matrices=False)
    coords = centered @ vt[:2].T
    # Deterministische Vorzeichen-Fixierung
    for col in range(min(2, coords.shape[1])):
        pivot = int(np.argmax(np.abs(coords[:, col])))
        if coords[pivot, col] < 0:
            coords[:, col] *= -1.0
    return coords.astype(np.float32)


# --- Clustering-Algorithmen ---------------------------------------------------

def spherical_kmeans(E: np.ndarray, k: int, seed: int = 42, iters: int = 40) -> Tuple[np.ndarray, np.ndarray]:
    """Spherical k-Means auf L2-normalisierten Embeddings (reines NumPy)."""
    rng = np.random.default_rng(seed)
    n = E.shape[0]
    if k < 1 or k > n:
        raise ValueError(f"Ungueltiges k={k} fuer n={n}.")

    # k-means++ Initialisierung auf Cosine-Distanz
    chosen = [int(rng.integers(0, n))]
    for _ in range(1, k):
        sims = E @ E[chosen].T
        dist = np.clip(1.0 - sims.max(axis=1), 0.0, 2.0)
        weights = dist * dist
        total = float(weights.sum())
        if total <= 1e-12:
            chosen.append(int(rng.integers(0, n)))
        else:
            chosen.append(int(rng.choice(n, p=weights / total)))
    C = E[chosen].copy()
    labels = np.zeros(n, dtype=np.int32)
    for _ in range(iters):
        sims = E @ C.T
        new_labels = np.argmax(sims, axis=1).astype(np.int32)
        if np.array_equal(new_labels, labels):
            break
        labels = new_labels
        for j in range(k):
            mask = labels == j
            if mask.any():
                C[j] = l2_normalize(E[mask].mean(axis=0))
    return labels, C


def run_spherical_kmeans_grid(
    E: np.ndarray,
    k_grid: Sequence[int] = (6, 8, 10, 12, 14, 16),
    seeds: Sequence[int] = (11, 23, 37, 42, 71),
    fixed_k: Optional[int] = None,
) -> Tuple[int, np.ndarray, np.ndarray, list[dict]]:
    """Testet k-Raster mit Silhouette & paarweisem ARI; waehlt bestes stabiles k."""
    n = E.shape[0]
    if fixed_k is not None:
        k_use = max(2, min(fixed_k, n - 1))
        cand_ks = [k_use]
    else:
        max_k = max(2, n // 5)
        cand_ks = [k for k in k_grid if 2 <= k <= max_k]
        if not cand_ks:
            cand_ks = [min(3, max(2, n - 1))]

    grid_rows: list[dict] = []
    best_tuple = None
    best_k = cand_ks[0]
    best_labels = None
    best_centers = None

    for k in cand_ks:
        runs = [spherical_kmeans(E, k=k, seed=s) for s in seeds]
        # Paarweiser ARI ueber alle Seeds
        aris = []
        for i in range(len(runs)):
            for j in range(i + 1, len(runs)):
                aris.append(adjusted_rand_index_np(runs[i][0], runs[j][0]))
        mean_ari = float(np.mean(aris)) if aris else 1.0
        # Silhouette fuer den Referenz-Seed (42 oder letzter)
        ref_idx = 0
        best_ref_sil = -2.0
        for idx, (lbl, _c) in enumerate(runs):
            sil = cosine_silhouette_np(E, lbl)
            if not math.isnan(sil) and sil > best_ref_sil:
                best_ref_sil = sil
                ref_idx = idx
        lbl_ref, c_ref = runs[ref_idx]
        sil_ref = cosine_silhouette_np(E, lbl_ref)
        min_size = int(min(Counter(lbl_ref.tolist()).values()))
        # Kombinierter Score: bevorzugt gleichzeitig gute Trennung & hohe Stabilitaet
        combo = (0.0 if math.isnan(sil_ref) else sil_ref) + 0.25 * mean_ari
        grid_rows.append({
            "k": k,
            "silhouette_cosine": round(sil_ref, 4) if not math.isnan(sil_ref) else None,
            "seed_ari_mean": round(mean_ari, 4),
            "min_cluster_size": min_size,
            "combo_score": round(combo, 4),
        })
        if best_tuple is None or combo > best_tuple:
            best_tuple = combo
            best_k = k
            best_labels = lbl_ref
            best_centers = c_ref

    assert best_labels is not None and best_centers is not None
    return best_k, best_labels, best_centers, grid_rows


def run_hdbscan(
    E: np.ndarray,
    min_cluster_size: Optional[int] = None,
    min_samples: Optional[int] = None,
    cluster_selection_method: str = "eom",
    pca_dim: int = 10,
) -> Tuple[np.ndarray, dict]:
    """Dichtebasiertes HDBSCAN auf exakter Cosine-Distanzmatrix via sklearn (optional PCA)."""
    try:
        from sklearn.cluster import HDBSCAN  # type: ignore
    except ImportError as exc:
        raise RuntimeError(
            "HDBSCAN benoetigt scikit-learn >= 1.3 (z. B. Anaconda-Python). "
            "Alternativ '--method kmeans' verwenden."
        ) from exc

    n = E.shape[0]
    mcs = min_cluster_size if min_cluster_size is not None else min(15, max(8, n // 35))
    mcs = max(5, min(mcs, max(5, n // 3)))
    ms = min_samples if min_samples is not None else min(5, max(3, mcs // 2))

    used_pca = 0
    E_fit = E
    if pca_dim and pca_dim > 0 and E.shape[1] > pca_dim and n > pca_dim + 5:
        E_fit = reduce_pca_np(E, pca_dim)
        used_pca = int(E_fit.shape[1])

    D = np.clip(1.0 - (E_fit @ E_fit.T), 0.0, 2.0).astype(np.float64)
    np.fill_diagonal(D, 0.0)

    model = HDBSCAN(
        min_cluster_size=mcs,
        min_samples=ms,
        metric="precomputed",
        cluster_selection_method=cluster_selection_method,
        copy=True,
    )
    labels = model.fit_predict(D).astype(np.int32)
    n_clusters = len({int(x) for x in labels if x >= 0})
    n_noise = int((labels == -1).sum())
    # Silhouette weiterhin ehrlich im Original-Cosine-Raum E!
    sil = cosine_silhouette_np(E, labels)
    info = {
        "pca_dim": used_pca,
        "min_cluster_size": mcs,
        "min_samples": ms,
        "cluster_selection_method": cluster_selection_method,
        "n_clusters": n_clusters,
        "n_noise": n_noise,
        "noise_pct": round(n_noise / max(n, 1) * 100.0, 2),
        "silhouette_non_noise": round(sil, 4) if not math.isnan(sil) else None,
    }
    return labels, info


# --- c-TF-IDF, Steckbriefe & Confounder-Audit ---------------------------------

def _tokenize_content(text: str) -> list[str]:
    return [t for t in _TOKEN_RE.findall((text or "").lower()) if t not in _STOPWORDS_ALL]


def compute_ctfidf_keywords(texts: Sequence[str], labels: np.ndarray, top_n: int = 8) -> dict[int, list[str]]:
    """Mehrsprachige class-based TF-IDF Top-Schluesselwoerter je Cluster (>= 0)."""
    cluster_ids = sorted({int(c) for c in labels if c >= 0})
    if not cluster_ids:
        return {}
    c_counts: dict[int, Counter] = {c: Counter() for c in cluster_ids}
    c_totals: dict[int, int] = {c: 0 for c in cluster_ids}
    df: Counter = Counter()

    for txt, lbl in zip(texts, labels):
        ci = int(lbl)
        if ci < 0:
            continue
        toks = _tokenize_content(txt)
        c_counts[ci].update(toks)
        c_totals[ci] += len(toks)
    for ci in cluster_ids:
        for tok in c_counts[ci].keys():
            df[tok] += 1

    n_cls = len(cluster_ids)
    mean_len = float(np.mean(list(c_totals.values()))) if c_totals else 1.0
    out: dict[int, list[str]] = {}
    for ci in cluster_ids:
        tot = max(c_totals[ci], 1)
        scores = []
        for tok, cnt in c_counts[ci].items():
            tf = cnt / tot
            idf = math.log(1.0 + (mean_len / max(df[tok], 1))) + (math.log((n_cls + 1.0) / (df[tok] + 1.0)) if n_cls > 2 else 0.0)
            scores.append((tf * idf, tok))
        scores.sort(key=lambda x: (-x[0], x[1]))
        out[ci] = [t for _, t in scores[:top_n]]
    return out


def compute_confounder_rows(
    scope: str,
    algo: str,
    labels: np.ndarray,
    records: Sequence[dict],
    include_unit: bool = True,
    include_corpus: bool = True,
    preprocessing: str = "raw",
) -> list[dict]:
    """Berechnet NMI & Cramér's V gegen Sprache, Region, Korpus und Richtung."""
    rows: list[dict] = []
    variants = [("inkl_noise", np.ones(len(labels), dtype=bool))]
    if bool((labels == -1).any()):
        variants.append(("exkl_noise", labels >= 0))

    for var_name, base_mask in variants:
        if int(base_mask.sum()) < 5:
            continue
        lbl_m = labels[base_mask].tolist()
        if len(set(lbl_m)) < 2:
            continue

        checks = [("language", [records[i]["language"] for i in np.where(base_mask)[0]])]
        if include_unit:
            checks.append(("case_unit", [records[i]["case_unit"] for i in np.where(base_mask)[0]]))
        if include_corpus:
            checks.append(("corpus", [records[i]["corpus"] for i in np.where(base_mask)[0]]))

        for var_lbl, vals in checks:
            if len(set(vals)) < 2:
                continue
            rows.append({
                "scope": scope,
                "preprocessing": preprocessing,
                "algorithm": algo,
                "subset": var_name,
                "variable": var_lbl,
                "n": len(vals),
                "n_clusters": len(set(lbl_m)),
                "nmi": round(normalized_mutual_info_np(lbl_m, vals), 4),
                "cramers_v": round(cramers_v_np(lbl_m, vals), 4),
            })

        # Gerichtete Belege separat fuer direction pruefen
        dir_idx = [i for i in np.where(base_mask)[0] if not is_non_directional(records[i]["direction"])]
        if len(dir_idx) >= 5:
            dl = labels[dir_idx].tolist()
            dv = [records[i]["direction"] for i in dir_idx]
            if len(set(dl)) >= 2 and len(set(dv)) >= 2:
                rows.append({
                    "scope": scope,
                    "preprocessing": preprocessing,
                    "algorithm": algo,
                    "subset": var_name,
                    "variable": "direction_only",
                    "n": len(dv),
                    "n_clusters": len(set(dl)),
                    "nmi": round(normalized_mutual_info_np(dl, dv), 4),
                    "cramers_v": round(cramers_v_np(dl, dv), 4),
                })
    return rows


def build_cluster_profiles(
    scope: str,
    algo: str,
    E: np.ndarray,
    labels: np.ndarray,
    records: Sequence[dict],
    top_keywords: int = 8,
) -> list[dict]:
    """Erzeugt Cluster-Steckbriefe inkl. c-TF-IDF, 3 Medoiden & Echokammer-Score."""
    texts = [r["quote"] for r in records]
    kw_map = compute_ctfidf_keywords(texts, labels, top_n=top_keywords)
    cluster_ids = sorted({int(c) for c in labels if c >= 0})
    rows: list[dict] = []

    for ci in cluster_ids:
        idx = np.where(labels == ci)[0]
        n_cl = len(idx)
        center = l2_normalize(E[idx].mean(axis=0))
        sims = E[idx] @ center
        med_order = np.argsort(-sims)[:3]
        medoids = [records[int(idx[m])]["quote"][:140] for m in med_order]

        src_cnt = Counter(records[int(i)]["source_id"] for i in idx)
        n_studies = len(src_cnt)
        shares = np.array([v / n_cl for v in src_cnt.values()], dtype=np.float64)
        hhi = float(np.sum(shares * shares))
        top2_share = float(sum(v for _, v in src_cnt.most_common(2)) / n_cl)
        echo_flag = "ECHO_RISK" if (top2_share > 0.50 or n_studies <= 3) else "OK"

        dir_cnt = Counter(records[int(i)]["direction"] for i in idx)
        unit_cnt = Counter(records[int(i)]["case_unit"] for i in idx)
        corp_cnt = Counter(records[int(i)]["corpus"] for i in idx)
        lang_cnt = Counter(records[int(i)]["language"] for i in idx)

        top_u, top_u_n = unit_cnt.most_common(1)[0]
        top_c, top_c_n = corp_cnt.most_common(1)[0]
        top_l, top_l_n = lang_cnt.most_common(1)[0]
        dir_str = " | ".join(f"{k}:{v}" for k, v in sorted(dir_cnt.items()))

        rows.append({
            "scope": scope,
            "algorithm": algo,
            "cluster_id": ci,
            "n_ev": n_cl,
            "n_studies": n_studies,
            "top2_study_share": round(top2_share, 4),
            "hhi_studies": round(hhi, 4),
            "echo_flag": echo_flag,
            "directions": dir_str,
            "top_unit": f"{top_u} ({top_u_n})",
            "top_corpus": f"{top_c} ({top_c_n})",
            "top_lang": f"{top_l} ({top_l_n})",
            "keywords_ctfidf": ", ".join(kw_map.get(ci, [])),
            "medoid_1": medoids[0] if len(medoids) > 0 else "",
            "medoid_2": medoids[1] if len(medoids) > 1 else "",
            "medoid_3": medoids[2] if len(medoids) > 2 else "",
        })
    rows.sort(key=lambda r: -r["n_ev"])
    return rows


def _write_csv(path: Path, rows: Sequence[dict]) -> None:
    if not rows:
        return
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()), delimiter=";")
        w.writeheader()
        w.writerows(rows)


def run_cluster_check(
    cfg: PipelineConfig,
    inputs: Sequence[str | Tuple[str, str | Path]],
    out_dir: str | Path,
    method: str = "both",
    fixed_k: Optional[int] = None,
    min_cluster_size: Optional[int] = None,
    cache_path: Optional[str | Path] = None,
    rejected_inputs: Optional[Sequence[str | Tuple[str, str | Path]]] = None,
    run_label: Optional[str] = None,
    embed_provider: str = DEFAULT_EMBED_PROVIDER,
    embed_model: Optional[str] = None,
    embed_url: Optional[str] = None,
    batch_size: int = 32,
    embed_fn: Optional[EmbedFn] = None,
    min_unit_size: int = 40,
    orphan_threshold: float = 0.78,
    language_center: bool = True,
    hdbscan_pca: int = 10,
) -> dict:
    """Fuehrt den vollstaendigen themenunabhaengigen Cluster-Gegencheck aus."""
    if method not in {"kmeans", "hdbscan", "both"}:
        raise ValueError("method muss 'kmeans', 'hdbscan' oder 'both' sein.")
    norm_provider, eff_model, _endpoint, _api_key = resolve_embed_settings(
        embed_provider, embed_model, embed_url
    )

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    label_specs = _parse_labeled_inputs(inputs)
    multi_corpus = len(label_specs) > 1
    r_label = run_label or cfg.project_name

    records: list[dict] = []
    verified_keys: set[Tuple[str, str]] = set()
    for corp_lbl, jpath in label_specs:
        raw = json.loads(read_text_long(jpath))
        evs = raw.get("evidences", raw) if isinstance(raw, dict) else raw
        for ev in evs:
            q = _norm_str(ev.get("evidence_quote", ""))
            if not q:
                continue
            sk = _canonical_source(ev)
            verified_keys.add((sk, q.lower()))
            records.append({
                "corpus": corp_lbl,
                "evidence_id": str(ev.get("evidence_id", "")),
                "source_id": sk,
                "case_unit": str(ev.get("case_unit", ev.get("region", ""))),
                "phase": str(ev.get("phase", "")),
                "direction": str(ev.get("mechanism_direction", "")),
                "test_type": str(ev.get("test_type", "")),
                "language": detect_language_heuristic(q),
                "quote": q,
            })

    n = len(records)
    if n < 6:
        raise ValueError(f"Zu wenige Belege fuer Clustering: n={n} (mind. 6 benoetigt).")

    texts = [r["quote"] for r in records]
    ids = [r["evidence_id"] for r in records]
    cp = Path(cache_path) if cache_path else None
    E = load_or_compute_embeddings(
        texts,
        ids,
        cache_path=cp,
        provider=norm_provider,
        model=eff_model,
        url=embed_url,
        batch_size=batch_size,
        embed_fn=embed_fn,
    )

    conf_rows: list[dict] = []
    prof_km: list[dict] = []
    prof_hd: list[dict] = []
    k_grid_rows: list[dict] = []
    hdb_summary: list[dict] = []

    km_global = np.full(n, -1, dtype=np.int32)
    hd_global = np.full(n, -1, dtype=np.int32)
    km_centers_global = None

    # Scopes: global + jede target_case_unit mit ausreichender Groesse
    scopes: list[Tuple[str, np.ndarray, bool]] = [("GLOBAL", np.arange(n), True)]
    for unit in cfg.target_case_units:
        u_idx = np.asarray([i for i, r in enumerate(records) if r["case_unit"] == unit], dtype=np.int32)
        if len(u_idx) >= min_unit_size:
            scopes.append((f"UNIT:{unit}", u_idx, False))

    langs_all = [r["language"] for r in records]
    if language_center:
        # 1) Roh-Confounder-Vergleich (k-Means auf rohen E) zur transparenten Dokumentation
        for scope_name, idx_arr, is_global in scopes:
            Es_raw = E[idx_arr]
            recs_s = [records[int(i)] for i in idx_arr]
            raw_k, lbl_raw, _c_raw, _g_raw = run_spherical_kmeans_grid(
                Es_raw,
                fixed_k=fixed_k if is_global else None,
                k_grid=(6, 8, 10, 12, 14, 16) if is_global else (4, 6, 8, 10),
            )
            conf_rows.extend(compute_confounder_rows(
                scope_name, f"kmeans_k{raw_k}", lbl_raw, recs_s,
                include_unit=is_global, include_corpus=multi_corpus,
                preprocessing="raw",
            ))
        E_work = center_by_language(E, langs_all)
        work_prep = "lang_centered"
    else:
        E_work = E
        work_prep = "raw"

    for scope_name, idx_arr, is_global in scopes:
        Es = E_work[idx_arr]
        recs_s = [records[int(i)] for i in idx_arr]
        if method in {"kmeans", "both"}:
            best_k, lbl_km, c_km, g_rows = run_spherical_kmeans_grid(
                Es,
                fixed_k=fixed_k if is_global else None,
                k_grid=(6, 8, 10, 12, 14, 16) if is_global else (4, 6, 8, 10),
            )
            for gr in g_rows:
                gr_out = {"scope": scope_name, "preprocessing": work_prep, "selected": (gr["k"] == best_k), **gr}
                k_grid_rows.append(gr_out)
            conf_rows.extend(compute_confounder_rows(
                scope_name, f"kmeans_k{best_k}", lbl_km, recs_s,
                include_unit=is_global, include_corpus=multi_corpus,
                preprocessing=work_prep,
            ))
            prof_km.extend(build_cluster_profiles(scope_name, f"kmeans_k{best_k}", Es, lbl_km, recs_s))
            if is_global:
                km_global = lbl_km
                km_centers_global = c_km

        if method in {"hdbscan", "both"}:
            mcs = min_cluster_size if (is_global and min_cluster_size is not None) else None
            lbl_hd, info_hd = run_hdbscan(Es, min_cluster_size=mcs, pca_dim=hdbscan_pca)
            hdb_summary.append({"scope": scope_name, "preprocessing": work_prep, **info_hd})
            conf_rows.extend(compute_confounder_rows(
                scope_name, "hdbscan", lbl_hd, recs_s,
                include_unit=is_global, include_corpus=multi_corpus,
                preprocessing=work_prep,
            ))
            prof_hd.extend(build_cluster_profiles(scope_name, "hdbscan", Es, lbl_hd, recs_s))
            if is_global:
                hd_global = lbl_hd

    # 2D-Projektion (Global auf E_work)
    coords = project_pca_2d(E_work)
    rows_2d = []
    for i, r in enumerate(records):
        rows_2d.append({
            "evidence_id": r["evidence_id"],
            "corpus": r["corpus"],
            "source_id": r["source_id"],
            "case_unit": r["case_unit"],
            "direction": r["direction"],
            "language": r["language"],
            "kmeans_cluster": int(km_global[i]),
            "hdbscan_cluster": int(hd_global[i]),
            "pc1": round(float(coords[i, 0]), 5),
            "pc2": round(float(coords[i, 1]), 5),
        })

    # Optionales Verworfen-Audit (lesende Projektion gegen globale Cluster-Zentroide)
    rejected_summary: Optional[dict] = None
    if rejected_inputs and km_centers_global is not None:
        rej_specs = _parse_labeled_inputs(rejected_inputs)
        rej_recs: list[dict] = []
        seen_rej: set[Tuple[str, str]] = set()
        for rlbl, rpath in rej_specs:
            raw_r = json.loads(read_text_long(rpath))
            evs_r = raw_r.get("evidences", raw_r) if isinstance(raw_r, dict) else raw_r
            for ev in evs_r:
                q = _norm_str(ev.get("evidence_quote", ""))
                if not q:
                    continue
                sk = _canonical_source(ev)
                kpair = (sk, q.lower())
                if kpair in verified_keys or kpair in seen_rej:
                    continue
                seen_rej.add(kpair)
                rej_recs.append({
                    "coder": rlbl,
                    "source_id": sk,
                    "case_unit": str(ev.get("case_unit", ev.get("region", ""))),
                    "direction": str(ev.get("mechanism_direction", "")),
                    "quote": q,
                })
        if rej_recs:
            rej_texts = [r["quote"] for r in rej_recs]
            if embed_fn is not None:
                Er = l2_normalize(np.asarray(embed_fn(rej_texts), dtype=np.float32))
            else:
                Er = embed_texts(
                    rej_texts,
                    provider=norm_provider,
                    model=eff_model,
                    url=embed_url,
                    batch_size=batch_size,
                )
            max_sim = (Er @ km_centers_global.T).max(axis=1)
            orphan_mask = max_sim < orphan_threshold
            rejected_summary = {
                "n_rejected_unique": len(rej_recs),
                "mean_max_cosine": round(float(max_sim.mean()), 4),
                "orphan_threshold": orphan_threshold,
                "n_orphans": int(orphan_mask.sum()),
                "orphan_pct": round(float(orphan_mask.mean()) * 100.0, 2),
            }

    # CSV-Exporte
    _write_csv(out_path / "cluster_check_confounders.csv", conf_rows)
    _write_csv(out_path / "cluster_check_profiles_kmeans.csv", prof_km)
    _write_csv(out_path / "cluster_check_profiles_hdbscan.csv", prof_hd)
    _write_csv(out_path / "cluster_check_k_grid.csv", k_grid_rows)
    _write_csv(out_path / "cluster_check_2d.csv", rows_2d)

    # Markdown-Bericht
    md = [
        f"# Unsupervised Cluster-Gegencheck (`{r_label}`, `n = {n}`, `dim = {E.shape[1]}`)",
        "",
        f"Kombination C (Epistemik + Exploration) mit `{eff_model}` (Provider: `{norm_provider}`), Modus: **`{method}`**, Sprachzentrierung: **`{'aktiv (Vorher/Nachher)' if language_center else 'aus (roh)'}`**, `HDBSCAN-PCA`: **`{hdbscan_pca}`**. "
        f"Scopes: **`{', '.join(s[0] for s in scopes)}`** (global + getrennt je Ziel-Einheit).",
        "",
        "## 1. Confounder-Check (`raw` vs. `lang_centered`: `NMI` & `Cramér's V`)",
        "",
        "> **Lesehilfe:** Rohe mehrsprachige Embeddings trennen häufig stark nach **Sprache** (`FR` vs. `EN`). Durch unüberwachtes *Per-Language Mean-Centering* (nur Sprach-Mittelwert abziehen, keinerlei Ziel-Labels!) wird dieser Offset entfernt, damit sichtbar wird, ob tatsächlich inhaltliche Mechanismen getrennt werden.",
        "",
        "| Scope | Prep | Algorithmus | Subset | Variable | `n` | Cluster | `NMI` | `Cramér's V` |",
        "| :--- | :--- | :--- | :--- | :--- | :---: | :---: | :---: | :---: |",
    ]
    for cr in conf_rows:
        md.append(
            f"| `{cr['scope']}` | `{cr['preprocessing']}` | `{cr['algorithm']}` | `{cr['subset']}` | **`{cr['variable']}`** | "
            f"{cr['n']} | {cr['n_clusters']} | **`{cr['nmi']:.3f}`** | `{cr['cramers_v']:.3f}` |"
        )

    if k_grid_rows:
        md += [
            "",
            "## 2. Spherical `k-Means`-Stabilitätsraster (Cosine-Silhouette & Seed-`ARI`)",
            "",
            "| Scope | `k` | Gewählt | Silhouette (Cosine) | Seed-`ARI` (Ø) | Min. Clustergröße | Combo-Score |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for gr in k_grid_rows:
            sil_s = f"`{gr['silhouette_cosine']:.3f}`" if gr["silhouette_cosine"] is not None else "–"
            md.append(
                f"| `{gr['scope']}` | `{gr['k']}` | {'✓' if gr['selected'] else ''} | {sil_s} | "
                f"`{gr['seed_ari_mean']:.3f}` | {gr['min_cluster_size']} | `{gr['combo_score']:.3f}` |"
            )

    if hdb_summary:
        md += [
            "",
            "## 3. Dichtebasiertes `HDBSCAN` (Cosine-Distanz auf PCA-Raum, inkl. Noise-Klasse `-1`)",
            "",
            "> **Ehrlicher Noise-Hinweis:** Eine hohe Noise-Quote (z. B. `70–85 %`) zeigt, dass die Belege im Embedding-Raum ein **Kontinuum mit wenigen dichten Kernclustern** bilden — keine scharf getrennten Inseln.",
            "",
            f"| Scope | `PCA` | `min_cluster_size` | `min_samples` | Cluster | Noise (`n`) | Noise (`%`) | Silhouette ({E.shape[1]}d, exkl. Noise) |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
        for hs in hdb_summary:
            sil_s = f"`{hs['silhouette_non_noise']:.3f}`" if hs["silhouette_non_noise"] is not None else "–"
            md.append(
                f"| `{hs['scope']}` | {hs['pca_dim']} | {hs['min_cluster_size']} | {hs['min_samples']} | "
                f"**{hs['n_clusters']}** | {hs['n_noise']} | **{hs['noise_pct']:.1f} %** | {sil_s} |"
            )

    def _add_profiles_md(title: str, rows: list[dict]):
        g_rows = [r for r in rows if r["scope"] == "GLOBAL"]
        if not g_rows:
            return
        md.extend([
            "",
            f"## {title} (Global)",
            "",
            "| ID | `n` | Stud. | Top-2 / `HHI` | Flag | Richtungen | Hauptregion | `c-TF-IDF`-Keywords |",
            "| :---: | :---: | :---: | :---: | :---: | :--- | :--- | :--- |",
        ])
        for r in g_rows:
            md.append(
                f"| `{r['cluster_id']}` | {r['n_ev']} | {r['n_studies']} | "
                f"`{r['top2_study_share']*100:.0f}%` / `{r['hhi_studies']:.2f}` | `{r['echo_flag']}` | "
                f"`{r['directions'].replace('stuetzt_', '')}` | {r['top_unit']} | {r['keywords_ctfidf']} |"
            )

    _add_profiles_md("4a. Cluster-Steckbriefe — Spherical `k-Means`", prof_km)
    _add_profiles_md("4b. Cluster-Steckbriefe — `HDBSCAN`", prof_hd)

    if rejected_summary is not None:
        md += [
            "",
            "## 5. Verworfen-vs.-Behalten-Projektion (Recall-Check)",
            "",
            f"- Eindeutige verworfene Kandidaten: **`{rejected_summary['n_rejected_unique']}`**",
            f"- Ø max. Cosine zu bereinigten Cluster-Zentroiden: **`{rejected_summary['mean_max_cosine']:.3f}`**",
            f"- Verwaiste Kandidaten (`cosine < {rejected_summary['orphan_threshold']:.2f}`): **`{rejected_summary['n_orphans']}` ({rejected_summary['orphan_pct']:.1f} %)**",
        ]

    md += [
        "",
        "## Dateien",
        "- `cluster_check_confounders.csv`",
        "- `cluster_check_k_grid.csv`",
        "- `cluster_check_profiles_kmeans.csv`",
        "- `cluster_check_profiles_hdbscan.csv`",
        "- `cluster_check_2d.csv`",
    ]
    md_name = f"CLUSTER_CHECK_{re.sub(r'[^A-Za-z0-9_]+', '_', r_label).upper()}.md"
    md_path = out_path / md_name
    atomic_write_text(md_path, "\n".join(md) + "\n")

    return {
        "n_ev": n,
        "embedding_dim": int(E.shape[1]),
        "embed_provider": norm_provider,
        "embed_model": eff_model,
        "scopes": [s[0] for s in scopes],
        "method": method,
        "language_center": language_center,
        "hdbscan_pca": hdbscan_pca,
        "hdbscan_summary": hdb_summary,
        "rejected_summary": rejected_summary,
        "md_path": str(md_path),
    }
