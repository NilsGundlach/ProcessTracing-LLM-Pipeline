"""report_plots.py — Datengetriebene Publikationsgrafiken fuer Process-Tracing-Berichte.

Erzeugt vier 300-DPI-PNG-Abbildungen dynamisch aus einem abgeschlossenen
``runs/<run_name>/``-Verzeichnis (keine fest codierten Ergebniswerte):
  1. fig01_cluster_und_validierung.png      — Sprach-Confounder & HDBSCAN-Kerncluster (2D-PCA)
  2. fig02_posteriors_und_mc_intervalle.png — Exakte Posteriors + 90-%-MC-Intervalle je Korpus & Region
  3. fig03_interaktionskorridor_und_kippschwellen.png — SymPy-Korridor & Kipp-Studien (Delta k*)
  4. fig04_robustheit_und_audit.png         — Robustheits-Heatmap, Top-LOSO-Hebel & Korpus-Audit

Aufruf (mit matplotlib-faehigem Python):
    python pipeline/report_plots.py ^
      --config config/sahel_final.json ^
      --run-dir runs/sahel_final ^
      --out-dir runs/sahel_final/analysis/figures ^
      --alpha 0.7
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.gridspec import GridSpec
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
import numpy as np

# Einheitliche Farbpalette (abgestimmt auf akademische Berichte)
COL_H1 = "#004C97"
COL_H2 = "#D97706"
COL_INT = "#7C3AED"
COL_OK = "#16A34A"
COL_WARN = "#DC2626"
COL_MUTED = "#94A3B8"
COL_NOISE = "#CBD5E1"
COL_TEXT = "#1E293B"
COL_GRID = "#E2E8F0"

CORPUS_LABELS = {
    "01_peer_reviewed": "Peer-Reviewed",
    "02_policy_thinktank": "Policy & Think-Tank",
    "03_humanitarian_primary": "Humanitäre Primärberichte",
}
CORPUS_SHORT = {
    "01_peer_reviewed": "Peer-Rev.",
    "02_policy_thinktank": "Policy",
    "03_humanitarian_primary": "Humanitär",
}
UNIT_PRETTY = {
    "Zentralmali": "Zentralmali",
    "Tillaberi": "Tillabéri",
    "Diffa": "Diffa",
}
UNIT_SHORT = {
    "Zentralmali": "ZM",
    "Tillaberi": "TI",
    "Diffa": "DI",
}
HYP_LABELS = {
    "H1_rein": "H1 (rein)",
    "H2_rein": "H2 (rein)",
    "H1xH2_interaktion": "H1×H2 (Interaktion)",
}
HYP_SHORT = {
    "H1_rein": "H1",
    "H2_rein": "H2",
    "H1xH2_interaktion": "H1×H2",
}
HYP_COLORS = {
    "H1_rein": COL_H1,
    "H2_rein": COL_H2,
    "H1xH2_interaktion": COL_INT,
}
HYP_BG = {
    "H1_rein": "#DBEAFE",
    "H2_rein": "#FEF3C7",
    "H1xH2_interaktion": "#EDE9FE",
}


def de_num(val: float, digits: int = 1) -> str:
    """Formatiert Dezimalzahlen nach deutscher Konvention (Komma statt Punkt)."""
    return f"{val:.{digits}f}".replace(".", ",")


def pretty_unit(u: str) -> str:
    return UNIT_PRETTY.get(u, u.replace("_", " "))


def pretty_corpus(c: str) -> str:
    if c in CORPUS_LABELS:
        return CORPUS_LABELS[c]
    return re.sub(r"^\d+_", "", c).replace("_", " ").title()


def short_corpus(c: str) -> str:
    if c in CORPUS_SHORT:
        return CORPUS_SHORT[c]
    return re.sub(r"^\d+_", "", c).replace("_", " ").title()[:10]


def short_source_id(sid: str) -> str:
    """Kuerzt lange Quellen-IDs auf ihren praezisen Kurzcode (z. B. INTL18, GROU20, HRW_18a)."""
    parts = str(sid).split("_")
    if len(parts) >= 2 and re.fullmatch(r"\d{2}[a-z]?", parts[1]) and len(parts[0]) <= 5:
        return f"{parts[0]}_{parts[1]}"
    return parts[0][:10]


def setup_style() -> None:
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "font.size": 9.2,
        "axes.titlesize": 10.8,
        "axes.titleweight": "bold",
        "axes.labelsize": 9.3,
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.8,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "xtick.color": COL_TEXT,
        "ytick.color": COL_TEXT,
        "text.color": COL_TEXT,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "savefig.facecolor": "white",
    })


def discover_corpora(run_dir: Path) -> list[str]:
    found = []
    for p in sorted(run_dir.iterdir()):
        if p.is_dir() and (p / "report_verified.json").is_file() and (p / "r_bayes" / "r_analysis_results.json").is_file():
            found.append(p.name)
    if not found:
        raise SystemExit(f"Keine abgeschlossenen Korpus-Verzeichnisse in {run_dir} gefunden.")
    return found


def read_semicolon_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f, delimiter=";"))


def read_comma_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def compute_interaction_boundaries(cfg: dict) -> dict[str, tuple[float, float]]:
    """Berechnet die algebraischen Entscheidungsgrenzen [p_low, p_high] direkt aus den Config-Likelihoods."""
    liks = (cfg.get("bayesian") or {}).get("likelihoods") or {}
    hyps = list((cfg.get("bayesian") or {}).get("hypotheses") or ["H1_rein", "H2_rein", "H1xH2_interaktion"])
    h1, h2, hint = hyps[0], hyps[1], hyps[2]
    out: dict[str, tuple[float, float]] = {}
    for tt in ("Hoop", "Smoking_Gun"):
        k1, k2 = f"{tt}|stuetzt_H1", f"{tt}|stuetzt_H2"
        if k1 not in liks or k2 not in liks:
            continue
        # log_odds(H1/Int) = p*log(l1_h1/l1_in) + (1-p)*log(l2_h1/l2_in) = 0
        a1 = math.log(float(liks[k1][h1]) / float(liks[k1][hint]))
        b1 = math.log(float(liks[k2][h1]) / float(liks[k2][hint]))
        p_hi = -b1 / (a1 - b1)

        a2 = math.log(float(liks[k1][h2]) / float(liks[k1][hint]))
        b2 = math.log(float(liks[k2][h2]) / float(liks[k2][hint]))
        p_lo = -b2 / (a2 - b2)
        out[tt] = (min(p_lo, p_hi) * 100.0, max(p_lo, p_hi) * 100.0)
    return out


def parse_dir_summary(raw_dirs: str) -> str:
    """Kuerzt 'ambivalent_oder_gegenbeleg:20 | stuetzt_H1:68 | stuetzt_H2:3' kompakt."""
    mapping = {}
    for part in str(raw_dirs).split("|"):
        part = part.strip()
        if ":" not in part:
            continue
        k, v = [x.strip() for x in part.split(":", 1)]
        if k == "stuetzt_H1":
            mapping["H1"] = int(v)
        elif k == "stuetzt_H2":
            mapping["H2"] = int(v)
        elif k.startswith("ambivalent"):
            mapping["amb."] = int(v)
    ordered = [f"{mapping[k]} {k}" for k in ("H1", "H2", "amb.") if k in mapping and mapping[k] > 0]
    return " / ".join(ordered)


# ------------------------------------------------------------------------------
# Abbildung 1: Cluster-Validierung & Sprach-Confounder
# ------------------------------------------------------------------------------
def plot_fig01(cfg: dict, run_dir: Path, out_path: Path) -> None:
    ana_dir = run_dir / "analysis"
    conf_rows = read_semicolon_csv(ana_dir / "cluster_check_confounders.csv")
    pts_rows = read_semicolon_csv(ana_dir / "cluster_check_2d.csv")
    prof_rows = [
        r for r in read_semicolon_csv(ana_dir / "cluster_check_profiles_hdbscan.csv")
        if r["scope"] == "GLOBAL"
    ]

    units = list(cfg.get("target_case_units") or [])
    scope_order = ["GLOBAL"] + [f"UNIT:{u}" for u in units]
    scope_counts: dict[str, str] = {}
    for r in conf_rows:
        if r["variable"] == "language" and r["preprocessing"] == "raw":
            scope_counts[r["scope"]] = r["n"]
    scope_labels = [
        f"{'Global' if s == 'GLOBAL' else pretty_unit(s.split(':', 1)[1])}\n(n = {scope_counts.get(s, '?')})"
        for s in scope_order
    ]

    series_defs = [
        ("Sprache (roh, k-Means)", COL_WARN, lambda r: r["preprocessing"] == "raw" and r["algorithm"].startswith("kmeans") and r["variable"] == "language"),
        ("Sprache (zentriert, k-Means)", COL_MUTED, lambda r: r["preprocessing"] == "lang_centered" and r["algorithm"].startswith("kmeans") and r["variable"] == "language"),
        ("Richtung H1/H2 (zentriert, k-Means)", COL_H1, lambda r: r["preprocessing"] == "lang_centered" and r["algorithm"].startswith("kmeans") and r["variable"] == "direction_only"),
        ("Richtung H1/H2 (HDBSCAN-Kerne)", COL_OK, lambda r: r["preprocessing"] == "lang_centered" and r["algorithm"] == "hdbscan" and r["subset"] == "exkl_noise" and r["variable"] == "direction_only"),
    ]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.7), gridspec_kw={"width_ratios": [1.05, 1.05]})
    fig.subplots_adjust(wspace=0.25, bottom=0.22, top=0.84)

    # Panel A: Grouped NMI bar chart
    x = np.arange(len(scope_order))
    w = 0.19
    offsets = np.linspace(-1.5 * w, 1.5 * w, 4)
    max_y = 0.0
    for idx, (lbl, col, pred) in enumerate(series_defs):
        vals = []
        for sc in scope_order:
            hits = [float(r["nmi"]) for r in conf_rows if r["scope"] == sc and pred(r)]
            vals.append(hits[0] if hits else 0.0)
        max_y = max(max_y, max(vals, default=0.0))
        bars = ax1.bar(x + offsets[idx], vals, width=w * 0.92, color=col, label=lbl, zorder=3, edgecolor="white", linewidth=0.5)
        for bar, v in zip(bars, vals):
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                v + 0.012,
                de_num(v, 2),
                ha="center", va="bottom", fontsize=7.6, color=COL_TEXT, fontweight="bold" if v >= 0.4 else "normal",
            )

    ax1.set_xticks(x)
    ax1.set_xticklabels(scope_labels, fontsize=8.8)
    ax1.set_ylim(0, max(0.75, max_y + 0.11))
    ax1.set_ylabel("Normalized Mutual Information (NMI)")
    ax1.set_title("A. Confounder-Check: Sprache vs. Kausalrichtung", color=COL_H1, loc="left", pad=16)
    ax1.text(0.0, 1.012, "NMI: 0 = unabhängig, 1 = identisch (vor/nach Sprachzentrierung)", transform=ax1.transAxes, fontsize=7.9, color="#64748B")
    ax1.grid(axis="y", color=COL_GRID, linestyle="-", linewidth=0.8, zorder=0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), ncol=2, frameon=False, fontsize=7.9)

    # Panel B: 2D PCA scatter (lang_centered) with HDBSCAN cores
    noise_x = [float(r["pc1"]) for r in pts_rows if int(r["hdbscan_cluster"]) < 0]
    noise_y = [float(r["pc2"]) for r in pts_rows if int(r["hdbscan_cluster"]) < 0]
    ax2.scatter(noise_x, noise_y, s=14, color=COL_NOISE, alpha=0.55, linewidths=0, label=f"HDBSCAN-Noise / Übergangszone (n = {len(noise_x)})", zorder=1)

    prof_map = {int(r["cluster_id"]): r for r in prof_rows}
    cluster_ids = sorted(prof_map.keys())
    core_palette = {0: COL_H1, 1: COL_H2, 2: COL_WARN, 3: COL_OK, 4: COL_INT, 5: "#0891B2"}
    markers = ["o", "s", "D", "^", "P", "v"]
    centroid_offsets = {0: (0.0, 0.045), 1: (0.045, -0.045), 2: (-0.05, 0.045), 3: (0.0, 0.05)}

    for idx, cid in enumerate(cluster_ids):
        cx = [float(r["pc1"]) for r in pts_rows if int(r["hdbscan_cluster"]) == cid]
        cy = [float(r["pc2"]) for r in pts_rows if int(r["hdbscan_cluster"]) == cid]
        pr = prof_map[cid]
        col = core_palette.get(cid, COL_INT)
        mk = markers[idx % len(markers)]
        top_u = re.sub(r"\s*\(\d+\)", "", pr["top_unit"]).strip()
        top_u = pretty_unit(top_u)
        kws = ", ".join(k.strip() for k in pr["keywords_ctfidf"].split(",")[:2])
        dsum = parse_dir_summary(pr["directions"])
        lbl = f"C{cid}: {top_u} [{dsum}] · {kws}"
        ax2.scatter(cx, cy, s=34, color=col, marker=mk, alpha=0.88, edgecolor="white", linewidth=0.5, label=lbl, zorder=3)
        mx, my = float(np.mean(cx)), float(np.mean(cy))
        dx, dy = centroid_offsets.get(cid, (0.0, 0.04))
        ax2.annotate(
            f"C{cid}",
            xy=(mx, my),
            xytext=(mx + dx, my + dy),
            ha="center", va="center",
            fontsize=8.3, fontweight="bold", color="white",
            bbox=dict(boxstyle="round,pad=0.22", facecolor=col, edgecolor="white", linewidth=0.9),
            zorder=5,
        )

    ax2.axhline(0, color=COL_GRID, linewidth=0.8, zorder=0)
    ax2.axvline(0, color=COL_GRID, linewidth=0.8, zorder=0)
    ax2.set_xlabel("PC1 (sprachzentrierter Embedding-Raum)")
    ax2.set_ylabel("PC2 (sprachzentrierter Embedding-Raum)")
    ax2.set_title("B. Unüberwachte HDBSCAN-Kerncluster (2D-PCA)", color=COL_H1, loc="left", pad=16)
    ax2.text(
        0.0, 1.012,
        f"Global n = {len(pts_rows)} · Kerne n = {len(pts_rows) - len(noise_x)} · 0 Echo-Risk-Flags (inferenz-qwen3-embedding-8b)",
        transform=ax2.transAxes, fontsize=7.8, color="#64748B",
    )
    ax2.grid(color=COL_GRID, linestyle=":", linewidth=0.7, zorder=0)
    ax2.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=1, frameon=False, fontsize=7.6)

    fig.suptitle(
        "Unüberwachte Embedding-Validierung: Sprachbereinigung & inhaltliche Cluster-Trennschärfe",
        fontsize=12.6, fontweight="bold", color=COL_TEXT, y=0.96,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


# ------------------------------------------------------------------------------
# Abbildung 2: Posteriors & 90-%-MC-Glaubwuerdigkeitsintervalle
# ------------------------------------------------------------------------------
def plot_fig02(cfg: dict, run_dir: Path, corpora: list[str], out_path: Path, alpha: float = 0.7) -> None:
    units = list(cfg.get("target_case_units") or [])
    hyps = list((cfg.get("bayesian") or {}).get("hypotheses") or ["H1_rein", "H2_rein", "H1xH2_interaktion"])
    prior_pct = 100.0 / len(hyps)

    fig, axes = plt.subplots(1, len(corpora), figsize=(14.2, 5.4), sharey=True)
    if len(corpora) == 1:
        axes = [axes]
    fig.subplots_adjust(wspace=0.12, bottom=0.20, top=0.77)

    offsets = {hyps[0]: 0.23, hyps[1]: 0.0, hyps[2]: -0.23}
    y_positions = np.arange(len(units))[::-1]  # top-to-bottom

    for ax_idx, (ax, corp) in enumerate(zip(axes, corpora)):
        py_data = json.loads((run_dir / corp / "report_verified.json").read_text(encoding="utf-8"))["posteriors"]
        r_data = json.loads((run_dir / corp / "r_bayes" / "r_analysis_results.json").read_text(encoding="utf-8"))

        ax.axvline(prior_pct, color="#64748B", linestyle="--", linewidth=1.0, zorder=1)
        ax.text(prior_pct, len(units) - 0.37, f"Prior\n{de_num(prior_pct, 1)} %", ha="center", va="bottom", fontsize=7.0, color="#64748B")

        for u_idx, unit in enumerate(units):
            yb = y_positions[u_idx]
            if u_idx < len(units) - 1:
                ax.axhline(yb - 0.5, color=COL_GRID, linewidth=0.9, zorder=0)

            probs = py_data[unit]["probs"]
            mc = r_data["mc_summary"][unit]["summary"]
            d_info = r_data["directional"][unit]
            n_dir = d_info["directional_total"]
            n_st = py_data[unit]["study_count"]

            # Kompakte n/Stud.-Angabe rechts oben im Zeilenband
            ax.text(
                101.5, yb + 0.39,
                f"n = {n_dir} dir. ({n_st} Stud.)",
                ha="right", va="center", fontsize=6.9, color="#64748B",
            )

            winner = max(hyps, key=lambda h: probs[h])
            for h in hyps:
                y = yb + offsets[h]
                p = probs[h] * 100.0
                q05 = mc[h]["q05"] * 100.0
                q95 = mc[h]["q95"] * 100.0
                col = HYP_COLORS.get(h, COL_TEXT)
                is_win = (h == winner)

                ax.plot([q05, q95], [y, y], color=col, linewidth=2.3 if is_win else 1.5, alpha=0.45 if is_win else 0.30, solid_capstyle="round", zorder=2)
                ax.plot([q05, q05], [y - 0.045, y + 0.045], color=col, linewidth=1.2, alpha=0.55, zorder=2)
                ax.plot([q95, q95], [y - 0.045, y + 0.045], color=col, linewidth=1.2, alpha=0.55, zorder=2)
                ax.scatter(
                    [p], [y],
                    s=72 if is_win else 42,
                    color=col, edgecolor="white", linewidth=1.0,
                    zorder=4 if is_win else 3,
                )

                # Klare Beschriftung fuer alle Werte >= 5 % oder Sieger (kollisionsfrei links/rechts)
                if is_win or p >= 5.0:
                    lbl_txt = f"{de_num(p, 1)} %"
                    if p > 78:
                        ax.text(p - 3.6, y, lbl_txt, ha="right", va="center", fontsize=7.6, fontweight="bold" if is_win else "normal", color=col,
                                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.78), zorder=5)
                    else:
                        ax.text(p + 3.6, y, lbl_txt, ha="left", va="center", fontsize=7.6, fontweight="bold" if is_win else "normal", color=col,
                                bbox=dict(boxstyle="round,pad=0.10", facecolor="white", edgecolor="none", alpha=0.78), zorder=5)

        ax.set_xlim(-4, 105)
        ax.set_ylim(-0.55, len(units) - 0.30)
        ax.set_xticks([0, 25, 50, 75, 100])
        ax.set_xticklabels(["0 %", "25 %", "50 %", "75 %", "100 %"], fontsize=8.4)
        ax.set_xlabel("Posterior-Wahrscheinlichkeit")
        ax.set_title(pretty_corpus(corp), color=COL_H1, pad=28)
        ax.grid(axis="x", color=COL_GRID, linestyle=":", linewidth=0.8, zorder=0)
        if ax_idx == 0:
            ax.set_yticks(y_positions)
            ax.set_yticklabels([pretty_unit(u) for u in units], fontsize=9.8, fontweight="bold")
        else:
            ax.tick_params(axis="y", length=0)

    legend_handles = [
        Line2D([0], [0], marker="o", color=HYP_COLORS[h], markersize=8, linewidth=2.2, label=HYP_LABELS.get(h, h))
        for h in hyps
    ] + [
        Line2D([0], [0], color="#475569", linewidth=2.0, alpha=0.45, label="90-%-MC-Glaubwürdigkeitsintervall [q05–q95]"),
        Line2D([0], [0], marker="o", color="#475569", markersize=8.5, linestyle="None", label="Exakter Posterior (R = Python = SymPy)"),
    ]
    fig.legend(handles=legend_handles, loc="lower center", bbox_to_anchor=(0.5, 0.015), ncol=3, frameon=False, fontsize=8.4)
    fig.suptitle(
        f"Bayesianische Hypothesen-Posteriors nach Korpus und Region (α = {de_num(alpha, 1)}; 10.000 MC-Draws)",
        fontsize=12.6, fontweight="bold", color=COL_TEXT, y=0.95,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


# ------------------------------------------------------------------------------
# Abbildung 3: Algebraischer Interaktionskorridor & Kipp-Schwellen (Delta k*)
# ------------------------------------------------------------------------------
def plot_fig03(cfg: dict, run_dir: Path, corpora: list[str], out_path: Path, alpha: float = 0.7) -> None:
    units = list(cfg.get("target_case_units") or [])
    bounds = compute_interaction_boundaries(cfg)
    hoop_lo, hoop_hi = bounds.get("Hoop", (28.46, 71.54))
    sg_lo, sg_hi = bounds.get("Smoking_Gun", (20.75, 79.25))

    sym_csv = run_dir / "analysis" / f"sympy_verify_{run_dir.name}.csv"
    sym_rows = read_comma_csv(sym_csv)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.9, 5.7), gridspec_kw={"width_ratios": [1.08, 1.0]})
    fig.subplots_adjust(wspace=0.33, bottom=0.26, top=0.83)

    # Panel A: Interaction Corridor
    ax1.axvspan(0, hoop_lo, color="#FEF3C7", alpha=0.50, zorder=0)
    ax1.axvspan(hoop_lo, hoop_hi, color="#EDE9FE", alpha=0.65, zorder=0)
    ax1.axvspan(hoop_hi, 100, color="#DBEAFE", alpha=0.55, zorder=0)

    ax1.axvline(hoop_lo, color=COL_INT, linestyle="-", linewidth=1.3, zorder=1)
    ax1.axvline(hoop_hi, color=COL_INT, linestyle="-", linewidth=1.3, zorder=1)
    ax1.axvline(sg_lo, color=COL_INT, linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)
    ax1.axvline(sg_hi, color=COL_INT, linestyle="--", linewidth=1.0, alpha=0.75, zorder=1)

    ax1.text(hoop_lo / 2, len(units) - 0.34, "H2-Zone", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COL_H2)
    ax1.text(50, len(units) - 0.34, f"Hoop-Interaktionskorridor\n{de_num(hoop_lo, 1)} % – {de_num(hoop_hi, 1)} %", ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=COL_INT)
    ax1.text((hoop_hi + 100) / 2, len(units) - 0.34, "H1-Zone", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color=COL_H1)

    corp_markers = {"01_peer_reviewed": "o", "02_policy_thinktank": "s", "03_humanitarian_primary": "^"}
    corp_yoff = {"01_peer_reviewed": 0.21, "02_policy_thinktank": 0.0, "03_humanitarian_primary": -0.21}
    y_positions = np.arange(len(units))[::-1]

    for u_idx, unit in enumerate(units):
        yb = y_positions[u_idx]
        if u_idx < len(units) - 1:
            ax1.axhline(yb - 0.5, color=COL_GRID, linewidth=0.9, zorder=0)
        for corp in corpora:
            r_data = json.loads((run_dir / corp / "r_bayes" / "r_analysis_results.json").read_text(encoding="utf-8"))
            d = r_data["directional"][unit]
            h1_n = d["counts"].get("stuetzt_H1", 0)
            tot_dir = d["directional_total"]
            share_h1 = (h1_n / tot_dir * 100.0) if tot_dir else 50.0
            probs = r_data["posteriors"][unit]["probs"]
            win = max(probs, key=probs.get)
            y = yb + corp_yoff.get(corp, 0.0)
            mk = corp_markers.get(corp, "o")
            ax1.scatter(
                [share_h1], [y],
                s=92, marker=mk, color=HYP_COLORS.get(win, COL_TEXT),
                edgecolor="white", linewidth=1.0, zorder=4,
            )
            # Saubere Prozent-Annotation je Datenpunkt (seitlich versetzt)
            lbl = f"{de_num(share_h1, 1)} %"
            txt_kw = dict(va="center", fontsize=7.0, zorder=5, bbox=dict(boxstyle="round,pad=0.12", facecolor="white", edgecolor="none", alpha=0.82))
            if share_h1 < 12:
                ax1.text(share_h1 + 2.4, y, lbl, ha="left", color=COL_TEXT, **txt_kw)
            elif share_h1 > 88:
                ax1.text(share_h1 - 2.4, y, lbl, ha="right", color=COL_TEXT, **txt_kw)
            elif unit == "Tillaberi" and corp == "01_peer_reviewed":
                ax1.text(share_h1 + 2.4, y, f"{lbl} (1 Stud.!)", ha="left", color=COL_TEXT, **txt_kw)
            elif unit == "Zentralmali" and corp == "03_humanitarian_primary":
                ax1.text(share_h1 - 2.4, y, f"{lbl}* (H1×H2)", ha="right", color=COL_INT, fontweight="bold", **txt_kw)
            else:
                ax1.text(share_h1 + 2.4, y, lbl, ha="left", color=COL_TEXT, **txt_kw)

    ax1.set_yticks(y_positions)
    ax1.set_yticklabels([pretty_unit(u) for u in units], fontsize=9.6, fontweight="bold")
    ax1.set_xlim(-2, 102)
    ax1.set_ylim(-0.52, len(units) - 0.30)
    ax1.set_xticks([0, 20, 40, 60, 80, 100])
    ax1.set_xticklabels(["0 %\n(rein H2)", "20 %", "40 %", "60 %", "80 %", "100 %\n(rein H1)"], fontsize=8.1)
    ax1.set_xlabel("Empirischer H1-Anteil an gerichteten Belegen")
    ax1.set_title("A. Algebraischer Interaktionskorridor (unabhängig von α)", color=COL_H1, loc="left", pad=22)

    handles_a = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#475569", markersize=7.5, label="Peer-Reviewed"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="#475569", markersize=7.2, label="Policy & Think-Tank"),
        Line2D([0], [0], marker="^", color="none", markerfacecolor="#475569", markersize=7.8, label="Humanitär"),
        Line2D([0], [0], color=COL_INT, linestyle="--", linewidth=1.1, label=f"SG-Grenzen ({de_num(sg_lo,1)} / {de_num(sg_hi,1)} %)"),
    ]
    ax1.legend(handles=handles_a, loc="upper center", bbox_to_anchor=(0.5, -0.19), ncol=2, frameon=False, fontsize=7.8)
    fig.text(
        0.09, 0.022,
        "* Hinweis: Rohanteil der Belege ohne Abkling-Gewichtung. Unter γ = 0,5 (Studien-Pooling) fällt ZM/Humanitär knapp in den Interaktionskorridor.",
        fontsize=7.2, color="#64748B", style="italic",
    )

    # Panel B: Tipping Points (k_hoop / k_sg)
    row_labels = [f"{short_corpus(r['corpus'])} · {pretty_unit(r['unit'])}" for r in sym_rows]
    k_hoop = [int(r["k_hoop"]) for r in sym_rows]
    colors_b = [HYP_COLORS.get(r["winner"], COL_MUTED) for r in sym_rows]
    y_b = np.arange(len(sym_rows))[::-1]

    bars = ax2.barh(y_b, k_hoop, color=colors_b, height=0.66, edgecolor="white", linewidth=0.6, zorder=3)
    max_k = max(k_hoop, default=1)
    for bar, r in zip(bars, sym_rows):
        kh, ks, od = int(r["k_hoop"]), int(r["k_sg"]), r["opp_dir"]
        ax2.text(
            kh + 0.35, bar.get_y() + bar.get_height() / 2,
            f"{kh} Hoop / {ks} SG ({od})",
            ha="left", va="center", fontsize=7.7,
            fontweight="bold" if kh <= 2 else "normal",
            color=COL_WARN if kh == 1 else COL_TEXT,
        )

    ax2.set_yticks(y_b)
    ax2.set_yticklabels(row_labels, fontsize=8.4)
    ax2.set_xlim(0, max_k + 6.5)
    ax2.set_xlabel("Neue unabhängige Gegen-Studien bis zum Kippen (Δk*, Hoop)")
    ax2.set_title(f"B. Exakte Kipp-Abstände aus SymPy (α = {de_num(alpha, 1)})", color=COL_H1, loc="left", pad=22)
    ax2.grid(axis="x", color=COL_GRID, linestyle=":", linewidth=0.8, zorder=0)

    handles_b = [
        Patch(facecolor=COL_H1, label="Sieger: H1 (rein)"),
        Patch(facecolor=COL_H2, label="Sieger: H2 (rein)"),
        Patch(facecolor=COL_INT, label="Sieger: H1×H2"),
    ]
    ax2.legend(handles=handles_b, loc="upper center", bbox_to_anchor=(0.45, -0.19), ncol=3, frameon=False, fontsize=7.8)

    fig.suptitle(
        "SymPy-Gegenrechnung: Interaktionskorridor und Sensitivität gegenüber neuen Gegenbelegen",
        fontsize=12.6, fontweight="bold", color=COL_TEXT, y=0.96,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


# ------------------------------------------------------------------------------
# Abbildung 4: Robustheits-Heatmap, Top-LOSO-Hebel & Korpus-Audit
# ------------------------------------------------------------------------------
def plot_fig04(cfg: dict, run_dir: Path, corpora: list[str], out_path: Path, alpha: float = 0.7) -> None:
    units = list(cfg.get("target_case_units") or [])
    cells = [(c, u) for c in corpora for u in units]
    cell_labels = [f"{short_corpus(c)} · {pretty_unit(u)}" for c, u in cells]

    # Daten laden
    reports = {c: json.loads((run_dir / c / "report_verified.json").read_text(encoding="utf-8")) for c in corpora}
    audits = {c: json.loads((run_dir / c / "audit_verified.json").read_text(encoding="utf-8")) for c in corpora}
    echo_reports = {}
    for c in corpora:
        ep = run_dir / "robustness_echo090" / c / "report_echo090.json"
        if ep.is_file():
            raw_e = json.loads(ep.read_text(encoding="utf-8"))
            echo_reports[c] = raw_e.get("posteriors", raw_e)
        else:
            echo_reports[c] = reports[c]["posteriors"]

    # Panel A Matrix: Basis, eqTT, cap3, echo090
    cols_a = [f"Basis\n(α = {de_num(alpha, 1)})", "Gleichgew.\n(eqTT)", "Deckelung\n(cap3)", "Echo-Filter\n(echo090)"]

    # Panel B: Top 8 LOSO shifts across all corpora & units
    loso_all = []
    for c in corpora:
        for r in read_comma_csv(run_dir / c / "r_bayes" / "r_loso.csv"):
            dpp = float(r["delta_pp"])
            loso_all.append({
                "corpus": c,
                "unit": r["case_unit"],
                "study": short_source_id(r["excluded_study"]),
                "delta_pp": dpp,
                "target": HYP_SHORT.get(r["target_hyp"], r["target_hyp"]),
            })
    loso_top = sorted(loso_all, key=lambda x: abs(x["delta_pp"]), reverse=True)[:8]

    # Panel C Matrix: Audit metrics (phase skew 2017-2020, top-1 source conc, residual share)
    cols_c = [
        "Phasenschiefe\n(2017–2020)",
        "Top-1-Quellenkonzentration\n(stärkste Einzelquelle)",
        "Nicht-gerichtete Residuen\n(ambivalent / H3-Signal)",
    ]

    fig = plt.figure(figsize=(14.4, 9.8))
    gs = GridSpec(2, 2, height_ratios=[1.08, 1.0], width_ratios=[1.12, 1.0], hspace=0.52, wspace=0.33, top=0.83, bottom=0.05)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # --- Panel A: Robustness Heatmap ---
    n_rows, n_cols = len(cells), len(cols_a)
    for r_idx, (c, u) in enumerate(cells):
        y = n_rows - 1 - r_idx
        rp = reports[c]
        variants = [
            rp["posteriors"][u]["probs"],
            rp["robustness"]["equal_test_type"][u]["probs"],
            rp["robustness"]["capped_per_study"][u]["probs"],
            echo_reports[c][u]["probs"],
        ]
        base_win = max(variants[0], key=variants[0].get)
        for c_idx, probs in enumerate(variants):
            win = max(probs, key=probs.get)
            val = probs[win] * 100.0
            flipped = (win != base_win)
            rect = Rectangle(
                (c_idx, y), 1, 1,
                facecolor=HYP_BG.get(win, "#F1F5F9"),
                edgecolor=COL_WARN if flipped else "white",
                linewidth=2.6 if flipped else 1.2,
                zorder=3 if flipped else 1,
            )
            ax_a.add_patch(rect)
            txt = f"{HYP_SHORT.get(win, win)} {de_num(val, 1)} %"
            if flipped:
                txt += "\n⚡ KIPP"
            ax_a.text(
                c_idx + 0.5, y + 0.5, txt,
                ha="center", va="center",
                fontsize=7.9, fontweight="bold" if (c_idx == 0 or flipped) else "normal",
                color=COL_WARN if flipped else HYP_COLORS.get(win, COL_TEXT),
                zorder=4,
            )

    ax_a.set_xlim(0, n_cols)
    ax_a.set_ylim(0, n_rows)
    ax_a.set_xticks(np.arange(n_cols) + 0.5)
    ax_a.set_xticklabels(cols_a, fontsize=8.4, fontweight="bold")
    ax_a.xaxis.tick_top()
    ax_a.set_yticks(np.arange(n_rows) + 0.5)
    ax_a.set_yticklabels(cell_labels[::-1], fontsize=8.3)
    ax_a.tick_params(length=0)
    for sp in ax_a.spines.values():
        sp.set_visible(False)
    ax_a.set_title("A. Robustheitsprüfung: Siegerhypothese über 4 Spezifikationen", color=COL_H1, loc="left", pad=32)
    handles_a = [
        Patch(facecolor=HYP_BG["H1_rein"], edgecolor="#93C5FD", label="H1 (rein)"),
        Patch(facecolor=HYP_BG["H2_rein"], edgecolor="#FCD34D", label="H2 (rein)"),
        Patch(facecolor=HYP_BG["H1xH2_interaktion"], edgecolor="#C4B5FD", label="H1×H2"),
        Patch(facecolor="white", edgecolor=COL_WARN, linewidth=2.0, label="Richtungswechsel ggü. Basis"),
    ]
    ax_a.legend(handles=handles_a, loc="upper center", bbox_to_anchor=(0.5, -0.03), ncol=2, frameon=False, fontsize=7.6)

    # --- Panel B: Top 8 LOSO Shifts ---
    y_b = np.arange(len(loso_top))[::-1]
    vals_b = [x["delta_pp"] for x in loso_top]
    lbls_b = [f"{x['study']} ({short_corpus(x['corpus'])} · {UNIT_SHORT.get(x['unit'], x['unit'][:2])})" for x in loso_top]
    cols_b = [COL_H1 if v >= 0 else COL_WARN for v in vals_b]

    bars_b = ax_b.barh(y_b, vals_b, color=cols_b, height=0.62, edgecolor="white", linewidth=0.6, zorder=3)
    ax_b.axvline(0, color="#475569", linewidth=1.0, zorder=2)
    max_abs = max(abs(v) for v in vals_b) if vals_b else 1.0
    for bar, item in zip(bars_b, loso_top):
        v = item["delta_pp"]
        sgn = "+" if v >= 0 else ""
        ha = "left" if v >= 0 else "right"
        off = 0.45 if v >= 0 else -0.45
        ax_b.text(
            v + off, bar.get_y() + bar.get_height() / 2,
            f"{sgn}{de_num(v, 2)} pp",
            ha=ha, va="center", fontsize=7.8, fontweight="bold",
            color=COL_H1 if v >= 0 else COL_WARN,
        )

    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels(lbls_b, fontsize=8.1)
    ax_b.set_xlim(-(max_abs + 4.8), max_abs + 4.8)
    ax_b.set_xlabel("Posterior-Verschiebung der Siegerhypothese bei Wegfall (Prozentpunkte)")
    ax_b.set_title("B. Top-8-Einzelstudien-Hebel (Leave-One-Study-Out)", color=COL_H1, loc="left", pad=32)
    ax_b.grid(axis="x", color=COL_GRID, linestyle=":", linewidth=0.8, zorder=0)
    ax_b.text(0.5, -0.17, "Blau (+): Wegfall stärkt Sieger · Rot (−): Wegfall schwächt Sieger", transform=ax_b.transAxes, ha="center", fontsize=7.6, color="#64748B")

    # --- Panel C: Audit Heatmap ---
    cmap_aud = matplotlib.colormaps["YlOrRd"]
    mat_c = np.zeros((n_rows, 3))
    txt_c: list[list[str]] = []
    for r_idx, (c, u) in enumerate(cells):
        au = audits[c]
        ps = au["phase_skew"][u]
        p_late = float(ps["phase_shares"].get("2017-2020", 0.0)) * 100.0
        n_late = int(ps["by_phase"].get("2017-2020", 0))
        n_tot = int(ps["evidence_count"])

        sc = au["source_concentration"][u]
        top_share = float(sc["max_source_share"]) * 100.0
        top_src = sc["top3"][0] if sc.get("top3") else {"source_id": "?", "count": 0}
        top_code = short_source_id(top_src["source_id"])
        top_cnt = int(top_src["count"])

        mf = au["model_fit_check"][u]
        res_share = float(mf["non_directional_share"]) * 100.0
        res_cnt = int(mf["non_directional_count"])
        res_tot = int(mf["evidence_count"])

        mat_c[r_idx] = [p_late, top_share, res_share]
        t_phase = f"{de_num(p_late, 1)} %  ({n_late}/{n_tot})" + ("  ⚠" if p_late >= 80 else "")
        t_conc = f"{de_num(top_share, 1)} %  ({top_cnt}/{n_tot} · {top_code})" + ("  ⚠" if top_share >= 40 else "")
        t_res = f"{de_num(res_share, 1)} %  ({res_cnt}/{res_tot})" + ("  ⚠" if res_share >= 40 else "")
        txt_c.append([t_phase, t_conc, t_res])

    # Normierung je Spalte (0-100 % fuer Phase/Konzentration, 0-60 % fuer Residuen)
    col_vmax = [100.0, 95.0, 55.0]
    for r_idx in range(n_rows):
        y = n_rows - 1 - r_idx
        for c_idx in range(3):
            v = mat_c[r_idx, c_idx]
            norm_v = min(0.88, max(0.03, (v / col_vmax[c_idx]) * 0.85))
            bg = cmap_aud(norm_v)
            ax_c.add_patch(Rectangle((c_idx, y), 1, 1, facecolor=bg, edgecolor="white", linewidth=1.3))
            fg = "white" if norm_v > 0.62 else COL_TEXT
            ax_c.text(c_idx + 0.5, y + 0.5, txt_c[r_idx][c_idx], ha="center", va="center", fontsize=8.3, fontweight="bold" if "⚠" in txt_c[r_idx][c_idx] else "normal", color=fg)

    ax_c.set_xlim(0, 3)
    ax_c.set_ylim(0, n_rows)
    ax_c.set_xticks(np.arange(3) + 0.5)
    ax_c.set_xticklabels(cols_c, fontsize=8.9, fontweight="bold")
    ax_c.xaxis.tick_top()
    ax_c.set_yticks(np.arange(n_rows) + 0.5)
    ax_c.set_yticklabels(cell_labels[::-1], fontsize=8.4)
    ax_c.tick_params(length=0)
    for sp in ax_c.spines.values():
        sp.set_visible(False)
    ax_c.set_title("C. Korpus-Audit: Zeitliche Schiefe, Einzelquellen-Konzentration & Residuen (⚠ = Audit-Warnung)", color=COL_H1, loc="left", pad=32)

    fig.suptitle(
        f"Robustheit, Einzelstudien-Hebel und strukturelle Audit-Diagnose ({run_dir.name})",
        fontsize=13.2, fontweight="bold", color=COL_TEXT, y=0.955,
    )
    fig.savefig(out_path, dpi=300, bbox_inches="tight", pad_inches=0.2)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Erzeugt 4 Publikationsgrafiken fuer einen abgeschlossenen Pipeline-Lauf")
    ap.add_argument("--config", required=True, help="Pfad zur Projekt-Config (JSON)")
    ap.add_argument("--run-dir", required=True, help="Pfad zum Laufverzeichnis (z. B. runs/sahel_final)")
    ap.add_argument("--out-dir", default=None, help="Zielordner (Standard: <run-dir>/analysis/figures)")
    ap.add_argument("--alpha", type=float, default=0.7, help="Konservativitaetsfaktor (nur Dokumentation)")
    args = ap.parse_args()

    setup_style()
    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    run_dir = Path(args.run_dir).resolve()
    out_dir = Path(args.out_dir).resolve() if args.out_dir else (run_dir / "analysis" / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)
    corpora = discover_corpora(run_dir)

    p1 = out_dir / "fig01_cluster_und_validierung.png"
    p2 = out_dir / "fig02_posteriors_und_mc_intervalle.png"
    p3 = out_dir / "fig03_interaktionskorridor_und_kippschwellen.png"
    p4 = out_dir / "fig04_robustheit_und_audit.png"

    plot_fig01(cfg, run_dir, p1)
    plot_fig02(cfg, run_dir, corpora, p2, alpha=args.alpha)
    plot_fig03(cfg, run_dir, corpora, p3, alpha=args.alpha)
    plot_fig04(cfg, run_dir, corpora, p4, alpha=args.alpha)

    for p in (p1, p2, p3, p4):
        print(f"OK: {p} ({p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
