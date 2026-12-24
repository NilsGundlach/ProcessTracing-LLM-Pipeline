"""workbench.py — Themenunabhaengige interaktive HTML-Evidenz-Workbench.

Erweitert die Struktur von ``pipeline.blind_review`` zu einem durchsuch-,
filter-, sortier- und **editierbaren** Arbeitsblatt ueber *alle* verifizierten
Belege einer Studie (Konzeptbaum-Navigator, XAI-Einzelstimmen, vollstaendige
Aenderungsdokumentation / Audit-Trail, Freigabe-Workflow, lokales Auto-Save
sowie CSV-, Markdown-, Audit-Protokoll- und JSON-Export).

Zusaetzlich stellt ``apply_workbench_decisions()`` einen deterministischen
Rueckfluss bereit, der menschliche Freigaben, Ausschluesse und Feld-Korrekturen
samt Audit-Log in kuratierte Evidenz-JSONs fuer Python/R/SymPy ueberfuehrt.

Aufruf:
    python cli.py --config config/<study>.json workbench ^
      --corpus 01=runs/<run>/01/quorum2_verified.json ^
      --sources-dir ../Quellen ^
      --blind-review-csv runs/<run>/blind_review/blind_review_ausgefuellt.csv ^
      --output-dir runs/<run>/workbench
"""
from __future__ import annotations

import argparse
import csv
import collections
import json
import math
import re
from datetime import datetime, timezone
from pathlib import Path

from pipeline.blind_review import (
    derive_enums_from_config,
    find_md,
    find_pdf,
    index_sources,
    norm,
    parse_ambiguity_note,
    parse_xai_rationales,
    pretty_label,
    rel_url,
)
from pipeline.qa_checks import atomic_write_text, read_text_long
from pipeline.text_utils import normalize_quote

EDITABLE_FIELD_ORDER = (
    "region",
    "phase",
    "kante",
    "richtung",
    "testtyp",
    "quelle",
    "page",
    "zitat",
)


def _safe_json_for_script(obj: object) -> str:
    """Serialisiert JSON fuer sicheres Einbetten in HTML-<script>-Bloecke."""
    return (
        json.dumps(obj, ensure_ascii=False)
        .replace("</", "<\\/")
        .replace("\u2028", "\\u2028")
        .replace("\u2029", "\\u2029")
    )


def extract_context_cached(
    md_path: Path | None,
    quote: str,
    citation: str,
    text_cache: dict[Path, str],
) -> tuple[str, int | None]:
    """Wie ``extract_context_and_page``, jedoch mit In-Memory-Cache je Quelldatei."""
    if not md_path or not md_path.exists():
        return "", None
    txt = text_cache.get(md_path)
    if txt is None:
        txt = md_path.read_text(encoding="utf-8", errors="ignore")
        text_cache[md_path] = txt
    q_clean = re.sub(r"\s+", " ", quote).strip()
    pos = -1
    for probe_len in (70, 45, 28):
        probe = q_clean[:probe_len]
        if len(probe) < 18:
            continue
        pattern = r"\s+".join(re.escape(w) for w in probe.split()[:10])
        m = re.search(pattern, txt, flags=re.IGNORECASE)
        if m:
            pos = m.start()
            break
    page_num = None
    if pos != -1:
        pm = re.findall(
            r"\[(?:Originalseite|Page|Seite|PDF-Seite)\s+(\d+)\]",
            txt[:pos],
            flags=re.IGNORECASE,
        )
        if pm and int(pm[-1]) > 0:
            page_num = int(pm[-1])
        start = max(0, pos - 480)
        end = min(len(txt), pos + len(q_clean) + 480)
        snippet = re.sub(r"\s+", " ", txt[start:end].strip())
        snippet = ("… " if start > 0 else "") + snippet + (" …" if end < len(txt) else "")
    else:
        snippet = ""
    if page_num is None and citation:
        cm = re.search(r"\b(?:S\.|p\.|pp\.|Seite)\s*(\d+)\b", citation, flags=re.IGNORECASE)
        if cm and int(cm.group(1)) > 0:
            page_num = int(cm.group(1))
    return snippet, page_num


def compute_evidence_bayes_weights(cfg: dict, items: list[dict], alpha: float = 0.7) -> None:
    """Berechnet pro Beleg exakt Rang, Abklinggewicht (alpha*gamma^r) und WoE (dB).

    Entspricht exakt ``pipeline.bayes_3h`` / ``sympy_verify.py`` (inkl. Deduplizierung
    identischer Belegschluessel je Studie und Tie-Averaging).
    """
    b_cfg = cfg.get("bayesian") or {}
    hyps = list(b_cfg.get("hypotheses") or [])
    liks = b_cfg.get("likelihoods") or {}
    gamma = float(b_cfg.get("gamma_within_study", 0.5))
    target_units = set(cfg.get("target_case_units") or [])
    target_phases = set(cfg.get("target_phases") or [])

    h1 = hyps[0] if len(hyps) >= 1 else ""
    h2 = hyps[1] if len(hyps) >= 2 else ""
    hint = hyps[2] if len(hyps) >= 3 else ""
    h1_short = h1.split("_", 1)[0] if h1 else "H1"
    h2_short = h2.split("_", 1)[0] if h2 else "H2"

    # Standardwert (neutral / nicht-gerichtet / außerhalb Ziel-Scope)
    for it in items:
        it["bayes"] = {
            "rank": 0,
            "study_dir_total": 0,
            "eff_weight": 0.0,
            "woe_db": 0.0,
            "woe_vs_int_db": 0.0,
            "h1_label": h1_short,
            "h2_label": h2_short,
            "is_directional": False,
        }

    if len(hyps) < 2 or not liks:
        return

    groups: dict[tuple[str, str], list[tuple[tuple, dict, dict[str, float], float]]] = collections.defaultdict(list)
    seen_by_scope: dict[tuple[str, str], dict[tuple, tuple[dict, dict[str, float], float]]] = collections.defaultdict(dict)
    dup_items: dict[tuple[str, str, tuple], list[dict]] = collections.defaultdict(list)

    for it in items:
        unit = str(it.get("region") or "")
        phase = str(it.get("phase") or "")
        if target_units and unit not in target_units:
            continue
        if target_phases and phase not in target_phases:
            continue
        lk = f"{it.get('testtyp', '')}|{it.get('richtung', '')}"
        lmap = liks.get(lk)
        if not lmap:
            continue
        ll_vec = {h: math.log(float(lmap[h])) for h in hyps}
        span = max(ll_vec.values()) - min(ll_vec.values())
        if span <= 1e-12:
            continue
        sid = str(it.get("source_id") or "").strip() or str(it.get("quelle") or "").split(",", 1)[0].strip()
        scope = (str(it.get("korpus") or ""), unit)
        dkey = (
            sid,
            phase,
            str(it.get("source_node") or ""),
            str(it.get("target_node") or ""),
            str(it.get("testtyp") or ""),
            str(it.get("richtung") or ""),
            normalize_quote(str(it.get("zitat") or "")),
        )
        dup_items[(scope[0], scope[1], dkey)].append(it)
        prev = seen_by_scope[scope].get(dkey)
        if prev is None or span > prev[2]:
            seen_by_scope[scope][dkey] = (it, ll_vec, span)

    for scope, dmap in seen_by_scope.items():
        by_study: dict[str, list[tuple[tuple, dict, dict[str, float], float]]] = collections.defaultdict(list)
        for dkey, (it, ll_vec, span) in dmap.items():
            by_study[dkey[0]].append((dkey, it, ll_vec, span))
        groups[scope] = []
        for sid, s_items in sorted(by_study.items()):
            s_items.sort(
                key=lambda x: (
                    -x[3],
                    x[0][1],  # phase
                    x[0][4],  # test_type
                    x[0][2],  # source_node
                    x[0][3],  # target_node
                    tuple(sorted(x[2].items())),
                )
            )
            study_n = len(s_items)
            rank = 0
            idx = 0
            ln10 = math.log(10.0)
            while idx < study_n:
                tied = [s_items[idx]]
                nxt = idx + 1
                while nxt < study_n and math.isclose(s_items[nxt][3], s_items[idx][3], rel_tol=1e-12, abs_tol=1e-12):
                    tied.append(s_items[nxt])
                    nxt += 1
                mean_w = alpha * sum(gamma ** pos for pos in range(rank, rank + len(tied))) / len(tied)
                for dkey, rep_it, ll_vec, _span in tied:
                    woe_db = mean_w * 10.0 * (ll_vec[h1] - ll_vec[h2]) / ln10
                    woe_int = (mean_w * 10.0 * (ll_vec[h1] - ll_vec[hint]) / ln10) if hint else 0.0
                    rep_it["bayes"] = {
                        "rank": rank + 1,
                        "study_dir_total": study_n,
                        "eff_weight": round(mean_w, 4),
                        "woe_db": round(woe_db, 4),
                        "woe_vs_int_db": round(woe_int, 4),
                        "h1_label": h1_short,
                        "h2_label": h2_short,
                        "is_directional": True,
                    }
                    # Exakte Dubletten innerhalb derselben Studie erhalten 0 dB-Hinweis
                    for dup in dup_items[(scope[0], scope[1], dkey)]:
                        if dup is not rep_it:
                            dup["bayes"]["study_dir_total"] = study_n
                rank += len(tied)
                idx = nxt


def build_concept_tree_meta(cfg: dict) -> dict:
    """Leitet Konzeptbaum-Kanten und Knotendefinitionen dynamisch aus der Config ab."""
    coding_rules = cfg.get("coding_rules") or {}
    sg_edges = {tuple(e) for e in coding_rules.get("smoking_gun_edges", [])}
    hoop_edges = {tuple(e) for e in coding_rules.get("hoop_edges", [])}
    control_nodes = set(cfg.get("control_nodes") or [])
    outcome_nodes = set(cfg.get("outcome_nodes") or [])
    node_defs = cfg.get("node_definitions") or {}

    edges = []
    for idx, pair in enumerate(cfg.get("allowed_edges") or [], start=1):
        if len(pair) != 2:
            continue
        src, dst = str(pair[0]), str(pair[1])
        tup = (src, dst)
        if tup in sg_edges:
            rule_tag = "Smoking_Gun"
        elif tup in hoop_edges:
            rule_tag = "Hoop"
        else:
            rule_tag = ""
        edges.append({
            "index": idx,
            "edge": f"{src} -> {dst}",
            "source_node": src,
            "target_node": dst,
            "label": f"{pretty_label(src)} → {pretty_label(dst)}",
            "is_control": (src in control_nodes) or (dst in control_nodes),
            "is_outcome": dst in outcome_nodes,
            "rule_tag": rule_tag,
        })

    nodes = []
    seen_nodes: set[str] = set()
    for code in cfg.get("process_nodes") or []:
        c = str(code)
        seen_nodes.add(c)
        nd = node_defs.get(c) or {}
        nodes.append({
            "code": c,
            "label": pretty_label(c),
            "include": str(nd.get("include") or ""),
            "exclude": str(nd.get("exclude") or ""),
        })
    for c, nd in node_defs.items():
        if c not in seen_nodes:
            nodes.append({
                "code": str(c),
                "label": pretty_label(str(c)),
                "include": str((nd or {}).get("include") or ""),
                "exclude": str((nd or {}).get("exclude") or ""),
            })

    return {"edges": edges, "nodes": nodes}


def classify_consensus(
    note: str,
    rationales: list[dict],
    votes: list[dict],
) -> tuple[str, bool]:
    """Ordnet einen Beleg in Konsenskategorien und prueft auf Modellabweichungen."""
    n = (note or "").strip()
    if n.startswith("[Konsens:"):
        kind = "konsens"
    elif n.startswith("[Mehrheitskonsolidierung"):
        kind = "mehrheit"
    elif n.startswith("[Konflikt"):
        kind = "konflikt"
    else:
        kind = "einzel"

    has_diff = any("abweich" in (r.get("role") or "").lower() for r in rationales) or any(
        (v.get("field") or "") not in {"Konsens", "Quorum (Mehrheit)", "Nicht extrahiert"}
        for v in votes
    )
    return kind, has_diff


def load_blind_review_seed(csv_path: Path | None) -> dict[tuple[str, str], dict]:
    """Laedt abgeschlossene Blind-Review-Entscheidungen als optionalen Workbench-Seed."""
    if not csv_path or not csv_path.exists():
        return {}
    raw = csv_path.read_text(encoding="utf-8-sig")
    if not raw.strip():
        return {}
    reader = csv.DictReader(raw.splitlines(), delimiter=";")
    seed: dict[tuple[str, str], dict] = {}
    field_map = [
        ("region", "human_region", "llm_region"),
        ("phase", "human_phase", "llm_phase"),
        ("kante", "human_kante", "llm_kante"),
        ("richtung", "human_richtung", "llm_richtung"),
        ("testtyp", "human_testtyp", "llm_testtyp"),
    ]
    for row in reader:
        eid = (row.get("evidence_id") or "").strip()
        corp = (row.get("korpus") or "").strip()
        if not eid:
            continue
        h_reg = (row.get("human_region") or "").strip()
        h_ph = (row.get("human_phase") or "").strip()
        h_dir = (row.get("human_richtung") or "").strip()
        h_tt = (row.get("human_testtyp") or "").strip()
        if h_dir == "AUSSCHLIESSEN":
            status = "ausgeschlossen"
        elif h_reg and h_ph and h_dir and h_tt:
            status = "freigegeben"
        else:
            status = "offen"
        overrides: dict[str, str] = {}
        change_log: list[dict[str, str]] = []
        if status != "ausgeschlossen":
            for short_k, h_col, l_col in field_map:
                hv = (row.get(h_col) or "").strip()
                lv = (row.get(l_col) or "").strip()
                if hv and hv != lv:
                    overrides[short_k] = hv
                    change_log.append({
                        "ts": "",
                        "field": short_k,
                        "from": lv,
                        "to": hv,
                    })
        seed[(corp, eid)] = {
            "status": status,
            "seed_nr": (row.get("review_nr") or "").strip(),
            "notiz": (row.get("human_notiz") or "").strip(),
            "change_reason": (row.get("human_notiz") or "").strip() if overrides else "",
            "modified_at": "",
            "change_log": change_log,
            "overrides": overrides,
        }
    return seed


def _html_template() -> str:
    return r"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Evidenz-Workbench (__PROJECT_NAME__ · __ITEM_COUNT__ Belege)</title>
<style>
  :root {
    --blue:#004C97; --blue-light:#EEF4FA; --blue-mid:#BFDBFE;
    --border:#CBD5E1; --text:#1E293B; --muted:#64748B;
    --ok:#15803D; --ok-bg:#DCFCE7; --warn:#B45309; --warn-bg:#FEF3C7;
    --bad:#B91C1C; --bad-bg:#FEE2E2; --bg:#F1F5F9;
  }
  * { box-sizing: border-box; }
  body {
    font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif;
    background:var(--bg); color:var(--text); margin:0; padding:0 0 80px; line-height:1.48;
  }
  header {
    position:sticky; top:0; z-index:20; background:#fff;
    border-bottom:3px solid var(--blue); padding:10px 18px;
    box-shadow:0 2px 8px rgba(0,0,0,.07);
  }
  .head-inner { max-width:1200px; margin:0 auto; display:flex; flex-wrap:wrap; gap:9px; align-items:center; justify-content:space-between; }
  header h1 { font-size:15.8px; margin:0; color:var(--blue); }
  .sub { font-size:11.6px; color:var(--muted); margin-top:2px; }
  .save-status { font-size:11.5px; color:var(--ok); margin-top:2px; font-weight:600; min-height:15px; }
  .stats-row { display:flex; gap:6px; flex-wrap:wrap; align-items:center; }
  .stat-pill { font-size:11.8px; font-weight:700; padding:4px 9px; border-radius:99px; background:var(--blue-light); color:var(--blue); }
  .stat-pill.ok { background:var(--ok-bg); color:var(--ok); }
  .stat-pill.mod { background:#FEF3C7; color:#92400E; border:1px solid #F59E0B; }
  .stat-pill.warn { background:var(--warn-bg); color:var(--warn); }
  .stat-pill.bad { background:var(--bad-bg); color:var(--bad); }
  .actions { display:flex; gap:5px; flex-wrap:wrap; align-items:center; }
  button.btn {
    border:1px solid var(--border); background:#fff; color:var(--text);
    padding:5.5px 9.5px; border-radius:6px; cursor:pointer; font-size:11.8px; font-weight:500;
  }
  button.btn:hover { background:#F8FAFC; }
  button.btn-primary { background:var(--blue); border-color:var(--blue); color:#fff; }
  button.btn-primary:hover { background:#003C7A; }
  button.btn-ok { background:var(--ok); border-color:var(--ok); color:#fff; font-weight:600; }
  button.btn-ok:hover { background:#166534; }
  button.btn-mod-active { background:#FEF3C7; border-color:#D97706; color:#92400E; font-weight:700; }
  main { max-width:1200px; margin:16px auto; padding:0 16px; }
  .panel {
    background:#fff; border:1px solid var(--border); border-radius:10px;
    padding:14px 16px; margin-bottom:14px; box-shadow:0 1px 3px rgba(0,0,0,.04);
  }
  .panel-head { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:10px; }
  .panel-title { font-size:13.5px; font-weight:700; color:var(--blue); }
  .tree-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(255px, 1fr)); gap:8px; }
  .edge-tile {
    border:1px solid var(--border); background:#F8FAFC; border-radius:8px;
    padding:8px 10px; cursor:pointer; text-align:left; transition:border-color .15s, background .15s;
  }
  .edge-tile:hover { border-color:var(--blue); background:#F0F7FF; }
  .edge-tile.active { border-color:var(--blue); border-width:2px; background:var(--blue-light); }
  .edge-tile.control { border-style:dashed; }
  .edge-top { display:flex; justify-content:space-between; align-items:center; gap:6px; margin-bottom:3px; }
  .edge-num { font-size:11px; font-weight:700; color:#fff; background:var(--blue); padding:1px 6px; border-radius:99px; }
  .edge-tile.control .edge-num { background:#475569; }
  .edge-rule { font-size:10px; font-weight:700; padding:1px 6px; border-radius:99px; background:#E2E8F0; color:#334155; }
  .edge-rule.sg { background:#EDE9FE; color:#5B21B6; }
  .edge-rule.hoop { background:#DBEAFE; color:#1E40AF; }
  .edge-lbl { font-size:11.8px; font-weight:600; color:#0F172A; margin-bottom:5px; }
  .edge-meta { display:flex; gap:8px; flex-wrap:wrap; font-size:11px; color:var(--muted); }
  .edge-meta strong { color:var(--text); }
  .edge-meta .ok-txt { color:var(--ok); font-weight:700; }
  .defs-drawer { margin-top:10px; border-top:1px dashed var(--border); padding-top:9px; display:grid; grid-template-columns:repeat(auto-fill, minmax(280px, 1fr)); gap:8px; }
  .defs-drawer.hidden { display:none; }
  .def-item { background:#F8FAFC; border:1px solid #E2E8F0; border-radius:6px; padding:7px 9px; font-size:11.5px; }
  .def-item strong { color:var(--blue); }
  .toolbar-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(175px, 1fr)); gap:8px; align-items:end; }
  .search-wrap { grid-column:span 2; }
  @media (max-width:680px) { .search-wrap { grid-column:span 1; } }
  .f-label { display:block; font-size:10.5px; font-weight:700; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); margin-bottom:3px; }
  input[type="text"], input[type="search"], input[type="number"], select, textarea {
    width:100%; padding:6px 8px; border:1px solid var(--border);
    border-radius:6px; font-size:12.3px; background:#fff; color:var(--text); font-family:inherit;
  }
  textarea { resize:vertical; min-height:70px; line-height:1.45; }
  .toolbar-foot { display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-top:10px; padding-top:9px; border-top:1px solid #E2E8F0; }
  .pager { display:flex; align-items:center; gap:6px; flex-wrap:wrap; font-size:12px; color:var(--muted); }
  .card {
    background:#fff; border:1px solid var(--border); border-radius:10px;
    padding:15px 18px; margin-bottom:13px; box-shadow:0 1px 3px rgba(0,0,0,.04);
    border-left:5px solid #CBD5E1;
  }
  .card.st-freigegeben { border-left-color:var(--ok); }
  .card.st-zurueckgestellt { border-left-color:var(--warn); }
  .card.st-ausgeschlossen { border-left-color:var(--bad); opacity:.86; }
  .card-top { display:flex; justify-content:space-between; align-items:center; gap:8px; flex-wrap:wrap; margin-bottom:7px; }
  .top-left, .src-links { display:flex; gap:6px; align-items:center; flex-wrap:wrap; }
  .badge { background:var(--blue); color:#fff; font-weight:700; font-size:11.5px; padding:2px 8px; border-radius:99px; }
  .badge-soft { font-size:11px; font-weight:600; padding:2px 8px; border-radius:99px; background:#E2E8F0; color:#334155; }
  .badge-seed { background:#DCFCE7; color:#166534; }
  .badge-override { background:#FEF3C7; color:#92400E; border:1px solid #F59E0B; }
  .badge-dir-h1 { background:#DBEAFE; color:#1E40AF; }
  .badge-dir-h2 { background:#FFEDD5; color:#9A3412; }
  .badge-dir-amb { background:#F1F5F9; color:#475569; }
  .badge-dir-other { background:#EDE9FE; color:#5B21B6; }
  .badge-cons-ok { background:#DCFCE7; color:#166534; }
  .badge-cons-maj { background:#E0F2FE; color:#075985; }
  .badge-cons-diff { background:#FEF3C7; color:#92400E; }
  .badge-bayes { background:#F0FDF4; color:#166534; border:1px solid #BBF7D0; font-family:monospace; font-size:10.6px; }
  .badge-bayes-zero { background:#F8FAFC; color:#64748B; border:1px solid #E2E8F0; font-size:10.6px; }
  .badge-match-lex { background:#F1F5F9; color:#334155; }
  .badge-match-emb { background:#EDE9FE; color:#5B21B6; border:1px solid #C4B5FD; }
  .meta-id { font-size:11.2px; color:var(--muted); font-family:monospace; }
  .meta-badges { display:flex; gap:5px; flex-wrap:wrap; margin-bottom:7px; }
  a.doc-link {
    text-decoration:none; font-size:11.6px; font-weight:600; padding:3px 8px;
    border-radius:5px; border:1px solid var(--blue-mid); background:var(--blue-light); color:var(--blue);
  }
  a.doc-link.md { border-color:var(--border); background:#F8FAFC; color:#334155; }
  .src { font-size:12.6px; font-weight:600; color:#334155; margin-bottom:6px; }
  blockquote {
    margin:0 0 9px; padding:10px 14px; background:#F8FAFC; border-left:3px solid #94A3B8;
    border-radius:4px; font-size:14px; line-height:1.52; color:#0F172A;
  }
  mark { background:#FEF08A; color:#0F172A; padding:0 1px; border-radius:2px; }
  .diff-box {
    margin:0 0 9px; padding:9px 12px; background:#FFFBEB;
    border:1px solid #F59E0B; border-left:4px solid #D97706; border-radius:6px; font-size:12px;
  }
  .diff-head { display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; font-weight:700; color:#92400E; margin-bottom:5px; }
  .diff-list { margin:0; padding-left:16px; color:#451A03; }
  .diff-list li { margin-bottom:2px; }
  .diff-old { color:#B91C1C; text-decoration:line-through; background:#FEE2E2; padding:0 4px; border-radius:3px; }
  .diff-new { color:#166534; font-weight:700; background:#DCFCE7; padding:0 4px; border-radius:3px; }
  .diff-reason { margin-top:5px; padding-top:4px; border-top:1px dashed #FCD34D; color:#78350F; }
  .diff-warn { margin-top:5px; color:#B45309; font-weight:600; }
  .ctx-box { margin:0 0 9px; padding:9px 12px; background:#FFFBEB; border:1px solid #FDE68A; border-radius:6px; font-size:12.3px; color:#451A03; }
  .ctx-box.hidden, .edit-drawer.hidden { display:none; }
  .action-bar { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; padding:7px 0; border-top:1px dashed var(--border); border-bottom:1px dashed var(--border); margin-bottom:9px; }
  .status-pills { display:flex; gap:5px; flex-wrap:wrap; }
  .s-pill { border:1px solid var(--border); background:#fff; color:var(--text); padding:4px 9px; border-radius:99px; cursor:pointer; font-size:11.8px; font-weight:500; }
  .s-pill.active-ok { background:var(--ok); border-color:var(--ok); color:#fff; font-weight:700; }
  .s-pill.active-warn { background:var(--warn); border-color:var(--warn); color:#fff; font-weight:700; }
  .s-pill.active-bad { background:var(--bad); border-color:var(--bad); color:#fff; font-weight:700; }
  .s-pill.active-open { background:#475569; border-color:#475569; color:#fff; font-weight:700; }
  .edit-drawer { background:#F8FAFC; border:1.5px solid #94A3B8; border-radius:8px; padding:11px 13px; margin-bottom:9px; }
  .edit-title { font-size:12.2px; font-weight:700; color:var(--blue); margin-bottom:7px; display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:6px; }
  .edit-grid { display:grid; grid-template-columns:repeat(auto-fill, minmax(185px, 1fr)); gap:8px; margin-bottom:8px; }
  .edit-row-src { display:grid; grid-template-columns:2.4fr 0.7fr; gap:8px; margin-bottom:8px; }
  .edit-row-2 { display:grid; grid-template-columns:1fr 2fr; gap:8px; margin-top:8px; }
  @media (max-width:680px) { .edit-row-2, .edit-row-src { grid-template-columns:1fr; } }
  .edit-actions { display:flex; justify-content:space-between; align-items:center; flex-wrap:wrap; gap:8px; margin-top:9px; padding-top:8px; border-top:1px dashed var(--border); }
  .change-log-details { margin-top:8px; font-size:11.4px; color:#334155; }
  .change-log-details summary { cursor:pointer; font-weight:600; color:#475569; }
  .xai-box { background:var(--blue-light); border:1px solid var(--blue-mid); border-radius:7px; padding:10px 13px; font-size:12.3px; }
  .xai-head { display:flex; justify-content:space-between; flex-wrap:wrap; gap:6px; margin-bottom:6px; font-size:12px; }
  .xai-title { font-weight:700; margin:6px 0 4px; color:#0F172A; }
  .xai-list { display:flex; flex-direction:column; gap:5px; margin:0 0 7px; }
  .xai-item { background:#fff; border-left:3.5px solid var(--blue); padding:6.5px 10px; border-radius:4px; font-size:12.2px; }
  .xai-item.diff { border-left-color:#D97706; background:#FFFBEB; }
  .xai-item.missing { border-left:3px dashed #94A3B8; background:#F8FAFC; color:#475569; }
  .xai-badge { display:inline-block; font-size:10px; font-weight:700; padding:1px 7px; border-radius:99px; margin-left:6px; background:#DBEAFE; color:#1E40AF; }
  .xai-item.diff .xai-badge { background:#FDE68A; color:#92400E; }
  .xai-item.missing .xai-badge { background:#E2E8F0; color:#475569; }
  .votes-list { margin:4px 0 0; padding-left:18px; font-size:11.8px; color:#334155; }
  .user-tags-row { font-size:11.6px; color:#334155; margin-bottom:7px; }
  .empty-state { background:#fff; border:1px dashed var(--border); border-radius:10px; padding:28px; text-align:center; color:var(--muted); }
  .muted { color:var(--muted); font-size:11.8px; }
</style>
</head>
<body>
<header>
  <div class="head-inner">
    <div>
      <h1>Evidenz-Workbench (__PROJECT_NAME__ · __ITEM_COUNT__ Belege)</h1>
      <div class="sub">Prüfen, <strong>Modifizieren mit lückenlosem Änderungsprotokoll</strong> &amp; Freigeben für reproduzierbares Process Tracing</div>
      <div class="save-status" id="save-status"></div>
    </div>
    <div class="stats-row">
      <span class="stat-pill" id="stat-shown">Angezeigt: 0</span>
      <span class="stat-pill ok" id="stat-ok">✓ 0</span>
      <span class="stat-pill mod" id="stat-mod">✎ 0</span>
      <span class="stat-pill warn" id="stat-warn">⏸ 0</span>
      <span class="stat-pill bad" id="stat-bad">✗ 0</span>
    </div>
    <div class="actions">
      <button class="btn" id="btn-import">CSV laden</button>
      <input type="file" id="file-import" accept=".csv" style="display:none">
      <button class="btn btn-primary" id="btn-export-csv">CSV speichern</button>
      <button class="btn" id="btn-export-audit">Änderungsprotokoll (.md)</button>
      <button class="btn" id="btn-export-md">Markdown-Exzerpt</button>
      <button class="btn" id="btn-export-json">JSON-Freigabe</button>
      <button class="btn" id="btn-reset">Zurücksetzen</button>
    </div>
  </div>
</header>
<main>
  <section class="panel" id="concept-panel">
    <div class="panel-head">
      <span class="panel-title">Konzeptbaum-Navigator (Kausalkette anklicken zum Filtern)</span>
      <div style="display:flex;gap:6px;flex-wrap:wrap;">
        <button class="btn" id="btn-toggle-defs">Knoten-Definitionen</button>
        <button class="btn" id="btn-clear-edge">Alle Kanten</button>
      </div>
    </div>
    <div class="tree-grid" id="tree-grid"></div>
    <div class="defs-drawer hidden" id="defs-drawer"></div>
  </section>

  <section class="panel">
    <div class="toolbar-grid">
      <div class="search-wrap">
        <label class="f-label" for="f-search">Volltextsuche (Zitat, Quelle, Begründung, Kontext, Notiz, Grund, Tags)</label>
        <input type="search" id="f-search" placeholder="Suchbegriff eingeben …">
      </div>
      <div><label class="f-label" for="f-corpus">Korpus</label><select id="f-corpus"></select></div>
      <div><label class="f-label" for="f-region">Region</label><select id="f-region"></select></div>
      <div><label class="f-label" for="f-phase">Phase</label><select id="f-phase"></select></div>
      <div><label class="f-label" for="f-source-node">Startknoten</label><select id="f-source-node"></select></div>
      <div><label class="f-label" for="f-target-node">Zielknoten</label><select id="f-target-node"></select></div>
      <div><label class="f-label" for="f-edge">Kante</label><select id="f-edge"></select></div>
      <div><label class="f-label" for="f-direction">Richtung</label><select id="f-direction"></select></div>
      <div><label class="f-label" for="f-testtype">Testtyp</label><select id="f-testtype"></select></div>
      <div><label class="f-label" for="f-source">Quelle</label><select id="f-source"></select></div>
      <div><label class="f-label" for="f-status">Freigabe-Status</label><select id="f-status">
        <option value="">Alle Status</option>
        <option value="offen">Offen</option>
        <option value="freigegeben">✓ Freigegeben</option>
        <option value="zurueckgestellt">⏸ Zurückgestellt</option>
        <option value="ausgeschlossen">✗ Ausgeschlossen</option>
      </select></div>
      <div><label class="f-label" for="f-modified">Modifikation</label><select id="f-modified">
        <option value="">Alle</option>
        <option value="unmodified">Unverändert (KI-Stand)</option>
        <option value="modified">✎ Vom Menschen modifiziert</option>
        <option value="modified_no_reason">⚠ Modifiziert ohne Begründung</option>
      </select></div>
      <div><label class="f-label" for="f-consensus">Konsens / Abweichung</label><select id="f-consensus">
        <option value="">Alle</option>
        <option value="konsens">Voller Konsens</option>
        <option value="mehrheit">Mehrheitskonsolidierung</option>
        <option value="with_diff">Mit Modell-Abweichung</option>
        <option value="konflikt">Konflikt</option>
      </select></div>
      <div><label class="f-label" for="f-match">Cluster-Match</label><select id="f-match">
        <option value="">Alle</option>
        <option value="lex">Lexikalisch (Lex)</option>
        <option value="embed">Embedding (Embed)</option>
        <option value="hybrid">Hybrid</option>
      </select></div>
      <div><label class="f-label" for="f-sort">Sortierung</label><select id="f-sort">
        <option value="concept">Konzeptbaum-Kette (Standard)</option>
        <option value="bayes_abs">Bayes-Gewicht (höchstes |dB| zuerst)</option>
        <option value="source">Quelle A→Z &amp; Seite</option>
        <option value="corpus_region">Korpus → Region → Phase</option>
        <option value="testtype">Testtyp (Smoking_Gun zuerst)</option>
        <option value="status_open">Status (Offen zuerst)</option>
        <option value="status_ok">Status (Freigegeben zuerst)</option>
        <option value="id">Beleg-ID</option>
      </select></div>
    </div>
    <div class="toolbar-foot">
      <div class="pager" id="pager-top"></div>
      <div style="display:flex;gap:8px;align-items:center;flex-wrap:wrap;">
        <label class="muted" for="f-pagesize">Pro Seite:</label>
        <select id="f-pagesize" style="width:auto;">
          <option value="25">25</option>
          <option value="50" selected>50</option>
          <option value="100">100</option>
          <option value="all">Alle</option>
        </select>
        <button class="btn" id="btn-reset-filters">Alle Filter zurücksetzen</button>
      </div>
    </div>
  </section>

  <div id="cards"></div>
  <div class="panel" style="display:flex;justify-content:center;" id="pager-bottom-wrap">
    <div class="pager" id="pager-bottom"></div>
  </div>
</main>
<script>
const ITEMS = __ITEMS_JSON__;
const ENUMS = __ENUMS_JSON__;
const CONCEPT = __CONCEPT_JSON__;
const PROJECT_NAME = __PROJECT_JSON__;
const STORE_KEY = __STORE_KEY_JSON__;

const VALID_STATUS = new Set(["offen", "freigegeben", "zurueckgestellt", "ausgeschlossen"]);
const FIELD_ORDER = ["region", "phase", "kante", "richtung", "testtyp", "quelle", "page", "zitat"];
const FIELD_LABELS = {
  region: "Region",
  phase: "Phase",
  kante: "Kante",
  richtung: "Richtung",
  testtyp: "Testtyp",
  quelle: "Quelle / Zitierweise",
  page: "Seite",
  zitat: "Zitat"
};

let state = {};
let uiOpen = {};
let savedFileHandle = null;
let page = 1;
let searchTimer = null;
let lastFiltered = [];

const esc = s => String(s ?? "")
  .replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
const setStatus = m => { document.getElementById("save-status").textContent = m; };
const pretty = code => String(code ?? "").replace(/_/g," ").replace("stuetzt ","Stützt ").replace(" -> "," → ");
const normVal = (field, v) => {
  if (v === null || v === undefined) return "";
  const s = String(v).trim();
  if (field === "page") return s === "0" ? "" : s;
  return s;
};
const fmtTs = iso => {
  if (!iso) return "";
  const d = new Date(iso);
  if (Number.isNaN(d.getTime())) return iso;
  return d.toLocaleString("de-DE", { dateStyle: "short", timeStyle: "short" });
};
const trunc = (s, n=120) => {
  const t = String(s ?? "");
  return t.length > n ? t.slice(0, n) + "…" : t;
};

function initState() {
  let loaded = {};
  try { loaded = JSON.parse(localStorage.getItem(STORE_KEY) || "{}") || {}; } catch (_) { loaded = {}; }
  state = {};
  let seeded = 0;
  ITEMS.forEach(it => {
    if (Object.prototype.hasOwnProperty.call(loaded, it.uid)) {
      state[it.uid] = loaded[it.uid] || {};
    } else if (it.seed) {
      state[it.uid] = {
        status: VALID_STATUS.has(it.seed.status) ? it.seed.status : "offen",
        notiz: it.seed.notiz || "",
        change_reason: it.seed.change_reason || "",
        modified_at: it.seed.modified_at || "",
        change_log: Array.isArray(it.seed.change_log) ? it.seed.change_log : [],
        tags: "",
        overrides: Object.assign({}, it.seed.overrides || {}),
        seed_nr: it.seed.seed_nr || ""
      };
      seeded++;
    }
  });
  Object.keys(loaded).forEach(k => { if (!Object.prototype.hasOwnProperty.call(state, k)) state[k] = loaded[k]; });
  if (seeded > 0) persistState(false);
}

function persistState(showMsg=false) {
  try { localStorage.setItem(STORE_KEY, JSON.stringify(state)); } catch (_) {}
  if (showMsg) setStatus("Gespeichert (" + new Date().toLocaleTimeString("de-DE") + ")");
}

function getSt(uid) {
  const s = state[uid] || {};
  return {
    status: VALID_STATUS.has(s.status) ? s.status : "offen",
    notiz: s.notiz || "",
    change_reason: s.change_reason || "",
    modified_at: s.modified_at || "",
    change_log: Array.isArray(s.change_log) ? s.change_log : [],
    tags: s.tags || "",
    overrides: s.overrides || {},
    seed_nr: s.seed_nr || ""
  };
}

function eff(it, field) {
  const s = getSt(it.uid);
  const ov = s.overrides[field];
  if (ov !== undefined && ov !== null && String(ov) !== "") return ov;
  return it[field];
}

function effEdgeNodes(it) {
  const k = String(eff(it, "kante") || "");
  if (k.includes(" -> ")) {
    const parts = k.split(" -> ");
    return { src: parts[0].trim(), dst: parts[1].trim() };
  }
  return { src: it.source_node, dst: it.target_node };
}

function getModifiedFields(it, sObj=null) {
  const s = sObj || getSt(it.uid);
  const diffs = [];
  FIELD_ORDER.forEach(field => {
    const ov = normVal(field, s.overrides[field]);
    if (!ov) return;
    const orig = normVal(field, it[field]);
    if (ov !== orig) {
      diffs.push({
        field,
        label: FIELD_LABELS[field] || field,
        llm_val: orig,
        human_val: ov
      });
    }
  });
  return diffs;
}

function recordOverride(uid, field, rawVal) {
  const it = ITEMS.find(x => x.uid === uid);
  if (!it) return false;
  const cur = getSt(uid);
  const orig = normVal(field, it[field]);
  const prevEff = normVal(field, eff(it, field));
  const nextClean = normVal(field, rawVal);
  const nextEff = (nextClean === "" || nextClean === orig) ? orig : nextClean;
  if (prevEff === nextEff) return false;

  const ov = Object.assign({}, cur.overrides);
  if (nextEff === orig) delete ov[field];
  else ov[field] = nextClean;

  const ts = new Date().toISOString();
  const log = cur.change_log.slice();
  log.push({ ts, field, from: prevEff, to: nextEff });
  state[uid] = Object.assign({}, cur, {
    overrides: ov,
    modified_at: ts,
    change_log: log
  });
  persistState(true);
  return true;
}

function revertOverrides(uid) {
  const it = ITEMS.find(x => x.uid === uid);
  if (!it) return;
  const cur = getSt(uid);
  const diffs = getModifiedFields(it, cur);
  if (!diffs.length) return;
  const ts = new Date().toISOString();
  const log = cur.change_log.slice();
  diffs.forEach(d => log.push({ ts, field: d.field, from: d.human_val, to: d.llm_val + " (wiederhergestellt)" }));
  state[uid] = Object.assign({}, cur, {
    overrides: {},
    modified_at: ts,
    change_log: log
  });
  persistState(true);
  setStatus("↺ KI-Originalwerte wiederhergestellt (" + it.id + ")");
}

function highlight(text, q) {
  const raw = String(text ?? "");
  if (!q) return esc(raw);
  const toks = q.split(/\s+/).filter(t => t.length >= 2);
  if (!toks.length) return esc(raw);
  const re = new RegExp("(" + toks.map(t => t.replace(/[.*+?^${}()|[\]\\]/g, "\\$&")).join("|") + ")", "gi");
  return raw.split(re).map((part, i) => (i % 2 === 1) ? `<mark>${esc(part)}</mark>` : esc(part)).join("");
}

function fillSelect(id, allLabel, options) {
  const el = document.getElementById(id);
  const prev = el.value;
  el.innerHTML = `<option value="">${esc(allLabel)}</option>` + options.map(([v, l]) => `<option value="${esc(v)}">${esc(l)}</option>`).join("");
  if ([...el.options].some(o => o.value === prev)) el.value = prev;
}

function populateDropdowns() {
  const countBy = fn => {
    const m = new Map();
    ITEMS.forEach(it => { const k = fn(it); if (k) m.set(k, (m.get(k) || 0) + 1); });
    return [...m.entries()].sort((a, b) => a[0].localeCompare(b[0], "de"));
  };
  fillSelect("f-corpus", "Alle Korpi", countBy(it => it.korpus).map(([k, n]) => [k, `${k} (${n})`]));
  fillSelect("f-region", "Alle Regionen", countBy(it => eff(it, "region")).map(([k, n]) => [k, `${pretty(k)} (${n})`]));
  fillSelect("f-phase", "Alle Phasen", countBy(it => eff(it, "phase")).map(([k, n]) => [k, `${pretty(k)} (${n})`]));
  fillSelect("f-source-node", "Alle Startknoten", countBy(it => effEdgeNodes(it).src).map(([k, n]) => [k, `${pretty(k)} (${n})`]));
  fillSelect("f-target-node", "Alle Zielknoten", countBy(it => effEdgeNodes(it).dst).map(([k, n]) => [k, `${pretty(k)} (${n})`]));
  fillSelect("f-edge", "Alle Kanten", CONCEPT.edges.map(e => {
    const n = ITEMS.filter(it => eff(it, "kante") === e.edge).length;
    return [e.edge, `#${e.index} ${e.label} (${n})`];
  }));
  fillSelect("f-direction", "Alle Richtungen", countBy(it => eff(it, "richtung")).map(([k, n]) => [k, `${pretty(k)} (${n})`]));
  fillSelect("f-testtype", "Alle Testtypen", countBy(it => eff(it, "testtyp")).map(([k, n]) => [k, `${pretty(k)} (${n})`]));
  const srcCounts = countBy(it => it.source_id || eff(it, "quelle"));
  fillSelect("f-source", `Alle Quellen (${srcCounts.length})`, srcCounts.map(([k, n]) => [k, `${k.slice(0, 58)}${k.length > 58 ? "…" : ""} (${n})`]));
}

function getFilters() {
  return {
    q: document.getElementById("f-search").value.trim().toLowerCase(),
    corpus: document.getElementById("f-corpus").value,
    region: document.getElementById("f-region").value,
    phase: document.getElementById("f-phase").value,
    srcNode: document.getElementById("f-source-node").value,
    dstNode: document.getElementById("f-target-node").value,
    edge: document.getElementById("f-edge").value,
    dir: document.getElementById("f-direction").value,
    tt: document.getElementById("f-testtype").value,
    source: document.getElementById("f-source").value,
    status: document.getElementById("f-status").value,
    mod: document.getElementById("f-modified").value,
    cons: document.getElementById("f-consensus").value,
    match: document.getElementById("f-match").value,
    sort: document.getElementById("f-sort").value,
    pageSize: document.getElementById("f-pagesize").value,
  };
}

function filterItems(f) {
  const toks = f.q ? f.q.split(/\s+/).filter(Boolean) : [];
  return ITEMS.filter(it => {
    const s = getSt(it.uid);
    const kante = eff(it, "kante");
    const en = effEdgeNodes(it);
    const diffs = getModifiedFields(it, s);
    if (f.corpus && it.korpus !== f.corpus) return false;
    if (f.region && eff(it, "region") !== f.region) return false;
    if (f.phase && eff(it, "phase") !== f.phase) return false;
    if (f.srcNode && en.src !== f.srcNode) return false;
    if (f.dstNode && en.dst !== f.dstNode) return false;
    if (f.edge && kante !== f.edge) return false;
    if (f.dir && eff(it, "richtung") !== f.dir) return false;
    if (f.tt && eff(it, "testtyp") !== f.tt) return false;
    if (f.source && (it.source_id || eff(it, "quelle")) !== f.source) return false;
    if (f.status && s.status !== f.status) return false;
    if (f.mod === "unmodified" && diffs.length > 0) return false;
    if (f.mod === "modified" && diffs.length === 0) return false;
    if (f.mod === "modified_no_reason" && (diffs.length === 0 || s.change_reason.trim().length > 0)) return false;
    if (f.cons === "konsens" && it.consensus !== "konsens") return false;
    if (f.cons === "mehrheit" && it.consensus !== "mehrheit") return false;
    if (f.cons === "konflikt" && it.consensus !== "konflikt") return false;
    if (f.cons === "with_diff" && !it.has_diff) return false;
    if (f.match) {
      const mt = String(it.match_type || "").toLowerCase();
      if (f.match === "lex" && !mt.startsWith("lex")) return false;
      if (f.match === "embed" && !mt.startsWith("embed")) return false;
      if (f.match === "hybrid" && !mt.startsWith("hybrid")) return false;
    }
    if (toks.length) {
      const hay = (
        eff(it, "zitat") + " " + it.zitat + " " +
        eff(it, "quelle") + " " + it.quelle + " " +
        it.source_id + " " + it.id + " " + it.rationale + " " +
        it.context + " " + s.notiz + " " + s.change_reason + " " + s.tags
      ).toLowerCase();
      if (!toks.every(t => hay.includes(t))) return false;
    }
    return true;
  });
}

function sortItems(arr, sortKey) {
  const stOrderOpen = { offen: 0, zurueckgestellt: 1, freigegeben: 2, ausgeschlossen: 3 };
  const stOrderOk = { freigegeben: 0, offen: 1, zurueckgestellt: 2, ausgeschlossen: 3 };
  const out = arr.slice();
  const edgeIdxOf = it => {
    const k = eff(it, "kante");
    const found = CONCEPT.edges.find(e => e.edge === k);
    return found ? found.index : 999;
  };
  out.sort((a, b) => {
    if (sortKey === "bayes_abs") {
      const ba = Math.abs((a.bayes && a.bayes.woe_db) || 0);
      const bb = Math.abs((b.bayes && b.bayes.woe_db) || 0);
      return (bb - ba) || (edgeIdxOf(a) - edgeIdxOf(b)) || a.id.localeCompare(b.id);
    }
    if (sortKey === "source") {
      return (String(eff(a,"quelle") || "")).localeCompare(String(eff(b,"quelle") || ""), "de") || ((parseInt(eff(a,"page"),10) || 99999) - (parseInt(eff(b,"page"),10) || 99999)) || a.id.localeCompare(b.id);
    }
    if (sortKey === "corpus_region") {
      return a.korpus.localeCompare(b.korpus) || eff(a,"region").localeCompare(eff(b,"region")) || eff(a,"phase").localeCompare(eff(b,"phase")) || (edgeIdxOf(a) - edgeIdxOf(b)) || a.id.localeCompare(b.id);
    }
    if (sortKey === "testtype") {
      const ra = eff(a,"testtyp") === "Smoking_Gun" ? 0 : 1;
      const rb = eff(b,"testtyp") === "Smoking_Gun" ? 0 : 1;
      return (ra - rb) || (edgeIdxOf(a) - edgeIdxOf(b)) || a.id.localeCompare(b.id);
    }
    if (sortKey === "status_open") {
      return (stOrderOpen[getSt(a.uid).status] - stOrderOpen[getSt(b.uid).status]) || (edgeIdxOf(a) - edgeIdxOf(b)) || a.uid.localeCompare(b.uid);
    }
    if (sortKey === "status_ok") {
      return (stOrderOk[getSt(a.uid).status] - stOrderOk[getSt(b.uid).status]) || (edgeIdxOf(a) - edgeIdxOf(b)) || a.uid.localeCompare(b.uid);
    }
    if (sortKey === "id") {
      return a.id.localeCompare(b.id) || a.korpus.localeCompare(b.korpus);
    }
    return (edgeIdxOf(a) - edgeIdxOf(b)) || eff(a,"region").localeCompare(eff(b,"region")) || eff(a,"phase").localeCompare(eff(b,"phase")) || (a.source_id || "").localeCompare(b.source_id || "") || a.uid.localeCompare(b.uid);
  });
  return out;
}

function renderStatsAndTree(filtered, f) {
  let ok = 0, mod = 0, warn = 0, bad = 0;
  ITEMS.forEach(it => {
    const s = getSt(it.uid);
    if (s.status === "freigegeben") ok++;
    else if (s.status === "zurueckgestellt") warn++;
    else if (s.status === "ausgeschlossen") bad++;
    if (getModifiedFields(it, s).length > 0) mod++;
  });
  document.getElementById("stat-shown").textContent = `Angezeigt: ${filtered.length} / ${ITEMS.length}`;
  document.getElementById("stat-ok").textContent = `✓ ${ok}`;
  document.getElementById("stat-mod").textContent = `✎ ${mod}`;
  document.getElementById("stat-warn").textContent = `⏸ ${warn}`;
  document.getElementById("stat-bad").textContent = `✗ ${bad}`;

  const grid = document.getElementById("tree-grid");
  grid.innerHTML = CONCEPT.edges.map(e => {
    const allEdge = ITEMS.filter(it => eff(it, "kante") === e.edge);
    const fltEdge = filtered.filter(it => eff(it, "kante") === e.edge);
    const okEdge = allEdge.filter(it => getSt(it.uid).status === "freigegeben").length;
    const dirs = {};
    allEdge.forEach(it => {
      const d = eff(it, "richtung").replace(/^stuetzt_/, "").replace(/^ambivalent_.*/, "amb.");
      dirs[d] = (dirs[d] || 0) + 1;
    });
    const dirStr = Object.entries(dirs).map(([k, v]) => `${k}:${v}`).join(" · ");
    const ruleBadge = e.rule_tag
      ? `<span class="edge-rule ${e.rule_tag === "Smoking_Gun" ? "sg" : "hoop"}">${esc(e.rule_tag)}</span>`
      : "";
    return `<button type="button" class="edge-tile${f.edge === e.edge ? " active" : ""}${e.is_control ? " control" : ""}" data-edge="${esc(e.edge)}">
      <div class="edge-top"><span class="edge-num">#${e.index}</span>${ruleBadge}</div>
      <div class="edge-lbl">${esc(e.label)}</div>
      <div class="edge-meta">
        <span><strong>${fltEdge.length}</strong> / ${allEdge.length}</span>
        <span class="ok-txt">✓ ${okEdge}</span>
        <span>${esc(dirStr || "–")}</span>
      </div>
    </button>`;
  }).join("");

  const defs = document.getElementById("defs-drawer");
  if (!CONCEPT.nodes.some(n => n.include || n.exclude)) {
    document.getElementById("btn-toggle-defs").style.display = "none";
  } else {
    defs.innerHTML = CONCEPT.nodes.map(n => `<div class="def-item">
      <strong>${esc(n.label)}</strong><br>
      ${n.include ? `<span><em>Include:</em> ${esc(n.include)}</span><br>` : ""}
      ${n.exclude ? `<span><em>Exclude:</em> ${esc(n.exclude)}</span>` : ""}
    </div>`).join("");
  }
}

function dirBadgeClass(dir) {
  const d = String(dir || "").toLowerCase();
  if (d.includes("h1")) return "badge-dir-h1";
  if (d.includes("h2")) return "badge-dir-h2";
  if (d.includes("ambivalent") || d.includes("gegenbeleg")) return "badge-dir-amb";
  return "badge-dir-other";
}

function consBadge(it) {
  if (it.consensus === "konsens") return `<span class="badge-soft badge-cons-ok">Voller Konsens</span>`;
  if (it.consensus === "mehrheit" && !it.has_diff) return `<span class="badge-soft badge-cons-maj">Mehrheitskonsolidierung</span>`;
  if (it.has_diff || it.consensus === "konflikt") return `<span class="badge-soft badge-cons-diff">⚠ Mit Abweichung</span>`;
  return `<span class="badge-soft">Einzelbeleg</span>`;
}

function matchBadge(it) {
  const mt = String(it.match_type || "").trim();
  if (!mt) return "";
  const isEmb = mt.toLowerCase().startsWith("embed") || mt.toLowerCase().startsWith("hybrid");
  return `<span class="badge-soft ${isEmb ? "badge-match-emb" : "badge-match-lex"}">${isEmb ? "🧠" : "🔗"} ${esc(mt)}</span>`;
}

function bayesBadge(it) {
  const b = it.bayes;
  if (!b || !b.is_directional) {
    return `<span class="badge-soft badge-bayes-zero">⚖ 0,00 dB (neutral / Residuum)</span>`;
  }
  const sgn = b.woe_db >= 0 ? "+" : "";
  const wStr = b.eff_weight.toFixed(2).replace(".", ",");
  const dbStr = b.woe_db.toFixed(2).replace(".", ",");
  return `<span class="badge-soft badge-bayes">⚖ Gewicht ${wStr} (Rang ${b.rank}/${b.study_dir_total}) · ${sgn}${dbStr} dB ${esc(b.h1_label)} vs. ${esc(b.h2_label)}</span>`;
}

function makeOverrideSelect(uid, field, opts, currentOv) {
  const oHtml = `<option value="">– KI-Wert behalten –</option>` + opts.map(([v, l]) =>
    `<option value="${esc(v)}"${currentOv === v ? " selected" : ""}>${esc(l)}</option>`
  ).join("");
  return `<select data-ov="${field}" data-id="${esc(uid)}">${oHtml}</select>`;
}

function renderPager(el, total, curPage, totalPages, ps) {
  if (ps === "all" || totalPages <= 1) {
    el.innerHTML = `<span>${total} Treffer${ps === "all" ? " (alle angezeigt)" : ""}</span>`;
    return;
  }
  const per = parseInt(ps, 10);
  const start = (curPage - 1) * per + 1;
  const end = Math.min(total, curPage * per);
  el.innerHTML = `
    <button class="btn" data-page="1"${curPage<=1?" disabled":""}>«</button>
    <button class="btn" data-page="${curPage-1}"${curPage<=1?" disabled":""}>‹ Zurück</button>
    <span>Seite <strong>${curPage}</strong> / ${totalPages} (${start}–${end} von ${total})</span>
    <button class="btn" data-page="${curPage+1}"${curPage>=totalPages?" disabled":""}>Weiter ›</button>
    <button class="btn" data-page="${totalPages}"${curPage>=totalPages?" disabled":""}>»</button>
  `;
}

function fmtDiffVal(field, val) {
  if (!val) return "(leer)";
  if (field === "zitat") return "„" + trunc(val, 140) + "“";
  if (field === "quelle") return trunc(val, 100);
  if (field === "page") return "S. " + val;
  return pretty(val);
}

function render() {
  const f = getFilters();
  const filtered = sortItems(filterItems(f), f.sort);
  lastFiltered = filtered;
  renderStatsAndTree(filtered, f);

  const total = filtered.length;
  const per = f.pageSize === "all" ? Math.max(1, total) : parseInt(f.pageSize, 10);
  const totalPages = Math.max(1, Math.ceil(total / per));
  if (page > totalPages) page = totalPages;
  if (page < 1) page = 1;
  const slice = f.pageSize === "all" ? filtered : filtered.slice((page - 1) * per, page * per);

  renderPager(document.getElementById("pager-top"), total, page, totalPages, f.pageSize);
  renderPager(document.getElementById("pager-bottom"), total, page, totalPages, f.pageSize);

  const wrap = document.getElementById("cards");
  if (!slice.length) {
    wrap.innerHTML = `<div class="empty-state">Keine Belege entsprechen den aktuellen Filtern.</div>`;
    return;
  }

  const xaiCls = role => {
    const r = String(role || "").toLowerCase();
    if (r.includes("abweich")) return "diff";
    if (r.includes("nicht extrahiert")) return "missing";
    return "";
  };

  wrap.innerHTML = slice.map((it, idx) => {
    const s = getSt(it.uid);
    const ui = uiOpen[it.uid] || {};
    const eReg = eff(it, "region"), ePh = eff(it, "phase"), eKante = eff(it, "kante"), eDir = eff(it, "richtung"), eTT = eff(it, "testtyp");
    const eQuelle = eff(it, "quelle"), ePage = eff(it, "page"), eZitat = eff(it, "zitat");
    const diffs = getModifiedFields(it, s);
    const pageLbl = ePage ? ` (S. ${ePage})` : "";
    const pdfHref = it.pdf_url ? it.pdf_url.replace(/#page=\d+$/, "") + (ePage ? `#page=${ePage}` : "") : "";
    const links =
      (pdfHref ? `<a class="doc-link" href="${pdfHref}" target="_blank" rel="noopener">📄 Original-PDF${pageLbl}</a>` : "") +
      (it.md_url ? `<a class="doc-link md" href="${it.md_url}" target="_blank" rel="noopener">📝 Volltext (.md)</a>` : "") +
      `<button type="button" class="btn" data-action="copy" data-id="${esc(it.uid)}">📋 Zitat kopieren</button>`;

    const seedBadge = s.seed_nr ? `<span class="badge-soft badge-seed">Aus Blind-Review (${esc(s.seed_nr)})</span>` : "";
    const ovBadge = diffs.length ? `<span class="badge-soft badge-override">✎ Modifiziert (${diffs.length}): ${esc(diffs.map(d => d.label).join(", "))}</span>` : "";

    const diffBoxHtml = diffs.length ? `<div class="diff-box">
      <div class="diff-head">
        <span>✎ Menschliche Modifikation dokumentiert (${diffs.length} ${diffs.length === 1 ? "Feld" : "Felder"})</span>
        <span class="muted">${s.modified_at ? "Zuletzt geändert: " + esc(fmtTs(s.modified_at)) : ""}</span>
      </div>
      <ul class="diff-list">${diffs.map(d =>
        `<li><strong>${esc(d.label)}:</strong> <span class="diff-old">${esc(fmtDiffVal(d.field, d.llm_val))}</span> → <span class="diff-new">${esc(fmtDiffVal(d.field, d.human_val))}</span></li>`
      ).join("")}</ul>
      ${s.change_reason
        ? `<div class="diff-reason"><strong>Änderungsgrund:</strong> ${highlight(s.change_reason, f.q)}</div>`
        : `<div class="diff-warn">⚠ Bitte Änderungsgrund im Dialog „✎ Modifizieren“ ergänzen (wichtig für Nachvollziehbarkeit).</div>`}
    </div>` : "";

    const ratHtml = (it.rationales && it.rationales.length)
      ? `<div class="xai-title">Warum schlägt die KI das vor?</div><div class="xai-list">${it.rationales.map(r => `<div class="xai-item ${xaiCls(r.role)}">${r.model ? `<strong>${esc(r.model)}</strong>` : ""}${r.role ? `<span class="xai-badge">${esc(r.role)}</span>` : ""}${(r.model || r.role) ? "<br>" : ""}${highlight(r.text, f.q)}</div>`).join("")}</div>`
      : (it.rationale
        ? `<div class="xai-title">Warum schlägt die KI das vor?</div><div class="xai-item">${highlight(it.rationale, f.q)}</div>`
        : `<div class="muted" style="margin:5px 0;">Keine separate KI-Textbegründung gespeichert – bitte am Originalkontext prüfen.</div>`);
    const votesHtml = (it.votes && it.votes.length)
      ? `<ul class="votes-list">${it.votes.map(v => `<li><strong>${esc(v.field)}:</strong> ${esc(v.detail)}</li>`).join("")}</ul>`
      : " –";
    const userNoteLine = (s.tags || s.notiz)
      ? `<div class="user-tags-row">${s.tags ? `<strong>Tags:</strong> ${highlight(s.tags, f.q)} &nbsp;|&nbsp; ` : ""}${s.notiz ? `<strong>Notiz:</strong> ${highlight(s.notiz, f.q)}` : ""}</div>`
      : "";
    const logHtml = s.change_log.length
      ? `<details class="change-log-details"><summary>Änderungsverlauf (${s.change_log.length} ${s.change_log.length === 1 ? "Eintrag" : "Einträge"})</summary><ul>${s.change_log.map(entry =>
          `<li><span class="muted">${entry.ts ? esc(fmtTs(entry.ts)) : "Seed"}</span> — <strong>${esc(FIELD_LABELS[entry.field] || entry.field)}:</strong> ${esc(trunc(entry.from || "(leer)", 70))} → ${esc(trunc(entry.to || "(leer)", 70))}</li>`
        ).join("")}</ul></details>`
      : "";

    const regOpts = ENUMS.regions.filter(([v]) => v !== "Unklar");
    const phOpts = ENUMS.phases.filter(([v]) => v !== "Unklar");
    const dirOpts = ENUMS.directions.filter(([v]) => v !== "AUSSCHLIESSEN");
    const ttOpts = ENUMS.testtypes.filter(([v]) => v !== "Unklar");
    const edgeOpts = ENUMS.edges.filter(([v]) => Boolean(v));
    const numGlobal = (f.pageSize === "all" ? 0 : (page - 1) * per) + idx + 1;

    return `<article class="card st-${s.status}" data-card="${esc(it.uid)}">
      <div class="card-top">
        <div class="top-left">
          <span class="badge">#${numGlobal}</span>
          <span class="meta-id">${esc(it.id)}</span>
          <span class="badge-soft">${esc(it.korpus)}</span>
          ${seedBadge}
          ${ovBadge}
        </div>
        <div class="src-links">${links}</div>
      </div>
      <div class="meta-badges">
        <span class="badge-soft">${esc(pretty(eReg))}</span>
        <span class="badge-soft">${esc(pretty(ePh))}</span>
        <span class="badge-soft">${esc(pretty(eKante))}</span>
        <span class="badge-soft ${dirBadgeClass(eDir)}">${esc(pretty(eDir))}</span>
        <span class="badge-soft">${esc(pretty(eTT))}</span>
        ${consBadge(it)}
        ${matchBadge(it)}
        ${bayesBadge(it)}
      </div>
      <div class="src">Quelle: ${highlight(eQuelle, f.q)}${ePage ? ` <span class="muted">· S. ${esc(ePage)}</span>` : ""}</div>
      <blockquote>„${highlight(eZitat, f.q)}“</blockquote>
      ${diffBoxHtml}
      ${userNoteLine}
      <div class="ctx-box${ui.ctx ? "" : " hidden"}">
        <strong>Originalkontext (± Absatz):</strong><br>
        ${it.context ? highlight(it.context, f.q) : "<em>Kein Auszug im Volltext gefunden – bitte PDF-/MD-Link öffnen.</em>"}
      </div>
      <div class="action-bar">
        <div class="status-pills">
          <button type="button" class="s-pill${s.status==="freigegeben"?" active-ok":""}" data-action="status" data-id="${esc(it.uid)}" data-val="freigegeben">✓ Freigegeben</button>
          <button type="button" class="s-pill${s.status==="zurueckgestellt"?" active-warn":""}" data-action="status" data-id="${esc(it.uid)}" data-val="zurueckgestellt">⏸ Zurückgestellt</button>
          <button type="button" class="s-pill${s.status==="ausgeschlossen"?" active-bad":""}" data-action="status" data-id="${esc(it.uid)}" data-val="ausgeschlossen">✗ Ausgeschlossen</button>
          <button type="button" class="s-pill${s.status==="offen"?" active-open":""}" data-action="status" data-id="${esc(it.uid)}" data-val="offen">↺ Offen</button>
        </div>
        <div style="display:flex;gap:6px;flex-wrap:wrap;">
          <button type="button" class="btn" data-action="ctx" data-id="${esc(it.uid)}">${ui.ctx ? "Kontext ausblenden" : "Originalkontext (± Absatz)"}</button>
          <button type="button" class="btn${diffs.length ? " btn-mod-active" : ""}" data-action="edit" data-id="${esc(it.uid)}">${ui.edit ? "✕ Modifizieren schließen" : (diffs.length ? `✎ Modifiziert (${diffs.length}) bearbeiten` : "✎ Modifizieren")}</button>
        </div>
      </div>
      <div class="edit-drawer${ui.edit ? "" : " hidden"}">
        <div class="edit-title">
          <span>✎ Beleg modifizieren (KI-Originalwerte bleiben als Referenz erhalten)</span>
          <span class="muted">Jede Änderung wird mit Zeitstempel protokolliert</span>
        </div>
        <div class="edit-grid">
          <div><label class="f-label">Region</label>${makeOverrideSelect(it.uid, "region", regOpts, s.overrides.region || "")}</div>
          <div><label class="f-label">Phase</label>${makeOverrideSelect(it.uid, "phase", phOpts, s.overrides.phase || "")}</div>
          <div><label class="f-label">Kante</label>${makeOverrideSelect(it.uid, "kante", edgeOpts, s.overrides.kante || "")}</div>
          <div><label class="f-label">Richtung</label>${makeOverrideSelect(it.uid, "richtung", dirOpts, s.overrides.richtung || "")}</div>
          <div><label class="f-label">Testtyp</label>${makeOverrideSelect(it.uid, "testtyp", ttOpts, s.overrides.testtyp || "")}</div>
        </div>
        <div class="edit-row-src">
          <div><label class="f-label">Quelle / Zitierweise (leer = KI-Wert behalten)</label><input type="text" data-ov-input="quelle" data-id="${esc(it.uid)}" value="${esc(s.overrides.quelle || "")}" placeholder="${esc(it.quelle)}"></div>
          <div><label class="f-label">Seite</label><input type="number" min="1" data-ov-input="page" data-id="${esc(it.uid)}" value="${esc(s.overrides.page || "")}" placeholder="${esc(it.page || "")}"></div>
        </div>
        <div>
          <label class="f-label">Zitattext korrigieren (z. B. fehlenden Satzanfang ergänzen; leer = KI-Zitat behalten)</label>
          <textarea data-ov-input="zitat" data-id="${esc(it.uid)}" placeholder="${esc(it.zitat)}">${esc(s.overrides.zitat || "")}</textarea>
        </div>
        <div class="edit-row-2">
          <div><label class="f-label">Tags / Kapitel</label><input type="text" data-input="tags" data-id="${esc(it.uid)}" value="${esc(s.tags)}" placeholder="z. B. Kap. 4.2, Coleman-Mikro"></div>
          <div><label class="f-label">Änderungsgrund (Pflichtempfehlung bei Modifikation)</label><input type="text" data-input="change_reason" data-id="${esc(it.uid)}" value="${esc(s.change_reason)}" placeholder="Warum wurde der KI-Vorschlag geändert? (z. B. Satzbezug zeigt H2-Spillover)"></div>
        </div>
        <div style="margin-top:8px;">
          <label class="f-label">Allgemeine Notiz</label>
          <input type="text" data-input="notiz" data-id="${esc(it.uid)}" value="${esc(s.notiz)}" placeholder="Kommentar für qualitative Argumentation oder Ausschlussbegründung">
        </div>
        ${logHtml}
        <div class="edit-actions">
          <button type="button" class="btn" data-action="revert" data-id="${esc(it.uid)}"${diffs.length ? "" : " disabled"}>↺ KI-Werte wiederherstellen</button>
          <button type="button" class="btn btn-ok" data-action="save-approve" data-id="${esc(it.uid)}">✓ Modifiziert &amp; freigeben</button>
        </div>
      </div>
      <div class="xai-box">
        <div class="xai-head">
          <span><strong>Zitat geliefert von:</strong> ${it.winner ? esc(it.winner) : "–"}</span>
          <span class="muted">Quell-ID: <code>${esc(it.source_id || "–")}</code></span>
        </div>
        ${ratHtml}
        <div><strong>Einzelstimmen:</strong>${votesHtml}</div>
      </div>
    </article>`;
  }).join("");
}

function buildCsv() {
  const hdr = [
    "evidence_id","korpus","status","modified_by_human","changed_fields","change_summary",
    "change_reason","modified_at","tags","notiz",
    "llm_quelle","llm_seite","llm_region","llm_phase","llm_kante","llm_richtung","llm_testtyp","llm_zitat",
    "human_quelle","human_seite","human_region","human_phase","human_kante","human_richtung","human_testtyp","human_zitat"
  ];
  const q = v => '"' + String(v ?? "").replace(/"/g,'""') + '"';
  const rows = ITEMS.map(it => {
    const s = getSt(it.uid), ov = s.overrides, diffs = getModifiedFields(it, s);
    const chFields = diffs.map(d => d.field).join(",");
    const chSum = diffs.map(d => `${d.field}: ${trunc(d.llm_val, 80)} -> ${trunc(d.human_val, 80)}`).join(" | ");
    return [
      it.id, it.korpus, s.status, diffs.length ? "ja" : "nein", chFields, chSum,
      s.change_reason, s.modified_at, s.tags, s.notiz,
      it.quelle, it.page || "", it.region, it.phase, it.kante, it.richtung, it.testtyp, it.zitat,
      ov.quelle || "", ov.page || "", ov.region || "", ov.phase || "", ov.kante || "", ov.richtung || "", ov.testtyp || "", ov.zitat || ""
    ].map(q).join(";");
  });
  return "\uFEFF" + [hdr.join(";"), ...rows].join("\r\n");
}

function parseCsvLine(line) {
  const out = []; let cur = "", inQ = false;
  for (let i=0;i<line.length;i++) {
    const ch = line[i];
    if (inQ) {
      if (ch === '"' && line[i+1] === '"') { cur += '"'; i++; }
      else if (ch === '"') inQ = false;
      else cur += ch;
    } else {
      if (ch === '"') inQ = true;
      else if (ch === ';') { out.push(cur); cur = ""; }
      else cur += ch;
    }
  }
  out.push(cur);
  return out;
}

function downloadBlob(content, filename, mime) {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([content], { type: mime }));
  a.download = filename;
  a.click();
  URL.revokeObjectURL(a.href);
}

function buildMarkdownExcerpt() {
  const approved = lastFiltered.filter(it => getSt(it.uid).status === "freigegeben");
  const target = approved.length ? approved : lastFiltered;
  const scope = approved.length
    ? `Freigegebene Belege aus aktueller Filteransicht (${approved.length})`
    : `Alle gefilterten Belege (0 freigegeben in aktueller Ansicht; ${lastFiltered.length} Einträge)`;
  const lines = [
    `# Evidenz-Exzerpt – ${PROJECT_NAME}`,
    ``,
    `- Exportzeitpunkt: ${new Date().toLocaleString("de-DE")}`,
    `- Umfang: ${scope}`,
    ``
  ];
  const byEdge = new Map();
  target.forEach(it => {
    const k = eff(it, "kante");
    if (!byEdge.has(k)) byEdge.set(k, []);
    byEdge.get(k).push(it);
  });
  const orderedEdges = CONCEPT.edges.map(e => e.edge).filter(e => byEdge.has(e));
  [...byEdge.keys()].forEach(e => { if (!orderedEdges.includes(e)) orderedEdges.push(e); });

  orderedEdges.forEach(edge => {
    lines.push(`## Kante: ${pretty(edge)}`);
    lines.push(``);
    const group = byEdge.get(edge).slice().sort((a, b) =>
      eff(a,"region").localeCompare(eff(b,"region")) || eff(a,"phase").localeCompare(eff(b,"phase")) || String(eff(a,"quelle") || "").localeCompare(String(eff(b,"quelle") || ""))
    );
    let lastSub = "";
    group.forEach(it => {
      const s = getSt(it.uid);
      const diffs = getModifiedFields(it, s);
      const sub = `${pretty(eff(it, "region"))} · ${pretty(eff(it, "phase"))}`;
      if (sub !== lastSub) {
        lines.push(`### ${sub}`);
        lines.push(``);
        lastSub = sub;
      }
      const pRef = eff(it, "page") ? `, S. ${eff(it, "page")}` : "";
      lines.push(`> „${eff(it, "zitat")}“`);
      lines.push(`> — **${eff(it, "quelle")}${pRef}** (\`${it.id}\` · ${it.korpus} · ${pretty(eff(it,"richtung"))} · ${pretty(eff(it,"testtyp"))} · Status: *${s.status}*)`);
      if (diffs.length) {
        const rs = s.change_reason ? ` – ${s.change_reason}` : "";
        lines.push(`> [Menschlich modifiziert: ${diffs.map(d => d.label).join(", ")}${rs}]`);
      }
      if (s.tags) lines.push(`> Tags: ${s.tags}`);
      if (s.notiz) lines.push(`> Notiz: ${s.notiz}`);
      lines.push(``);
    });
  });
  return lines.join("\n");
}

function buildAuditMarkdown() {
  let ok = 0, mod = 0, warn = 0, bad = 0, open = 0;
  const modItems = [];
  const exclItems = [];
  ITEMS.forEach(it => {
    const s = getSt(it.uid);
    const diffs = getModifiedFields(it, s);
    if (s.status === "freigegeben") ok++;
    else if (s.status === "zurueckgestellt") warn++;
    else if (s.status === "ausgeschlossen") { bad++; exclItems.push({ it, s }); }
    else open++;
    if (diffs.length > 0) { mod++; modItems.push({ it, s, diffs }); }
  });
  const lines = [
    `# Menschliches Änderungsprotokoll (Audit-Trail) – ${PROJECT_NAME}`,
    ``,
    `- Exportzeitpunkt: ${new Date().toLocaleString("de-DE")}`,
    `- Gesamt: **${ITEMS.length}** · Freigegeben: **${ok}** · Modifiziert: **${mod}** · Zurückgestellt: **${warn}** · Ausgeschlossen: **${bad}** · Offen: **${open}**`,
    ``,
    `## 1. Übersicht der modifizierten Belege (${modItems.length})`,
    ``
  ];
  if (!modItems.length) {
    lines.push(`*Derzeit keine menschlichen Feldmodifikationen dokumentiert.*`, ``);
  } else {
    lines.push(`| Beleg-ID | Korpus | Status | Geänderte Felder | Änderungsgrund | Zuletzt geändert |`);
    lines.push(`|---|---|---|---|---|---|`);
    modItems.forEach(({ it, s, diffs }) => {
      const fList = diffs.map(d => d.label).join(", ");
      const reason = (s.change_reason || "*(fehlt)*").replace(/\|/g, "/");
      lines.push(`| \`${it.id}\` | \`${it.korpus}\` | ${s.status} | ${fList} | ${reason} | ${fmtTs(s.modified_at) || "Seed"} |`);
    });
    lines.push(``, `### Detailvergleich (Vorher KI → Nachher Mensch)`, ``);
    modItems.forEach(({ it, s, diffs }) => {
      lines.push(`#### \`${it.id}\` (${it.korpus} · ${eff(it, "quelle")})`);
      lines.push(`- **Status:** ${s.status}${s.modified_at ? ` · **Zeitstempel:** ${fmtTs(s.modified_at)}` : ""}`);
      if (s.change_reason) lines.push(`- **Änderungsgrund:** ${s.change_reason}`);
      if (s.notiz) lines.push(`- **Notiz:** ${s.notiz}`);
      diffs.forEach(d => {
        lines.push(`- **${d.label}:** \`${d.llm_val || "(leer)"}\` → \`${d.human_val}\``);
      });
      if (s.change_log.length) {
        lines.push(`- **Verlauf (${s.change_log.length}):** ` + s.change_log.map(e =>
          `${e.ts ? fmtTs(e.ts) : "Seed"} ${FIELD_LABELS[e.field] || e.field}: "${trunc(e.from, 40)}"→"${trunc(e.to, 40)}"`
        ).join(" | "));
      }
      lines.push(``);
    });
  }
  lines.push(`## 2. Ausgeschlossene Belege (${exclItems.length})`, ``);
  if (!exclItems.length) {
    lines.push(`*Keine Belege ausgeschlossen.*`, ``);
  } else {
    lines.push(`| Beleg-ID | Korpus | Region | Kante | Begründung / Notiz |`);
    lines.push(`|---|---|---|---|---|`);
    exclItems.forEach(({ it, s }) => {
      const r = (s.change_reason || s.notiz || "*(keine Angabe)*").replace(/\|/g, "/");
      lines.push(`| \`${it.id}\` | \`${it.korpus}\` | ${pretty(it.region)} | ${pretty(it.kante)} | ${r} |`);
    });
    lines.push(``);
  }
  return lines.join("\n");
}

function buildJsonExport() {
  const counts = { total: ITEMS.length, offen: 0, freigegeben: 0, zurueckgestellt: 0, ausgeschlossen: 0, modified: 0 };
  const records = [];
  ITEMS.forEach(it => {
    const s = getSt(it.uid);
    const diffs = getModifiedFields(it, s);
    counts[s.status] = (counts[s.status] || 0) + 1;
    if (diffs.length) counts.modified++;
    if (s.status !== "offen" || s.notiz || s.change_reason || s.tags || diffs.length || s.change_log.length) {
      records.push({
        uid: it.uid,
        evidence_id: it.id,
        korpus: it.korpus,
        source_id: it.source_id,
        status: s.status,
        modified_by_human: diffs.length > 0,
        changed_fields: diffs.map(d => d.field),
        change_summary: diffs.map(d => `${d.field}: ${d.llm_val} -> ${d.human_val}`).join(" | "),
        change_reason: s.change_reason,
        modified_at: s.modified_at,
        change_log: s.change_log,
        tags: s.tags,
        notiz: s.notiz,
        llm_original: {
          region: it.region,
          phase: it.phase,
          kante: it.kante,
          richtung: it.richtung,
          testtyp: it.testtyp,
          quelle: it.quelle,
          page: it.page,
          zitat: it.zitat
        },
        overrides: s.overrides,
        effective: {
          region: eff(it, "region"),
          phase: eff(it, "phase"),
          kante: eff(it, "kante"),
          richtung: eff(it, "richtung"),
          testtyp: eff(it, "testtyp"),
          quelle: eff(it, "quelle"),
          page: eff(it, "page"),
          zitat: eff(it, "zitat")
        }
      });
    }
  });
  return JSON.stringify({
    project_name: PROJECT_NAME,
    exported_at_utc: new Date().toISOString(),
    summary: counts,
    reviewed_count: records.length,
    records
  }, null, 2);
}

// --- Events ---
document.getElementById("f-search").addEventListener("input", () => {
  clearTimeout(searchTimer);
  searchTimer = setTimeout(() => { page = 1; render(); }, 150);
});
["f-corpus","f-region","f-phase","f-source-node","f-target-node","f-edge","f-direction","f-testtype","f-source","f-status","f-modified","f-consensus","f-match","f-sort","f-pagesize"].forEach(id => {
  document.getElementById(id).addEventListener("change", () => { page = 1; render(); });
});
document.getElementById("btn-reset-filters").addEventListener("click", () => {
  document.getElementById("f-search").value = "";
  ["f-corpus","f-region","f-phase","f-source-node","f-target-node","f-edge","f-direction","f-testtype","f-source","f-status","f-modified","f-consensus","f-match"].forEach(id => {
    document.getElementById(id).value = "";
  });
  document.getElementById("f-sort").value = "concept";
  page = 1; render();
});
document.getElementById("btn-clear-edge").addEventListener("click", () => {
  document.getElementById("f-edge").value = ""; page = 1; render();
});
document.getElementById("btn-toggle-defs").addEventListener("click", () => {
  document.getElementById("defs-drawer").classList.toggle("hidden");
});
document.getElementById("tree-grid").addEventListener("click", e => {
  const tile = e.target.closest(".edge-tile"); if (!tile) return;
  const sel = document.getElementById("f-edge");
  sel.value = (sel.value === tile.dataset.edge) ? "" : tile.dataset.edge;
  page = 1; render();
});
["pager-top","pager-bottom"].forEach(pid => {
  document.getElementById(pid).addEventListener("click", e => {
    const b = e.target.closest("button[data-page]"); if (!b || b.disabled) return;
    page = parseInt(b.dataset.page, 10); render();
    window.scrollTo({ top: 0, behavior: "smooth" });
  });
});
document.getElementById("cards").addEventListener("click", async e => {
  const b = e.target.closest("button"); if (!b || !b.dataset.id) return;
  const uid = b.dataset.id, act = b.dataset.action;
  if (act === "ctx") { uiOpen[uid] = uiOpen[uid] || {}; uiOpen[uid].ctx = !uiOpen[uid].ctx; render(); return; }
  if (act === "edit") { uiOpen[uid] = uiOpen[uid] || {}; uiOpen[uid].edit = !uiOpen[uid].edit; render(); return; }
  if (act === "status") {
    const cur = getSt(uid);
    state[uid] = Object.assign({}, cur, { status: b.dataset.val });
    persistState(true); render(); return;
  }
  if (act === "revert") {
    revertOverrides(uid); populateDropdowns(); render(); return;
  }
  if (act === "save-approve") {
    const cur = getSt(uid);
    state[uid] = Object.assign({}, cur, { status: "freigegeben" });
    uiOpen[uid] = Object.assign({}, uiOpen[uid], { edit: false });
    persistState(true); populateDropdowns(); render(); return;
  }
  if (act === "copy") {
    const it = ITEMS.find(x => x.uid === uid); if (!it) return;
    const pRef = eff(it, "page") ? `, S. ${eff(it, "page")}` : "";
    const txt = `„${eff(it, "zitat")}“ (${eff(it, "quelle")}${pRef})`;
    try { await navigator.clipboard.writeText(txt); setStatus("✓ Zitat kopiert (" + it.id + ")"); }
    catch (_) { setStatus("Zwischenablage nicht verfügbar – bitte manuell markieren."); }
  }
});
document.getElementById("cards").addEventListener("input", e => {
  const el = e.target; if (!el.dataset.input || !el.dataset.id) return;
  const uid = el.dataset.id, cur = getSt(uid);
  cur[el.dataset.input] = el.value;
  state[uid] = cur; persistState(false);
});
document.getElementById("cards").addEventListener("change", e => {
  const el = e.target; if (!el.dataset.id) return;
  const uid = el.dataset.id;
  if (el.dataset.ov) {
    recordOverride(uid, el.dataset.ov, el.value);
    populateDropdowns(); render(); return;
  }
  if (el.dataset.ovInput) {
    recordOverride(uid, el.dataset.ovInput, el.value);
    populateDropdowns(); render(); return;
  }
  if (el.dataset.input === "change_reason" || el.dataset.input === "notiz" || el.dataset.input === "tags") {
    persistState(true); render();
  }
});
document.getElementById("btn-export-csv").addEventListener("click", async () => {
  const content = buildCsv();
  if (window.showSaveFilePicker) {
    try {
      if (!savedFileHandle) {
        savedFileHandle = await window.showSaveFilePicker({
          suggestedName: "evidenz_workbench_status.csv",
          types: [{ description: "CSV", accept: { "text/csv": [".csv"] } }]
        });
      }
      const w = await savedFileHandle.createWritable(); await w.write(content); await w.close();
      setStatus("✓ Direkt gespeichert: " + savedFileHandle.name + " (" + new Date().toLocaleTimeString("de-DE") + ")");
      return;
    } catch (err) { if (err && err.name === "AbortError") return; savedFileHandle = null; }
  }
  downloadBlob(content, "evidenz_workbench_status.csv", "text/csv;charset=utf-8;");
  setStatus("CSV-Download gestartet.");
});
document.getElementById("btn-export-audit").addEventListener("click", () => {
  downloadBlob(buildAuditMarkdown(), "evidenz_aenderungsprotokoll.md", "text/markdown;charset=utf-8;");
  setStatus("Änderungsprotokoll (.md) heruntergeladen.");
});
document.getElementById("btn-export-md").addEventListener("click", () => {
  downloadBlob(buildMarkdownExcerpt(), "evidenz_exzerpt.md", "text/markdown;charset=utf-8;");
  setStatus("Markdown-Exzerpt heruntergeladen.");
});
document.getElementById("btn-export-json").addEventListener("click", () => {
  downloadBlob(buildJsonExport(), "evidenz_freigabe.json", "application/json;charset=utf-8;");
  setStatus("JSON-Freigabe heruntergeladen.");
});
document.getElementById("btn-import").addEventListener("click", () => document.getElementById("file-import").click());
document.getElementById("file-import").addEventListener("change", async e => {
  const f = e.target.files[0]; if (!f) return;
  const lines = (await f.text()).replace(/^\uFEFF/,"").split(/\r?\n/).filter(l => l.trim());
  if (!lines.length) return;
  const hdr = parseCsvLine(lines[0]), col = n => hdr.indexOf(n);
  let n = 0;
  for (let i=1;i<lines.length;i++) {
    const c = parseCsvLine(lines[i]), eid = (c[col("evidence_id")] || "").trim();
    const corp = col("korpus") >= 0 ? (c[col("korpus")] || "").trim() : "";
    if (!eid) continue;
    const match = corp
      ? ITEMS.find(x => x.korpus === corp && x.id === eid)
      : ITEMS.find(x => x.id === eid);
    const uid = match ? match.uid : (corp ? `${corp}::${eid}` : eid);
    const st = (c[col("status")] || "offen").trim();
    const ov = {};
    FIELD_ORDER.forEach(k => {
      const colName = k === "page" ? "human_seite" : ("human_" + k);
      const idx = col(colName);
      if (idx >= 0 && (c[idx] || "").trim()) ov[k] = c[idx].trim();
    });
    const prev = getSt(uid);
    state[uid] = {
      status: VALID_STATUS.has(st) ? st : prev.status,
      tags: col("tags") >= 0 ? (c[col("tags")] || "") : prev.tags,
      notiz: col("notiz") >= 0 ? (c[col("notiz")] || "") : prev.notiz,
      change_reason: col("change_reason") >= 0 ? (c[col("change_reason")] || "") : prev.change_reason,
      modified_at: col("modified_at") >= 0 ? (c[col("modified_at")] || "") : prev.modified_at,
      change_log: prev.change_log,
      overrides: ov,
      seed_nr: prev.seed_nr || ""
    };
    n++;
  }
  persistState(false); populateDropdowns(); render();
  setStatus(`✓ ${n} Zeilen aus ${f.name} importiert.`);
});
document.getElementById("btn-reset").addEventListener("click", () => {
  if (!confirm("Alle lokalen Freigabe- und Änderungsdaten in diesem Browser zurücksetzen?")) return;
  localStorage.removeItem(STORE_KEY); savedFileHandle = null; uiOpen = {};
  initState(); populateDropdowns(); render();
  setStatus("Lokaler Stand zurückgesetzt.");
});

initState();
populateDropdowns();
render();
</script>
</body>
</html>
"""


def build_workbench_html(
    items: list[dict],
    enums: dict,
    concept_tree: dict,
    project_name: str,
    store_key: str,
) -> str:
    """Rendert eine eigenstaendige, offlinefaehige HTML-Evidenz-Workbench."""
    return (
        _html_template()
        .replace("__PROJECT_NAME__", project_name.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;"))
        .replace("__ITEM_COUNT__", str(len(items)))
        .replace("__ITEMS_JSON__", _safe_json_for_script(items))
        .replace("__ENUMS_JSON__", _safe_json_for_script(enums))
        .replace("__CONCEPT_JSON__", _safe_json_for_script(concept_tree))
        .replace("__PROJECT_JSON__", _safe_json_for_script(project_name))
        .replace("__STORE_KEY_JSON__", _safe_json_for_script(store_key))
    )


def generate_workbench(
    config_path: str | Path,
    corpora: list[str],
    out_dir_path: str | Path,
    sources_dirs: list[str] | None = None,
    blind_review_csv: str | Path | None = None,
    prefix: str = "evidenz_workbench",
    alpha: float = 0.7,
) -> dict:
    """Erzeugt eine interaktive HTML-Evidenz-Workbench ueber *alle* Belege."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    enums = derive_enums_from_config(cfg)
    concept_tree = build_concept_tree_meta(cfg)
    edge_order = {e["edge"]: e["index"] for e in concept_tree["edges"]}

    out_dir = Path(out_dir_path).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    for spec in corpora:
        if "=" in spec:
            label, jpath = spec.split("=", 1)
        else:
            p = Path(spec)
            label, jpath = p.parent.name, spec
        data = json.loads(Path(jpath).read_text(encoding="utf-8"))
        for ev in data.get("evidences", []):
            row = dict(ev)
            row["_corpus"] = label.strip()
            all_rows.append(row)

    pdfs, mds = index_sources([Path(s).resolve() for s in (sources_dirs or [])])
    seed_map = load_blind_review_seed(Path(blind_review_csv) if blind_review_csv else None)
    text_cache: dict[Path, str] = {}

    # Deterministische Sortierung entlang der Konzeptbaum-Kette
    all_rows.sort(
        key=lambda ev: (
            edge_order.get(f"{ev.get('source_node', '')} -> {ev.get('target_node', '')}", 999),
            str(ev.get("case_unit", "")),
            str(ev.get("phase", "")),
            str(ev.get("source_id", "")),
            str(ev.get("evidence_id", "")),
        )
    )

    items: list[dict] = []
    seeded_count = 0
    for ev in all_rows:
        eid = str(ev.get("evidence_id", ""))
        sid = str(ev.get("source_id", ""))
        corp = str(ev.get("_corpus", ""))
        quote = (ev.get("evidence_quote") or "").replace("\n", " ").strip()
        cit = str(ev.get("source_citation") or sid)
        note = str(ev.get("ambiguity_note") or "")
        snode = str(ev.get("source_node", ""))
        tnode = str(ev.get("target_node", ""))
        kante = f"{snode} -> {tnode}"

        md_p = find_md(mds, corp, sid)
        pdf_p = find_pdf(pdfs, sid, md_p.name if md_p else "")
        ctx, pnum = extract_context_cached(md_p, quote, cit, text_cache)
        rat, winner, votes = parse_ambiguity_note(note)
        rationales = parse_xai_rationales(rat)
        cons_kind, has_diff = classify_consensus(note, rationales, votes)
        match_type = next((v["detail"] for v in votes if v.get("field") == "Cluster-Match"), "")
        seed = seed_map.get((corp, eid)) or seed_map.get(("", eid))
        if seed:
            seeded_count += 1

        items.append({
            "uid": f"{corp}::{eid}",
            "id": eid,
            "korpus": corp,
            "source_id": sid,
            "quelle": cit,
            "page": pnum,
            "zitat": quote,
            "context": ctx,
            "pdf_url": rel_url(pdf_p, out_dir, pnum) if pdf_p else "",
            "md_url": rel_url(md_p, out_dir) if md_p else "",
            "region": str(ev.get("case_unit", "")),
            "phase": str(ev.get("phase", "")),
            "source_node": snode,
            "target_node": tnode,
            "kante": kante,
            "edge_idx": edge_order.get(kante, 999),
            "richtung": str(ev.get("mechanism_direction", "")),
            "testtyp": str(ev.get("test_type", "")),
            "rationale": rat,
            "rationales": rationales,
            "winner": winner,
            "votes": votes,
            "match_type": match_type,
            "consensus": cons_kind,
            "has_diff": has_diff,
            "seed": seed,
        })

    compute_evidence_bayes_weights(cfg, items, alpha=alpha)

    proj = str(cfg.get("project_name", "ProcessTracing"))
    store_key = f"pt_workbench_{norm(proj)}_{prefix}"
    html_path = out_dir / f"{prefix}.html"
    meta_path = out_dir / f"{prefix}_meta.json"

    html_path.write_text(
        build_workbench_html(items, enums, concept_tree, proj, store_key),
        encoding="utf-8",
    )

    summary = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "project_name": proj,
        "html_path": str(html_path),
        "meta_path": str(meta_path),
        "items": len(items),
        "edges": len(concept_tree["edges"]),
        "corpora": sorted({x["korpus"] for x in items}),
        "pdf_links": sum(1 for x in items if x["pdf_url"]),
        "md_links": sum(1 for x in items if x["md_url"]),
        "with_context": sum(1 for x in items if x["context"]),
        "with_rationale": sum(1 for x in items if x["rationale"]),
        "seeded_count": seeded_count,
    }
    meta_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return summary


# ------------------------------------------------------------------------------
# Deterministischer Rueckfluss: Workbench-Export -> kuratierte Evidenz-JSON
# ------------------------------------------------------------------------------
def _load_workbench_decisions(export_path: Path) -> dict[tuple[str, str], dict]:
    """Liest Entscheidungen aus JSON (``evidenz_freigabe.json``) oder CSV."""
    decisions: dict[tuple[str, str], dict] = {}
    if export_path.suffix.lower() == ".json":
        payload = json.loads(read_text_long(export_path))
        for rec in payload.get("records", []):
            corp = str(rec.get("korpus") or "").strip()
            eid = str(rec.get("evidence_id") or "").strip()
            if not eid:
                continue
            ov = {str(k): str(v).strip() for k, v in (rec.get("overrides") or {}).items() if str(v or "").strip()}
            decisions[(corp, eid)] = {
                "status": str(rec.get("status") or "offen").strip(),
                "overrides": ov,
                "change_reason": str(rec.get("change_reason") or "").strip(),
                "modified_at": str(rec.get("modified_at") or "").strip(),
                "change_summary": str(rec.get("change_summary") or "").strip(),
                "change_log": list(rec.get("change_log") or []),
                "notiz": str(rec.get("notiz") or "").strip(),
                "tags": str(rec.get("tags") or "").strip(),
            }
        return decisions

    raw = export_path.read_text(encoding="utf-8-sig")
    if not raw.strip():
        return decisions
    reader = csv.DictReader(raw.splitlines(), delimiter=";")
    for row in reader:
        eid = (row.get("evidence_id") or "").strip()
        corp = (row.get("korpus") or "").strip()
        if not eid:
            continue
        ov: dict[str, str] = {}
        for k in EDITABLE_FIELD_ORDER:
            col_name = "human_seite" if k == "page" else f"human_{k}"
            val = (row.get(col_name) or "").strip()
            if val:
                ov[k] = val
        decisions[(corp, eid)] = {
            "status": (row.get("status") or "offen").strip(),
            "overrides": ov,
            "change_reason": (row.get("change_reason") or "").strip(),
            "modified_at": (row.get("modified_at") or "").strip(),
            "change_summary": (row.get("change_summary") or "").strip(),
            "change_log": [],
            "notiz": (row.get("notiz") or "").strip(),
            "tags": (row.get("tags") or "").strip(),
        }
    return decisions


def _validate_and_apply_overrides(cfg, ev: dict, overrides: dict[str, str]) -> tuple[dict, list[dict]]:
    """Validiert menschliche Overrides gegen ``ProjectConfig`` und wendet sie an."""
    updated = dict(ev)
    applied_diffs: list[dict] = []

    allowed_units = set(cfg.case_units)
    allowed_phases = set(cfg.phases)
    allowed_edges = set(cfg.allowed_edges)
    allowed_dirs = set(cfg.mechanism_directions)
    allowed_tts = set(cfg.test_types)

    def _rec(field: str, before: str, after: str) -> None:
        if before != after:
            applied_diffs.append({"field": field, "before": before, "after": after})

    if "region" in overrides:
        val = overrides["region"]
        if val not in allowed_units:
            raise ValueError(f"Ungültige Region-Korrektur '{val}' für {ev.get('evidence_id')}.")
        _rec("case_unit", str(ev.get("case_unit", "")), val)
        updated["case_unit"] = val

    if "phase" in overrides:
        val = overrides["phase"]
        if val not in allowed_phases:
            raise ValueError(f"Ungültige Phasen-Korrektur '{val}' für {ev.get('evidence_id')}.")
        _rec("phase", str(ev.get("phase", "")), val)
        updated["phase"] = val

    if "kante" in overrides:
        raw_edge = overrides["kante"]
        if "->" not in raw_edge:
            raise ValueError(f"Ungültige Kanten-Korrektur '{raw_edge}' für {ev.get('evidence_id')}.")
        s_new, d_new = (p.strip() for p in raw_edge.split("->", 1))
        if (s_new, d_new) not in allowed_edges:
            raise ValueError(f"Kante '{s_new} -> {d_new}' ist in der Config nicht erlaubt ({ev.get('evidence_id')}).")
        old_edge = f"{ev.get('source_node', '')} -> {ev.get('target_node', '')}"
        new_edge = f"{s_new} -> {d_new}"
        _rec("edge", old_edge, new_edge)
        updated["source_node"] = s_new
        updated["target_node"] = d_new

    if "richtung" in overrides:
        val = overrides["richtung"]
        if val not in allowed_dirs:
            raise ValueError(f"Ungültige Richtungs-Korrektur '{val}' für {ev.get('evidence_id')}.")
        _rec("mechanism_direction", str(ev.get("mechanism_direction", "")), val)
        updated["mechanism_direction"] = val

    if "testtyp" in overrides:
        val = overrides["testtyp"]
        if val not in allowed_tts:
            raise ValueError(f"Ungültige Testtyp-Korrektur '{val}' für {ev.get('evidence_id')}.")
        _rec("test_type", str(ev.get("test_type", "")), val)
        updated["test_type"] = val

    if "quelle" in overrides:
        val = overrides["quelle"]
        _rec("source_citation", str(ev.get("source_citation", "")), val)
        updated["source_citation"] = val

    if "zitat" in overrides:
        val = overrides["zitat"]
        _rec("evidence_quote", str(ev.get("evidence_quote", "")), val)
        updated["evidence_quote"] = val

    if "page" in overrides:
        _rec("page_ref", "", str(overrides["page"]))

    return updated, applied_diffs


def apply_workbench_decisions(
    cfg,
    verified_json_path: str | Path,
    workbench_export_path: str | Path,
    output_path: str | Path,
    corpus_label: str | None = None,
    keep_open: bool = False,
) -> dict:
    """Uebernimmt menschliche Workbench-Entscheidungen samt Audit-Log in eine neue JSON."""
    in_path = Path(verified_json_path)
    out_path = Path(output_path)
    audit_path = out_path.with_name(f"{out_path.stem}_human_audit_log.json")

    raw_data = json.loads(read_text_long(in_path))
    in_evs = list(raw_data.get("evidences", []))
    decisions = _load_workbench_decisions(Path(workbench_export_path))

    eff_corpus = (corpus_label or in_path.parent.name).strip()
    curated_evs: list[dict] = []
    audit_entries: list[dict] = []
    approved_count = 0
    modified_count = 0
    excluded_count = 0
    omitted_not_approved = 0

    for ev in in_evs:
        eid = str(ev.get("evidence_id", ""))
        dec = decisions.get((eff_corpus, eid)) or decisions.get(("", eid))
        if dec is None:
            if keep_open:
                curated_evs.append(dict(ev))
            else:
                omitted_not_approved += 1
            continue

        status = dec["status"]
        if status == "ausgeschlossen":
            excluded_count += 1
            audit_entries.append({
                "evidence_id": eid,
                "corpus": eff_corpus,
                "action": "excluded",
                "reason": dec["change_reason"] or dec["notiz"],
                "modified_at": dec["modified_at"],
                "before": {
                    "case_unit": ev.get("case_unit"),
                    "phase": ev.get("phase"),
                    "source_node": ev.get("source_node"),
                    "target_node": ev.get("target_node"),
                    "mechanism_direction": ev.get("mechanism_direction"),
                    "test_type": ev.get("test_type"),
                    "source_citation": ev.get("source_citation"),
                    "evidence_quote": ev.get("evidence_quote"),
                },
            })
            continue

        if status not in ("freigegeben",):
            if keep_open:
                kept = dict(ev)
                kept["verified_by_human"] = False
                curated_evs.append(kept)
            else:
                omitted_not_approved += 1
            continue

        updated, diffs = _validate_and_apply_overrides(cfg, ev, dec["overrides"])
        updated["verified_by_human"] = True
        approved_count += 1

        if diffs:
            modified_count += 1
            summary_str = "; ".join(f"{d['field']}: {d['before']} -> {d['after']}" for d in diffs)
            ts_str = dec["modified_at"] or datetime.now(timezone.utc).isoformat()
            reason_part = f" | Grund: {dec['change_reason']}" if dec["change_reason"] else ""
            audit_tag = f"[Menschlich modifiziert ({ts_str}): {summary_str}{reason_part}]"
            prev_note = str(updated.get("ambiguity_note") or "").strip()
            updated["ambiguity_note"] = f"{prev_note} || {audit_tag}" if prev_note else audit_tag
            audit_entries.append({
                "evidence_id": eid,
                "corpus": eff_corpus,
                "action": "modified_and_approved",
                "reason": dec["change_reason"],
                "notiz": dec["notiz"],
                "tags": dec["tags"],
                "modified_at": ts_str,
                "diffs": diffs,
                "change_log": dec["change_log"],
            })

        curated_evs.append(updated)

    out_payload = dict(raw_data)
    out_payload["evidences"] = curated_evs
    atomic_write_text(out_path, json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n")

    audit_payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "corpus": eff_corpus,
        "input_json": str(in_path),
        "workbench_export": str(workbench_export_path),
        "keep_open": keep_open,
        "counts": {
            "input_count": len(in_evs),
            "kept_count": len(curated_evs),
            "approved_count": approved_count,
            "modified_count": modified_count,
            "excluded_count": excluded_count,
            "omitted_not_approved": omitted_not_approved,
        },
        "entries": audit_entries,
    }
    atomic_write_text(audit_path, json.dumps(audit_payload, ensure_ascii=False, indent=2) + "\n")

    return {
        "corpus": eff_corpus,
        "input_count": len(in_evs),
        "kept_count": len(curated_evs),
        "approved_count": approved_count,
        "modified_count": modified_count,
        "excluded_count": excluded_count,
        "omitted_not_approved": omitted_not_approved,
        "output_path": str(out_path),
        "audit_log_path": str(audit_path),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generische interaktive HTML-Evidenz-Workbench")
    ap.add_argument("--config", required=True, help="Study-Config JSON")
    ap.add_argument("--corpus", action="append", required=True, help="label=path/to/verified.json (wiederholbar)")
    ap.add_argument("--sources-dir", action="append", default=[], help="Quellordner fuer relative PDF-/MD-Links (wiederholbar)")
    ap.add_argument("--blind-review-csv", default=None, help="Optionale ausgefuellte Blind-Review-CSV als Seed")
    ap.add_argument("--output-dir", required=True, help="Zielordner")
    ap.add_argument("--prefix", default="evidenz_workbench", help="Dateipraefix")
    ap.add_argument("--alpha", type=float, default=0.7, help="Konservativitaetsfaktor fuer Bayes-Gewichtsanzeige")
    args = ap.parse_args()
    res = generate_workbench(
        args.config,
        args.corpus,
        args.output_dir,
        sources_dirs=args.sources_dir,
        blind_review_csv=args.blind_review_csv,
        prefix=args.prefix,
        alpha=args.alpha,
    )
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
