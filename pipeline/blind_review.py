"""build_blind_review.py — Themenunabhaengiger Generator fuer zweistufige
Blind-Review-Arbeitsblaetter (HTML + CSV-Schluessel).

Standard-Werkzeug gegen Ankereffekt, Automation Bias & Reihenfolgeeffekte
(Tversky & Kahneman 1974; Wanderwitz 2026, S. 389; Bone & Lee 2023):
  - Dynamische Buttons/Dropdowns direkt aus beliebiger Study-Config (JSON).
  - Relative Links zur Original-PDF (inkl. #page=N) und zum Volltext (.md).
  - Neutraler Originalkontext (± Absatz) VOR der KI-Aufloesung.
  - Vollstaendige, ungekuerzte KI-Begruendung ('Warum?') + geparste Einzelstimmen
    der Modelle erst NACH eigenem Klick auf 'Aufloesung anzeigen'.
  - Speichern via showSaveFilePicker() (Chrome/Edge) mit Download-Fallback
    sowie CSV-Wiederladen & Auto-Save in localStorage.

Beispiel:
    python r_analysis/build_blind_review.py ^
      --config config/sahel_study_symmetric.json ^
      --corpus 01_peer_reviewed=runs/sahel_v3/01_peer_reviewed/quorum2_verified.json ^
      --corpus 02_policy_thinktank=runs/sahel_v3/02_policy_thinktank/quorum2_verified.json ^
      --corpus 03_humanitarian_primary=runs/sahel_v3/03_humanitarian_primary/quorum2_verified.json ^
      --sources-dir ../Quellen ^
      --out-dir runs/sahel_v3/r_comparison ^
      --loso-csv runs/sahel_v3/r_comparison/sahel_v3_r_loso_all.csv ^
      --sample 30
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import urllib.parse
from pathlib import Path

MODEL_PRETTY_DEFAULT = {
    "mistral_small4_combined": "Mistral Small 4",
    "mistral_small4": "Mistral Small 4",
    "openai_oss_combined": "OpenAI OSS",
    "openai_oss": "OpenAI OSS",
    "qwen38s_combined": "Qwen38.S",
    "qwen38s": "Qwen38.S",
}
FIELD_PRETTY = {
    "case_unit": "Region",
    "phase": "Phase",
    "source_node": "Startknoten",
    "target_node": "Zielknoten",
    "test_type": "Testtyp",
    "mechanism_direction": "Richtung",
}


def pretty_label(code: str) -> str:
    return code.replace("_", " ").replace("stuetzt ", "Stützt ").replace(" -> ", " → ")


def pretty_model(name: str) -> str:
    if name in MODEL_PRETTY_DEFAULT:
        return MODEL_PRETTY_DEFAULT[name]
    return name.removesuffix("_combined").replace("_", " ").title()


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "", s.lower())


def derive_enums_from_config(cfg: dict) -> dict:
    case_units = list(cfg.get("case_units", [])) + ["Unklar"]
    phases = list(cfg.get("phases", [])) + ["Unklar"]
    edges = [f"{a} -> {b}" for a, b in cfg.get("allowed_edges", [])]

    lik_keys = list((cfg.get("bayesian") or {}).get("likelihoods", {}).keys())
    test_types = []
    directions = []
    for k in lik_keys:
        if "|" in k:
            tt, dr = k.split("|", 1)
            if tt not in test_types:
                test_types.append(tt)
            if dr not in directions:
                directions.append(dr)
    if not test_types:
        test_types = ["Hoop", "Smoking_Gun"]
    if not directions:
        directions = ["stuetzt_H1", "stuetzt_H2", "ambivalent_oder_gegenbeleg"]
    if "Unklar" not in test_types:
        test_types.append("Unklar")

    # Optionale Kontrollknoten-Richtungen (z. B. H3) automatisch ergaenzen
    for cn in cfg.get("control_nodes", []):
        m = re.match(r"^(H\d+)_", cn)
        if m:
            lbl = f"stuetzt_{m.group(1)}"
            if lbl not in directions:
                directions.append(lbl)
    directions.append("AUSSCHLIESSEN")

    return {
        "regions": [[u, pretty_label(u)] for u in case_units],
        "phases": [[p, pretty_label(p)] for p in phases],
        "directions": [[d, "Ausschließen (kein Beleg!)" if d == "AUSSCHLIESSEN" else pretty_label(d)] for d in directions],
        "testtypes": [[t, pretty_label(t)] for t in test_types],
        "edges": [["", "– optional: Kante wählen –"]] + [[e, pretty_label(e)] for e in edges],
        "target_units": list(cfg.get("target_case_units", [])),
    }


def index_sources(source_dirs: list[Path]) -> tuple[list[Path], list[Path]]:
    pdfs, mds = [], []
    for sd in source_dirs:
        if not sd.exists():
            continue
        for p in sd.rglob("*.pdf"):
            pdfs.append(p)
        for m in sd.rglob("*.md"):
            mds.append(m)
    return pdfs, mds


def find_md(mds: list[Path], corpus: str, sid: str) -> Path | None:
    def _pick(cands: list[Path]) -> Path | None:
        if not cands:
            return None
        if len(cands) > 1:
            corp_hits = [m for m in cands if corpus in str(m)]
            if corp_hits:
                return corp_hits[0]
        return cands[0]

    # 1. ReliefWeb-ID Match (hoechste Trennschaerfe, z. B. RW-2906413)
    m_rw = re.search(r"rw[-_]?(\d{5,})", (sid or "").lower())
    if m_rw:
        rwid = m_rw.group(1)
        rw_hits = [m for m in mds if rwid in m.name]
        if rw_hits:
            return _pick(rw_hits)

    # 2. Exakter normalisierter Stamm-Match
    sid_norm = norm(sid)
    if sid_norm:
        exact_hits = [m for m in mds if norm(m.stem) == sid_norm]
        if exact_hits:
            return _pick(exact_hits)

    # 3. Absteigende normalisierte Praefix-Matches (trennt z. B. HRW_18a von HRW_16)
    for plen in (24, 16, 10):
        if len(sid_norm) >= plen:
            key = sid_norm[:plen]
            hits = [m for m in mds if key in norm(m.stem)]
            if hits:
                return _pick(hits)
    if len(sid_norm) >= 6:
        key = sid_norm[:6]
        hits = [m for m in mds if norm(m.stem).startswith(key)]
        if hits:
            return _pick(hits)

    # 4. Letzter Fallback: Erst-Praefix nur wenn aussagekraeftig (>= 5 Zeichen)
    pref = sid.split("_")[0]
    if len(pref) >= 5:
        hits = [m for m in mds if m.name.startswith(pref + "_")]
        if hits:
            return _pick(hits)
    return None


def find_pdf(pdfs: list[Path], sid: str, md_name: str) -> Path | None:
    m_rw = re.search(r"rw[-_]?(\d{5,})", (sid + " " + md_name).lower())
    if m_rw:
        rwid = m_rw.group(1)
        hits = [p for p in pdfs if rwid in p.name]
        if hits:
            return hits[0]
    stop = {"aufl", "with", "from", "that", "this", "pour", "dans", "les", "des", "une", "the", "and", "for", "report", "rapport", "et", "al"}
    toks = [t for t in re.split(r"[^a-z0-9]+", re.sub(r"^[a-z0-9]{4,8}_", "", sid.lower())) if len(t) >= 4 and t not in stop]
    best, bscore = None, 0
    for p in pdfs:
        pn = p.name.lower()
        sc = sum(1 for t in toks if t in pn)
        if sc > bscore:
            best, bscore = p, sc
    return best if bscore >= 2 else None


def rel_url(target_path: Path, out_dir: Path, page_num: int | None = None) -> str:
    rel = os.path.relpath(str(target_path), str(out_dir)).replace("\\", "/")
    enc = urllib.parse.quote(rel, safe="/-_.~")
    if page_num and page_num > 0:
        enc += f"#page={page_num}"
    return enc


def extract_context_and_page(md_path: Path | None, quote: str, citation: str) -> tuple[str, int | None]:
    if not md_path or not md_path.exists():
        return "", None
    txt = md_path.read_text(encoding="utf-8", errors="ignore")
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
        pm = re.findall(r"\[(?:Originalseite|Page|Seite|PDF-Seite)\s+(\d+)\]", txt[:pos], flags=re.IGNORECASE)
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


def _parse_field_diffs(diff_str: str) -> list[dict]:
    parsed = []
    for part in diff_str.split(";"):
        part = part.strip()
        if ":" not in part:
            continue
        fk, fv = [x.strip() for x in part.split(":", 1)]
        items_v = []
        for vr in re.split(r"\s+vs\.\s+", fv):
            if "=" in vr:
                cn, cv = [x.strip() for x in vr.split("=", 1)]
                items_v.append(f"{pretty_model(cn)}: {cv}")
        if items_v:
            parsed.append({"field": FIELD_PRETTY.get(fk, fk), "detail": " · ".join(items_v)})
    return parsed


def parse_xai_rationales(rationale: str) -> list[dict]:
    """Zerlegt 'model (Rolle): Text || ...' themenunabhängig in strukturierte XAI-Absätze."""
    rationale = (rationale or "").strip()
    if not rationale:
        return []
    parts = [p.strip() for p in rationale.split(" || ") if p.strip()]
    out: list[dict] = []
    matched_any = False
    for part in parts:
        m = re.match(r"^([a-zA-Z0-9_.-]+)\s*\(([^)]+)\):\s*(.*)$", part, flags=re.S)
        if m:
            matched_any = True
            out.append({
                "model": pretty_model(m.group(1)),
                "role": m.group(2).strip(),
                "text": m.group(3).strip(),
            })
        else:
            out.append({"model": "", "role": "", "text": part})
    if not matched_any:
        return [{"model": "", "role": "", "text": rationale}]
    return out


def parse_ambiguity_note(note: str) -> tuple[str, str, list[dict]]:
    note = (note or "").strip()
    if not note:
        return "", "", []
    m = re.match(r"^\[([^\]]+)\]\s*(?:\|\s*(.*))?$", note, flags=re.S)
    if not m:
        return note, "", []
    hdr, rationale = m.group(1).strip(), (m.group(2) or "").strip()
    parts = [x.strip() for x in hdr.split("|")]
    hdr_main = parts[0]
    winner = ""
    match_type = ""
    missing: list[str] = []
    for meta in parts[1:]:
        mw = re.search(r"(?:Zitat|Coder)=([a-zA-Z0-9_.-]+)", meta)
        if mw:
            winner = pretty_model(mw.group(1))
        mm = re.search(r"Match=([^|\]]+)", meta)
        if mm:
            match_type = mm.group(1).strip()
        mf = re.search(r"Fehlend=(.+)", meta)
        if mf:
            missing.extend(
                pretty_model(x.strip()) for x in mf.group(1).split(",") if x.strip()
            )
    votes = []
    if hdr_main.startswith("Konsens:"):
        who = [pretty_model(w.strip()) for w in hdr_main.replace("Konsens:", "", 1).split(",") if w.strip()]
        votes.append({"field": "Konsens", "detail": f"Alle beteiligten Modelle einig: {', '.join(who)}"})
    elif hdr_main.startswith("Mehrheitskonsolidierung"):
        mh = re.match(r"^Mehrheitskonsolidierung\s+(\d+/\d+)\s*\(([^)]+)\)", hdr_main)
        if mh:
            quorum = mh.group(1)
            who = [pretty_model(w.strip()) for w in mh.group(2).split(",") if w.strip()]
            votes.append({
                "field": "Quorum (Mehrheit)",
                "detail": f"{quorum} einig auf Region & Richtung (beteiligt: {', '.join(who)})",
            })
        colon = hdr_main.find(":")
        if colon != -1:
            votes.extend(_parse_field_diffs(hdr_main[colon + 1:]))
    elif hdr_main.startswith("Konflikt"):
        colon = hdr_main.find(":")
        if colon != -1:
            votes.extend(_parse_field_diffs(hdr_main[colon + 1:]))
    if missing:
        votes.append({"field": "Nicht extrahiert", "detail": ", ".join(missing)})
    if match_type:
        votes.append({"field": "Cluster-Match", "detail": match_type})
    return rationale, winner, votes


def select_stratified(all_rows: list[dict], target_units: list[str], total_sample: int,
                      loso_csv: Path | None, seed: int) -> list[tuple[str, dict]]:
    rng = random.Random(seed)
    picked: set[tuple[str, str]] = set()
    selected: list[tuple[str, dict]] = []

    def take(pool: list[dict], k: int, stratum: str):
        avail = [r for r in pool if (r["_corpus"], r["evidence_id"]) not in picked]
        chosen = rng.sample(avail, min(k, len(avail)))
        for r in chosen:
            picked.add((r["_corpus"], r["evidence_id"]))
            selected.append((stratum, r))

    # Optionale Priorisierung der Top-2-LOSO-Hebelstudien
    if loso_csv and loso_csv.exists():
        with loso_csv.open(encoding="utf-8-sig") as f:
            lrows = sorted(csv.DictReader(f), key=lambda x: float(x.get("delta_pp", 0)))
        for lr in lrows[:2]:
            k_each = max(1, total_sample // 4)
            pool = [
                r for r in all_rows
                if r["_corpus"] == lr.get("corpus") and r.get("source_id") == lr.get("excluded_study")
                and (not lr.get("case_unit") or r.get("case_unit") == lr.get("case_unit"))
            ]
            short_sid = lr.get("excluded_study", "LOSO").split("_")[0]
            take(pool, k_each, f"LOSO_{short_sid}_{lr.get('case_unit', '')}")

    # Smoking-Gun-/Staerkster-Testtyp-Stichprobe
    sg_k = max(1, total_sample // 5)
    sg_pool = [r for r in all_rows if r.get("test_type") == "Smoking_Gun" and (not target_units or r.get("case_unit") in target_units)]
    take(sg_pool, sg_k, "Smoking_Gun_Check")

    # Rest als geschichtete Zufallsstichprobe
    rest_k = max(0, total_sample - len(selected))
    rest_pool = [r for r in all_rows if (not target_units or r.get("case_unit") in target_units)]
    take(rest_pool, rest_k, "Zufallsstichprobe_Rest")

    rng.shuffle(selected)
    return selected


def build_html(items: list[dict], enums: dict, project_name: str, store_key: str) -> str:
    data_json = json.dumps(items, ensure_ascii=False)
    enums_json = json.dumps(enums, ensure_ascii=False)
    return f"""<!doctype html>
<html lang="de">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Blind-Review-Arbeitsblatt ({project_name}, {len(items)} Fälle)</title>
<style>
  :root {{ --blue:#004C97; --blue-light:#EEF4FA; --border:#CBD5E1; --text:#1E293B; --muted:#64748B; --ok:#15803D; --bad:#B91C1C; }}
  * {{ box-sizing: border-box; }}
  body {{ font-family:-apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,sans-serif; background:#F1F5F9; color:var(--text); margin:0; padding:0 0 80px; line-height:1.5; }}
  header {{ position:sticky; top:0; z-index:10; background:#fff; border-bottom:3px solid var(--blue); padding:11px 20px; box-shadow:0 2px 6px rgba(0,0,0,.06); }}
  .head-inner {{ max-width:980px; margin:0 auto; display:flex; flex-wrap:wrap; gap:10px; align-items:center; justify-content:space-between; }}
  header h1 {{ font-size:16.5px; margin:0; color:var(--blue); }}
  .sub {{ font-size:12px; color:var(--muted); margin-top:2px; }}
  .actions {{ display:flex; gap:7px; flex-wrap:wrap; align-items:center; }}
  .prog-wrap {{ font-size:12.5px; font-weight:700; color:var(--blue); background:var(--blue-light); padding:5px 10px; border-radius:6px; }}
  button.btn {{ border:1px solid var(--border); background:#fff; color:var(--text); padding:6px 11px; border-radius:6px; cursor:pointer; font-size:12.5px; font-weight:500; }}
  button.btn-primary {{ background:var(--blue); border-color:var(--blue); color:#fff; }}
  main {{ max-width:980px; margin:18px auto; padding:0 16px; }}
  .intro {{ background:#fff; border-left:4px solid var(--blue); padding:11px 16px; border-radius:6px; margin-bottom:16px; font-size:13px; }}
  .save-status {{ font-size:11.5px; color:var(--ok); margin-top:4px; font-weight:600; }}
  .card {{ background:#fff; border:1px solid var(--border); border-radius:10px; padding:17px 20px; margin-bottom:16px; box-shadow:0 1px 3px rgba(0,0,0,.04); }}
  .card.done {{ border-left:5px solid var(--ok); }}
  .card-top {{ display:flex; justify-content:space-between; align-items:center; gap:10px; margin-bottom:8px; flex-wrap:wrap; }}
  .top-left {{ display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
  .badge {{ background:var(--blue); color:#fff; font-weight:700; font-size:12.5px; padding:2px 9px; border-radius:99px; }}
  .meta-id {{ font-size:11.5px; color:var(--muted); font-family:monospace; }}
  .src-links {{ display:flex; gap:6px; flex-wrap:wrap; }}
  a.doc-link {{ text-decoration:none; font-size:12px; font-weight:600; padding:3px 9px; border-radius:5px; border:1px solid #BFDBFE; background:var(--blue-light); color:var(--blue); }}
  a.doc-link.md {{ border-color:var(--border); background:#F8FAFC; color:#334155; }}
  .src {{ font-size:13px; font-weight:600; color:#334155; margin-bottom:7px; }}
  blockquote {{ margin:0 0 10px; padding:11px 15px; background:#F8FAFC; border-left:3px solid #94A3B8; border-radius:4px; font-size:14.5px; line-height:1.55; color:#0F172A; }}
  .ctx-box {{ margin:0 0 12px; padding:10px 14px; background:#FFFBEB; border:1px solid #FDE68A; border-radius:6px; font-size:12.8px; color:#451A03; }}
  .ctx-box.hidden, .key-box.hidden {{ display:none; }}
  .q-row {{ margin-bottom:9px; }}
  .q-label {{ font-size:11.5px; font-weight:700; text-transform:uppercase; letter-spacing:.03em; color:var(--muted); margin-bottom:4px; }}
  .pills {{ display:flex; flex-wrap:wrap; gap:5px; }}
  .pill {{ border:1px solid var(--border); background:#fff; color:var(--text); padding:4.5px 10px; border-radius:99px; cursor:pointer; font-size:12.5px; }}
  .pill.active {{ background:var(--blue); border-color:var(--blue); color:#fff; font-weight:600; }}
  .pill.excl.active {{ background:var(--bad); border-color:var(--bad); }}
  select, input[type="text"] {{ width:100%; padding:6.5px 9px; border:1px solid var(--border); border-radius:6px; font-size:12.8px; background:#fff; }}
  .grid-2 {{ display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-top:6px; }}
  @media (max-width:680px) {{ .grid-2 {{ grid-template-columns:1fr; }} }}
  .reveal-bar {{ margin-top:11px; padding-top:9px; border-top:1px dashed var(--border); display:flex; gap:8px; align-items:center; flex-wrap:wrap; }}
  .key-box {{ margin-top:10px; padding:12px 15px; background:var(--blue-light); border:1px solid #BFDBFE; border-radius:7px; font-size:12.8px; }}
  .key-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(170px,1fr)); gap:5px 12px; margin-bottom:8px; }}
  .rationale-box {{ background:#fff; border-left:3px solid var(--blue); padding:8px 11px; border-radius:4px; margin:7px 0; }}
  .rationale-box.empty {{ border-left-color:#D97706; background:#FFFBEB; color:#78350F; }}
  .xai-title {{ font-weight:700; margin:9px 0 5px; }}
  .xai-list {{ display:flex; flex-direction:column; gap:6px; margin:0 0 9px; }}
  .xai-item {{ background:#fff; border-left:3.5px solid var(--blue); padding:7px 11px; border-radius:4px; font-size:12.6px; }}
  .xai-item.diff {{ border-left-color:#D97706; background:#FFFBEB; }}
  .xai-item.missing {{ border-left:3px dashed #94A3B8; background:#F8FAFC; color:#475569; }}
  .xai-badge {{ display:inline-block; font-size:10.5px; font-weight:700; padding:1px 7px; border-radius:99px; margin-left:6px; background:#DBEAFE; color:#1E40AF; }}
  .xai-item.diff .xai-badge {{ background:#FDE68A; color:#92400E; }}
  .xai-item.missing .xai-badge {{ background:#E2E8F0; color:#475569; }}
  .votes-list {{ margin:5px 0 0; padding-left:18px; font-size:12px; color:#334155; }}
  .match-ok {{ color:var(--ok); font-weight:700; }}
  .match-diff {{ color:var(--bad); font-weight:700; }}
</style>
</head>
<body>
<header>
  <div class="head-inner">
    <div>
      <h1>Blind-Review-Arbeitsblatt ({project_name} · {len(items)} Fälle)</h1>
      <div class="sub">Standard gegen Ankereffekt &amp; Automation Bias – erst selbst codieren, dann auflösen.</div>
      <div class="save-status" id="save-status"></div>
    </div>
    <div class="actions">
      <span class="prog-wrap" id="progress">0 / {len(items)} fertig</span>
      <button class="btn" id="btn-filter">Nur offene</button>
      <button class="btn" id="btn-import">CSV laden</button>
      <input type="file" id="file-import" accept=".csv" style="display:none">
      <button class="btn btn-primary" id="btn-export">Als CSV speichern</button>
      <button class="btn" id="btn-reset">Zurücksetzen</button>
    </div>
  </div>
</header>
<main>
  <div class="intro">
    <strong>Ablauf:</strong> (1) Zitat &amp; ggf. <em>Original-PDF / Volltext / Originalkontext</em> prüfen (KI-Labels bleiben verdeckt). (2) Felder 1–4 selbst wählen. (3) Erst danach <em>„Auflösung anzeigen“</em> klicken (zeigt KI-Begründung &amp; Einzelstimmen). (4) Speichern via <code>showSaveFilePicker()</code> direkt in den gewünschten Ordner (einmal wählen, danach 1-Klick-Speichern; Firefox nutzt Fallback-Download).
  </div>
  <div id="cards"></div>
</main>
<script>
const ITEMS = {data_json};
const ENUMS = {enums_json};
const STORE_KEY = {json.dumps(store_key)};
let state = JSON.parse(localStorage.getItem(STORE_KEY) || "{{}}");
let onlyOpen = false, savedFileHandle = null;
const esc = s => String(s ?? "").replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;").replace(/"/g,"&quot;");
const setStatus = m => document.getElementById("save-status").textContent = m;
const isDone = nr => {{ const s = state[nr] || {{}}; return s.richtung === "AUSSCHLIESSEN" || Boolean(s.region && s.phase && s.richtung && s.testtyp); }};
const save = () => {{ localStorage.setItem(STORE_KEY, JSON.stringify(state)); document.getElementById("progress").textContent = `${{ITEMS.filter(it => isDone(it.nr)).length}} / ${{ITEMS.length}} fertig`; }};
const cmp = (y, l) => !y ? "" : (y === l ? `<span class="match-ok">✓ gleich</span>` : `<span class="match-diff">✗ abweichend</span>`);
const pills = (nr, f, opts, val, excl=false) => opts.map(([v, l]) => `<button type="button" class="pill${{excl && v==='AUSSCHLIESSEN' ? ' excl' : ''}}${{val===v ? ' active' : ''}}" data-nr="${{nr}}" data-field="${{f}}" data-val="${{v}}">${{esc(l)}}</button>`).join("");
function render() {{
  const wrap = document.getElementById("cards"); wrap.innerHTML = "";
  ITEMS.forEach(it => {{
    const s = state[it.nr] || {{}}, done = isDone(it.nr);
    if (onlyOpen && done) return;
    const k = it.key, pageLbl = it.page ? ` (S. ${{it.page}})` : "";
    const links = (it.pdf_url ? `<a class="doc-link" href="${{it.pdf_url}}" target="_blank" rel="noopener">📄 Original-PDF${{pageLbl}}</a>` : "") +
                  (it.md_url ? `<a class="doc-link md" href="${{it.md_url}}" target="_blank" rel="noopener">📝 Volltext (.md)</a>` : "");
    const xaiCls = role => {{
      const r = String(role || "").toLowerCase();
      if (r.includes("abweich")) return "diff";
      if (r.includes("nicht extrahiert")) return "missing";
      return "";
    }};
    const rat = (k.rationales && k.rationales.length)
      ? `<div class="xai-title">Warum schlägt die KI das vor?</div><div class="xai-list">${{k.rationales.map(r => `<div class="xai-item ${{xaiCls(r.role)}}">${{r.model ? `<strong>${{esc(r.model)}}</strong>` : ""}}${{r.role ? `<span class="xai-badge">${{esc(r.role)}}</span>` : ""}}${{(r.model || r.role) ? "<br>" : ""}}${{esc(r.text)}}</div>`).join("")}}</div>`
      : (k.rationale
        ? `<div class="rationale-box"><strong>Warum schlägt die KI das vor?</strong><br>${{esc(k.rationale)}}</div>`
        : `<div class="rationale-box empty"><strong>Hinweis:</strong> Keine separate KI-Textbegründung gespeichert – bitte am Originalkontext prüfen.</div>`);
    const votes = (k.votes && k.votes.length) ? `<ul class="votes-list">${{k.votes.map(v => `<li><strong>${{esc(v.field)}}:</strong> ${{esc(v.detail)}}</li>`).join("")}}</ul>` : " –";
    const edgeOpts = ENUMS.edges.map(([v, l]) => `<option value="${{esc(v)}}" ${{s.kante===v?'selected':''}}>${{esc(l)}}</option>`).join("");
    const d = document.createElement("div"); d.className = "card" + (done ? " done" : "");
    d.innerHTML = `
      <div class="card-top"><div class="top-left"><span class="badge">${{it.nr}}</span><span class="meta-id">${{esc(it.id)}}</span></div><div class="src-links">${{links}}</div></div>
      <div class="src">Quelle: ${{esc(it.quelle)}}</div>
      <blockquote>„${{esc(it.zitat)}}“</blockquote>
      <div class="ctx-box ${{s.ctxShown?'':'hidden'}}"><strong>Neutraler Originalkontext (ohne KI-Labels):</strong><br>${{it.context ? esc(it.context) : "<em>Bitte direkt über PDF-/Volltext-Link öffnen.</em>"}}</div>
      <div class="q-row"><div class="q-label">1. Region</div><div class="pills">${{pills(it.nr,"region",ENUMS.regions,s.region)}}</div></div>
      <div class="q-row"><div class="q-label">2. Zeitphase</div><div class="pills">${{pills(it.nr,"phase",ENUMS.phases,s.phase)}}</div></div>
      <div class="q-row"><div class="q-label">3. Richtung</div><div class="pills">${{pills(it.nr,"richtung",ENUMS.directions,s.richtung,true)}}</div></div>
      <div class="q-row"><div class="q-label">4. Testtyp</div><div class="pills">${{pills(it.nr,"testtyp",ENUMS.testtypes,s.testtyp)}}</div></div>
      <div class="grid-2"><div><div class="q-label">5. Kante (optional)</div><select data-nr="${{it.nr}}" data-field="kante">${{edgeOpts}}</select></div><div><div class="q-label">6. Notiz (optional)</div><input type="text" value="${{esc(s.notiz||'')}}" data-nr="${{it.nr}}" data-field="notiz" placeholder="z. B. normative Empfehlung / Kontext"></div></div>
      <div class="reveal-bar">
        <button type="button" class="btn" data-action="ctx" data-nr="${{it.nr}}">${{s.ctxShown?'Originalkontext ausblenden':'Originalkontext (± Absatz)'}}</button>
        <button type="button" class="btn ${{done?'btn-primary':''}}" data-action="reveal" data-nr="${{it.nr}}">${{s.revealed?'KI-Auflösung verbergen':'Auflösung anzeigen (KI-Vorschlag)'}}</button>
        <span class="meta-id">${{done?'✓ bewertet':'Pflichtfelder (1–4) offen'}}</span>
      </div>
      <div class="key-box ${{s.revealed?'':'hidden'}}">
        <div class="key-grid">
          <div><strong>Schicht:</strong> ${{esc(k.schicht)}}</div><div><strong>Korpus:</strong> ${{esc(k.korpus)}}</div>
          <div><strong>Region:</strong> ${{esc(k.region)}} ${{cmp(s.region,k.region)}}</div><div><strong>Phase:</strong> ${{esc(k.phase)}} ${{cmp(s.phase,k.phase)}}</div>
          <div><strong>Richtung:</strong> ${{esc(k.richtung)}} ${{cmp(s.richtung,k.richtung)}}</div><div><strong>Testtyp:</strong> ${{esc(k.testtyp)}} ${{cmp(s.testtyp,k.testtyp)}}</div>
        </div>
        <div><strong>KI-Kante:</strong> <code>${{esc(k.kante)}}</code></div><div><strong>Zitat geliefert von:</strong> ${{k.winner ? esc(k.winner) : "–"}}</div>${{rat}}<div><strong>Einzelstimmen:</strong>${{votes}}</div>
      </div>`;
    wrap.appendChild(d);
  }});
  save();
}}
function buildCsv() {{
  const hdr = ["review_nr","evidence_id","schicht","korpus","human_region","human_phase","human_kante","human_richtung","human_testtyp","human_notiz","llm_region","llm_phase","llm_kante","llm_richtung","llm_testtyp"];
  const q = v => '"' + String(v ?? "").replace(/"/g,'""') + '"';
  return "\\uFEFF" + [hdr.join(";"), ...ITEMS.map(it => {{ const s = state[it.nr]||{{}}, k = it.key; return [it.nr,it.id,k.schicht,k.korpus,s.region||"",s.phase||"",s.kante||"",s.richtung||"",s.testtyp||"",s.notiz||"",k.region,k.phase,k.kante,k.richtung,k.testtyp].map(q).join(";"); }})].join("\\r\\n");
}}
function parseCsvLine(line) {{
  const out = []; let cur = "", inQ = false;
  for (let i=0;i<line.length;i++) {{ const ch = line[i]; if (inQ) {{ if (ch==='"'&&line[i+1]==='"'){{cur+='"';i++;}} else if (ch==='"') inQ=false; else cur+=ch; }} else {{ if (ch==='"') inQ=true; else if (ch===';'){{out.push(cur);cur="";}} else cur+=ch; }} }}
  out.push(cur); return out;
}}
document.getElementById("cards").addEventListener("click", e => {{
  const b = e.target.closest("button"); if (!b||!b.dataset.nr) return;
  const nr = b.dataset.nr; state[nr] = state[nr] || {{}};
  if (b.dataset.action === "reveal") state[nr].revealed = !state[nr].revealed;
  else if (b.dataset.action === "ctx") state[nr].ctxShown = !state[nr].ctxShown;
  else if (b.dataset.field) state[nr][b.dataset.field] = state[nr][b.dataset.field] === b.dataset.val ? "" : b.dataset.val;
  render();
}});
document.getElementById("cards").addEventListener("change", e => {{ const el = e.target; if (!el.dataset.nr||!el.dataset.field) return; state[el.dataset.nr]=state[el.dataset.nr]||{{}}; state[el.dataset.nr][el.dataset.field]=el.value; save(); }});
document.getElementById("cards").addEventListener("input", e => {{ const el = e.target; if (el.tagName!=="INPUT"||!el.dataset.nr||!el.dataset.field) return; state[el.dataset.nr]=state[el.dataset.nr]||{{}}; state[el.dataset.nr][el.dataset.field]=el.value; save(); }});
document.getElementById("btn-filter").addEventListener("click", e => {{ onlyOpen=!onlyOpen; e.target.textContent=onlyOpen?"Alle anzeigen":"Nur offene"; render(); }});
document.getElementById("btn-reset").addEventListener("click", () => {{ if (!confirm("Alle gespeicherten Eingaben löschen?")) return; state={{}}; savedFileHandle=null; localStorage.removeItem(STORE_KEY); setStatus(""); render(); }});
document.getElementById("btn-export").addEventListener("click", async () => {{
  const content = buildCsv();
  if (window.showSaveFilePicker) {{
    try {{
      if (!savedFileHandle) savedFileHandle = await window.showSaveFilePicker({{ suggestedName:"blind_review_ausgefuellt.csv", types:[{{description:"CSV",accept:{{"text/csv":[".csv"]}}}}] }});
      const w = await savedFileHandle.createWritable(); await w.write(content); await w.close();
      setStatus("✓ Direkt gespeichert: " + savedFileHandle.name + " (" + new Date().toLocaleTimeString("de-DE") + ")"); return;
    }} catch (err) {{ if (err && err.name==="AbortError") return; savedFileHandle = null; }}
  }}
  const a = document.createElement("a"); a.href = URL.createObjectURL(new Blob([content], {{type:"text/csv;charset=utf-8;"}})); a.download = "blind_review_ausgefuellt.csv"; a.click(); URL.revokeObjectURL(a.href);
  setStatus("Download gestartet (Browser-Download-Ordner).");
}});
document.getElementById("btn-import").addEventListener("click", () => document.getElementById("file-import").click());
document.getElementById("file-import").addEventListener("change", async e => {{
  const f = e.target.files[0]; if (!f) return;
  const lines = (await f.text()).replace(/^\\uFEFF/,"").split(/\\r?\\n/).filter(l=>l.trim());
  const hdr = parseCsvLine(lines[0]), col = n => hdr.indexOf(n); let n=0;
  for (let i=1;i<lines.length;i++) {{ const c=parseCsvLine(lines[i]), nr=c[col("review_nr")]; if (!nr) continue; state[nr]=state[nr]||{{}}; state[nr].region=c[col("human_region")]||""; state[nr].phase=c[col("human_phase")]||""; state[nr].kante=c[col("human_kante")]||""; state[nr].richtung=c[col("human_richtung")]||""; state[nr].testtyp=c[col("human_testtyp")]||""; state[nr].notiz=c[col("human_notiz")]||""; n++; }}
  setStatus(`✓ ${{n}} Zeilen aus ${{f.name}} geladen.`); render();
}});
render();
</script>
</body>
</html>
"""


def generate_blind_review(
    config_path: str | Path,
    corpora: list[str],
    out_dir_path: str | Path,
    sources_dirs: list[str] | None = None,
    loso_csv: str | None = None,
    sample: int = 30,
    seed: int = 20261220,
    prefix: str = "blind_review",
) -> dict:
    """Erzeugt interaktives Blind-Review-HTML sowie Bogen-/Schluessel-CSVs."""
    cfg = json.loads(Path(config_path).read_text(encoding="utf-8"))
    enums = derive_enums_from_config(cfg)
    out_dir = Path(out_dir_path).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows = []
    for spec in corpora:
        if "=" in spec:
            label, jpath = spec.split("=", 1)
        else:
            p = Path(spec)
            label, jpath = p.parent.name, spec
        data = json.loads(Path(jpath).read_text(encoding="utf-8"))
        for ev in data.get("evidences", []):
            ev["_corpus"] = label
            all_rows.append(ev)

    pdfs, mds = index_sources([Path(s).resolve() for s in (sources_dirs or [])])
    selected = select_stratified(all_rows, enums["target_units"], sample, Path(loso_csv) if loso_csv else None, seed)

    items = []
    bogen_path = out_dir / f"{prefix}_bogen.csv"
    key_path = out_dir / f"{prefix}_schluessel.csv"
    with bogen_path.open("w", encoding="utf-8-sig", newline="") as fb, key_path.open("w", encoding="utf-8-sig", newline="") as fk:
        wb = csv.writer(fb, delimiter=";")
        wk = csv.writer(fk, delimiter=";")
        wb.writerow(["review_nr", "evidence_id", "quelle", "originalzitat", "DEINE_region", "DEINE_phase", "DEINE_kante", "DEINE_richtung", "DEIN_testtyp", "notiz_oder_ausschluss"])
        wk.writerow(["review_nr", "evidence_id", "schicht", "korpus", "llm_region", "llm_phase", "llm_kante", "llm_richtung", "llm_testtyp", "llm_konflikt_note"])
        for i, (stratum, ev) in enumerate(selected, start=1):
            nr = f"BR-{i:02d}"
            sid = ev.get("source_id", "")
            quote = (ev.get("evidence_quote") or "").replace("\n", " ")
            cit = ev.get("source_citation") or sid
            md_p = find_md(mds, ev["_corpus"], sid)
            pdf_p = find_pdf(pdfs, sid, md_p.name if md_p else "")
            ctx, pnum = extract_context_and_page(md_p, quote, cit)
            rat, winner, votes = parse_ambiguity_note(ev.get("ambiguity_note", ""))
            kante = f"{ev.get('source_node', '')} -> {ev.get('target_node', '')}"
            wb.writerow([nr, ev["evidence_id"], cit, quote, "", "", "", "", "", ""])
            wk.writerow([nr, ev["evidence_id"], stratum, ev["_corpus"], ev.get("case_unit", ""), ev.get("phase", ""), kante, ev.get("mechanism_direction", ""), ev.get("test_type", ""), ev.get("ambiguity_note", "")])
            items.append({
                "nr": nr, "id": ev["evidence_id"], "quelle": cit, "page": pnum, "zitat": quote,
                "context": ctx,
                "pdf_url": rel_url(pdf_p, out_dir, pnum) if pdf_p else "",
                "md_url": rel_url(md_p, out_dir) if md_p else "",
                "key": {
                    "schicht": stratum, "korpus": ev["_corpus"],
                    "region": ev.get("case_unit", ""), "phase": ev.get("phase", ""),
                    "kante": kante, "richtung": ev.get("mechanism_direction", ""),
                    "testtyp": ev.get("test_type", ""),
                    "rationale": rat, "rationales": parse_xai_rationales(rat),
                    "winner": winner, "votes": votes,
                },
            })

    proj = cfg.get("project_name", "ProcessTracing")
    store_key = f"pt_blind_review_{norm(proj)}_{prefix}"
    html_path = out_dir / f"{prefix}_arbeitsblatt.html"
    html_path.write_text(build_html(items, enums, proj, store_key), encoding="utf-8")
    return {
        "html_path": str(html_path),
        "bogen_path": str(bogen_path),
        "key_path": str(key_path),
        "items": len(items),
        "pdf_links": sum(1 for x in items if x["pdf_url"]),
        "md_links": sum(1 for x in items if x["md_url"]),
        "with_rationale": sum(1 for x in items if x["key"]["rationale"]),
    }


def main():
    ap = argparse.ArgumentParser(description="Generisches Blind-Review-HTML-Arbeitsblatt")
    ap.add_argument("--config", required=True, help="Study-Config JSON")
    ap.add_argument("--corpus", action="append", required=True, help="label=path/to/quorum2_verified.json (wiederholbar)")
    ap.add_argument("--sources-dir", action="append", default=[], help="Quellordner fuer PDF-/MD-Links (wiederholbar)")
    ap.add_argument("--out-dir", required=True, help="Zielordner")
    ap.add_argument("--loso-csv", default=None, help="Optional: LOSO-CSV zur Priorisierung")
    ap.add_argument("--sample", type=int, default=30, help="Stichprobengroesse (Standard: 30)")
    ap.add_argument("--seed", type=int, default=20261220)
    ap.add_argument("--prefix", default="blind_review", help="Dateipraefix")
    args = ap.parse_args()
    res = generate_blind_review(
        args.config, args.corpus, args.out_dir,
        sources_dirs=args.sources_dir, loso_csv=args.loso_csv,
        sample=args.sample, seed=args.seed, prefix=args.prefix,
    )
    print(f"OK: {res['html_path']} ({res['items']} items, PDF={res['pdf_links']}, MD={res['md_links']}, rationale={res['with_rationale']})")


if __name__ == "__main__":
    main()
