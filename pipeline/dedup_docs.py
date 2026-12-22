"""dedup_docs.py — Stufe 1: Themenunabhaengige Dokument-Deduplizierung (Ollama).

Erkennt sowohl nahezu wortgleiche Dubletten als auch Paraphrasen und
sprachuebergreifende Uebersetzungen (z. B. FR <-> EN) VOR dem LLM-Lauf.
Strikt read-only: es werden niemals Quelldateien veraendert oder geloescht!
"""
from __future__ import annotations

import csv
import re
import time
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from pipeline.embeddings import (
    DEFAULT_EMBED_PROVIDER,
    EmbedFn,
    detect_language_heuristic,
    embed_texts,
    l2_normalize,
    resolve_embed_settings,
)
from pipeline.qa_checks import atomic_write_text, read_text_long

_WORD_RE = re.compile(r"[a-z0-9àâçéèêëîïôûùüÿñæœäöß]{3,}", flags=re.IGNORECASE)
_FRONTMATTER_RE = re.compile(r"\A---\s*\n.*?\n---\s*\n", flags=re.DOTALL)
_CODEBLOCK_RE = re.compile(r"```.*?```", flags=re.DOTALL)


def _extract_head_text(md_path: Path, max_words: int = 1500) -> str:
    raw = read_text_long(md_path)
    cleaned = _FRONTMATTER_RE.sub("", raw)
    cleaned = _CODEBLOCK_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    words = cleaned.split(" ")[:max_words]
    return f"{md_path.stem}\n" + " ".join(words)


def _lexical_jaccard(text_a: str, text_b: str) -> float:
    ta = set(_WORD_RE.findall((text_a or "").lower()))
    tb = set(_WORD_RE.findall((text_b or "").lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def dedup_documents(
    input_dirs: Sequence[Path | str],
    out_dir: Path | str,
    threshold: float = 0.90,
    max_words: int = 450,
    provider: str = DEFAULT_EMBED_PROVIDER,
    model: Optional[str] = None,
    url: Optional[str] = None,
    batch_size: int = 8,
    embed_fn: Optional[EmbedFn] = None,
) -> dict:
    """Sucht semantische Dokument-Dubletten (read-only) und schreibt CSV/MD-Bericht."""
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold muss zwischen 0.0 und 1.0 liegen.")
    if max_words < 10:
        raise ValueError("max_words muss mindestens 10 sein.")
    norm_provider, eff_model, _endpoint, _api_key = resolve_embed_settings(provider, model, url)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    docs: list[dict] = []
    seen_resolved: set[Path] = set()
    for raw_dir in input_dirs:
        root = Path(raw_dir).resolve()
        if not root.exists():
            raise FileNotFoundError(f"Eingabeverzeichnis nicht gefunden: {root}")
        files = sorted(
            p for p in root.rglob("*")
            if p.is_file()
            and p.suffix.lower() in {".md", ".markdown"}
            and p.name.lower() != "readme.md"
        )
        for fp in files:
            rp = fp.resolve()
            if rp in seen_resolved:
                continue
            seen_resolved.add(rp)
            head = _extract_head_text(fp, max_words=max_words)
            docs.append({
                "path": fp,
                "root": root,
                "folder": fp.parent.name,
                "rel_path": str(fp.relative_to(root)),
                "stem": fp.stem,
                "lang": detect_language_heuristic(head),
                "head_text": head,
            })

    n = len(docs)
    pairs: list[dict] = []
    if n >= 2:
        texts = [d["head_text"] for d in docs]
        if embed_fn is not None:
            E = l2_normalize(np.asarray(embed_fn(texts), dtype=np.float32))
        else:
            t0 = time.time()
            last_log = [0]

            def _progress(done: int, total: int) -> None:
                if done == total or done - last_log[0] >= 48:
                    last_log[0] = done
                    elapsed = max(time.time() - t0, 0.01)
                    print(f"  dedup-docs: Embedded {done}/{total} ({done / elapsed:.2f} dok/s, {elapsed:.1f}s)", flush=True)

            E = embed_texts(
                texts,
                provider=norm_provider,
                model=eff_model,
                url=url,
                batch_size=batch_size,
                progress_cb=_progress,
            )
        sims = E @ E.T
        iu, ju = np.triu_indices(n, k=1)
        scores = sims[iu, ju]
        mask = scores >= threshold
        idx_a, idx_b, sc_sel = iu[mask], ju[mask], scores[mask]
        order = np.argsort(-sc_sel)
        for pos in order:
            a, b = int(idx_a[pos]), int(idx_b[pos])
            da, db = docs[a], docs[b]
            jac = _lexical_jaccard(da["head_text"], db["head_text"])
            typ = "Nahezu-Wortlaut" if jac >= 0.35 else "Paraphrase/Übersetzung"
            pairs.append({
                "cosine": round(float(sc_sel[pos]), 4),
                "jaccard_lex": round(jac, 4),
                "typ": typ,
                "same_folder": da["folder"] == db["folder"],
                "lang_a": da["lang"],
                "lang_b": db["lang"],
                "rel_path_a": da["rel_path"],
                "rel_path_b": db["rel_path"],
            })

    csv_path = out_path / "dedup_review_report.csv"
    fieldnames = [
        "cosine", "jaccard_lex", "typ", "same_folder",
        "lang_a", "lang_b", "rel_path_a", "rel_path_b",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, delimiter=";")
        w.writeheader()
        w.writerows(pairs)

    n_verbatim = sum(1 for r in pairs if r["typ"] == "Nahezu-Wortlaut")
    n_para = sum(1 for r in pairs if r["typ"] == "Paraphrase/Übersetzung")
    n_cross_lang = sum(1 for r in pairs if r["lang_a"] != r["lang_b"])

    md_lines = [
        "# Dokument-Deduplizierungs-Prüfbericht (Stufe 1, read-only)",
        "",
        f"- Geprüfte Dokumente (`.md`/`.markdown`): **`{n}`**",
        f"- Embedding-Modell: `{eff_model}` (Provider: `{norm_provider}`, `max_words = {max_words}`, Schwelle `cosine >= {threshold:.2f}`)",
        f"- Verdächtige Paare gesamt: **`{len(pairs)}`** (`{n_verbatim}` Nahezu-Wortlaut, **`{n_para}` Paraphrase/Übersetzung**, `{n_cross_lang}` sprachübergreifend)",
        "- **Hinweis:** Es wurden keine Quelldateien verändert oder gelöscht.",
        "",
    ]
    if pairs:
        md_lines += [
            "| Cosine | Jaccard | Typ | Gleicher Ordner | Sprachen | Dokument A | Dokument B |",
            "| :---: | :---: | :--- | :---: | :---: | :--- | :--- |",
        ]
        for r in pairs[:100]:
            md_lines.append(
                f"| `{r['cosine']:.3f}` | `{r['jaccard_lex']:.2f}` | {r['typ']} | "
                f"{'Ja' if r['same_folder'] else 'Nein'} | `{r['lang_a']}↔{r['lang_b']}` | "
                f"`{r['rel_path_a']}` | `{r['rel_path_b']}` |"
            )
        if len(pairs) > 100:
            md_lines.append(f"\n*(Top 100 von {len(pairs)} Paaren gezeigt; vollständige Liste in `dedup_review_report.csv`.)*")
    else:
        md_lines.append("Keine verdächtigen Dokumentpaare oberhalb der Schwelle gefunden.")

    md_path = out_path / "dedup_review_report.md"
    atomic_write_text(md_path, "\n".join(md_lines) + "\n")

    return {
        "document_count": n,
        "flagged_pairs": len(pairs),
        "verbatim_pairs": n_verbatim,
        "paraphrase_or_translation_pairs": n_para,
        "cross_language_pairs": n_cross_lang,
        "csv_path": str(csv_path),
        "md_path": str(md_path),
    }
