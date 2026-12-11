"""Deterministische Qualitätskontrollen (Zitat-Check, Sekundärzitate, Atom-Write)."""

import os
import re
import tempfile
from typing import List

from pipeline.chunking import long_path


def read_text_long(path: str | os.PathLike[str], encoding: str = "utf-8") -> str:
    """Liest Textdateien Windows-MAX_PATH-sicher über long_path."""
    abs_path = long_path(os.path.abspath(path))
    with open(abs_path, "r", encoding=encoding) as f:
        return f.read()


def atomic_write_text(path: str | os.PathLike[str], content: str):
    """Schreibt Dateien atomar via temporärer Datei + os.replace."""
    abs_path = long_path(os.path.abspath(path))
    directory = long_path(os.path.dirname(os.path.abspath(path)))
    os.makedirs(directory, exist_ok=True)
    fd, temp_path = tempfile.mkstemp(prefix=".pt-", suffix=".tmp", dir=directory)
    temp_long = long_path(temp_path)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(content)
        os.replace(temp_long, abs_path)
    except Exception:
        if os.path.exists(temp_long):
            os.unlink(temp_long)
        raise


def verify_quote_in_chunk(
    quote: str,
    chunk_text: str,
    overlap_threshold: float = 0.70,
) -> bool | None:
    """Gibt None zurück, wenn ein kurzes Zitat nicht sicher automatisch prüfbar ist."""
    norm_chunk = re.sub(r"[^a-z0-9äöüß]+", " ", chunk_text.lower()).strip()
    normalized_quote = re.sub(r"[^a-z0-9äöüß]+", " ", quote.lower()).strip()
    words = [w for w in normalized_quote.split() if len(w) >= 4]
    if len(words) < 4:
        padded_chunk = f" {norm_chunk} "
        padded_quote = f" {normalized_quote} "
        return True if normalized_quote and padded_quote in padded_chunk else None
    chunk_tokens = set(norm_chunk.split())
    if (sum(1 for w in words if w in chunk_tokens) / len(words)) >= overlap_threshold:
        return True
    raw_words = re.sub(r"[^a-z0-9äöüß]+", " ", quote.lower()).split()
    for i in range(max(0, len(raw_words) - 4)):
        if " ".join(raw_words[i:i + 5]) in norm_chunk:
            return True
    return False


def detect_secondary_citations(
    quote: str,
    citation: str,
    own_citation_prefix: str,
    author_keywords: List[str],
) -> List[str]:
    """Erkennt Verweise auf andere bekannte Korpus-Autoren (Inter-Studien-Zitierketten)."""
    own_lower = own_citation_prefix.lower()
    haystack = f"{quote} {citation}".lower()
    hits = []
    for author in author_keywords:
        a_low = author.lower()
        if a_low in own_lower:
            continue
        if re.search(rf"\b{re.escape(a_low)}\b", haystack):
            hits.append(author)
    return hits
