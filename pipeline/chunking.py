"""Chunking von Markdown-, PDF- und seitenmarkierten Quellen."""

import os
import re
from typing import List, Tuple


_PAGE_MARKER = re.compile(
    r"\*\*\[Originalseite\s+(\d+)\]\*\*(?:\s*\*\(PDF-Seite\s+\d+\)\*)?"
)
_BIBLIOGRAPHY_HEADING = re.compile(
    r"(?im)^\s*(?:#{1,4}\s*)?[\*_]{0,2}"
    r"(?:references(?:\s+bibliographiques)?|r[eé]f[eé]rences(?:\s+bibliographiques)?|bibliography|bibliographie|literature cited|literaturverzeichnis|quellenverzeichnis|disclosure statement|notes on contributor)"
    r"(?:[\*_]{1,2}(?=$|\s|:)|\b)"
)


def long_path(path: str) -> str:
    r"""Aktiviert Windows-Long-Path-Unterstützung (\\?\) für lange Pfade."""
    abs_path = os.path.abspath(path)
    if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
        return "\\\\?\\" + abs_path
    return abs_path


def _validate_chunk_settings(pages_per_chunk: int, overlap_pages: int, max_chars: int):
    if pages_per_chunk < 1:
        raise ValueError("pages_per_chunk muss mindestens 1 sein.")
    if overlap_pages < 0 or overlap_pages >= pages_per_chunk:
        raise ValueError("overlap_pages muss in [0, pages_per_chunk) liegen.")
    if max_chars < 300:
        raise ValueError("max_chars muss mindestens 300 sein.")


def _split_by_length(text: str, max_chars: int, overlap_chars: int) -> List[str]:
    """Teilt langen Text bevorzugt an Absatz- oder Zeilengrenzen, ohne Text abzuschneiden."""
    text = text.strip()
    if not text:
        return []
    overlap_chars = max(0, min(overlap_chars, max_chars - 1))
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        if end < len(text):
            boundary = max(
                text.rfind("\n\n", start, end),
                text.rfind("\n", start, end),
                text.rfind(" ", start, end),
            )
            if boundary > start + max_chars // 2:
                end = boundary
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end >= len(text):
            break
        start = max(start + 1, end - overlap_chars)
    return chunks


def detect_pages_and_cutoff(raw_markdown: str) -> Tuple[List[Tuple[int, str]], dict | None]:
    """Extrahiert seitenmarkierte Inhalte und dokumentiert einen ggf. angewandten Bibliographie-Cutoff."""
    markers = list(_PAGE_MARKER.finditer(raw_markdown))
    if not markers:
        return [], None

    pages: List[Tuple[int, str]] = []
    cutoff_info: dict | None = None
    for index, marker in enumerate(markers):
        page_number = int(marker.group(1))
        end = markers[index + 1].start() if index + 1 < len(markers) else len(raw_markdown)
        page_text = raw_markdown[marker.end():end].strip()
        if index >= len(markers) * 0.5:
            bibliography = _BIBLIOGRAPHY_HEADING.search(page_text)
            if bibliography:
                before_bibliography = page_text[:bibliography.start()].strip()
                kept_prefix = len(before_bibliography) >= 200
                if kept_prefix:
                    pages.append((page_number, before_bibliography))
                heading_line = bibliography.group(0).strip().splitlines()[0][:120]
                cutoff_info = {
                    "page": page_number,
                    "heading": heading_line,
                    "total_pages": len(markers),
                    "pages_dropped": len(markers) - index - (1 if kept_prefix else 0),
                    "kept_page_prefix": kept_prefix,
                }
                break
        pages.append((page_number, page_text))
    return pages, cutoff_info


def inspect_markdown_cutoff(raw_markdown: str) -> dict | None:
    """Gibt das Bibliographie-Cutoff-Metadatum zurueck (oder None, falls kein Cutoff greift)."""
    return detect_pages_and_cutoff(raw_markdown)[1]


def _pages_from_markdown(raw_markdown: str) -> List[Tuple[int, str]]:
    return detect_pages_and_cutoff(raw_markdown)[0]


def chunk_page_texts(
    pages: List[Tuple[int, str]],
    pages_per_chunk: int = 3,
    overlap_pages: int = 1,
    max_chars: int = 24000,
    overlap_chars: int = 1000,
) -> Tuple[List[Tuple[int, int, str]], int, List[Tuple[int, int]]]:
    """Chunks nummerierte Seiten und splittet überlange Chunks statt Inhalte abzuschneiden."""
    _validate_chunk_settings(pages_per_chunk, overlap_pages, max_chars)
    if not pages:
        raise ValueError("Die Quelle enthält keine auswertbaren Textseiten.")

    chunks = []
    step = pages_per_chunk - overlap_pages
    for start in range(0, len(pages), step):
        selected_pages = pages[start:start + pages_per_chunk]
        page_start, page_end = selected_pages[0][0], selected_pages[-1][0]
        page_text = "\n\n".join(
            f"**[Originalseite {number}]**\n{text}" for number, text in selected_pages
        )
        if len(page_text) <= max_chars:
            chunks.append((page_start, page_end, page_text))
            continue

        for page_number, text in selected_pages:
            page_marker = f"**[Originalseite {page_number}]**\n"
            for part in _split_by_length(
                text,
                max_chars - len(page_marker),
                overlap_chars,
            ):
                chunks.append((page_number, page_number, page_marker + part))
    return chunks, len(pages), []


def chunk_markdown_text(
    raw_markdown: str,
    pages_per_chunk: int = 3,
    overlap_pages: int = 1,
    max_chars: int = 24000,
    overlap_chars: int = 1000,
) -> Tuple[List[Tuple[int, int, str]], int, List[Tuple[int, int]]]:
    """Chunked Markdown mit Originalseitenmarkern oder fortlaufend nach Zeichen."""
    _validate_chunk_settings(pages_per_chunk, overlap_pages, max_chars)
    pages = _pages_from_markdown(raw_markdown)
    if pages:
        return chunk_page_texts(
            pages,
            pages_per_chunk=pages_per_chunk,
            overlap_pages=overlap_pages,
            max_chars=max_chars,
            overlap_chars=overlap_chars,
        )

    plain_chunks = _split_by_length(raw_markdown, max_chars, overlap_chars)
    numbered_chunks = [
        (index, index, text) for index, text in enumerate(plain_chunks, start=1)
    ]
    return numbered_chunks, len(numbered_chunks), []


def chunk_markdown_pages(
    md_path: str,
    pages_per_chunk: int = 3,
    overlap_pages: int = 1,
    max_chars: int = 24000,
    overlap_chars: int = 1000,
) -> Tuple[List[Tuple[int, int, str]], int, List[Tuple[int, int]]]:
    """Liest UTF-8-Markdown und zerlegt es in Chunks."""
    with open(long_path(md_path), encoding="utf-8-sig") as source_file:
        raw_markdown = source_file.read()
    return chunk_markdown_text(
        raw_markdown,
        pages_per_chunk=pages_per_chunk,
        overlap_pages=overlap_pages,
        max_chars=max_chars,
        overlap_chars=overlap_chars,
    )
