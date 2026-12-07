"""Einlesen von Markdown und durchsuchbaren PDFs."""

import re
from pathlib import Path
from typing import List, Tuple

from pipeline.chunking import long_path


_PAGE_MARKER = re.compile(r"\*\*\[Originalseite\s+\d+\]\*\*")


def read_source_text(path: str | Path) -> Tuple[str, int, List[int]]:
    """Liest Markdown oder die Textebene eines PDFs und meldet Seiten ohne Text."""
    source_path = Path(path)
    if not source_path.is_file():
        raise FileNotFoundError(f"Eingabedatei nicht gefunden: {source_path}")

    suffix = source_path.suffix.lower()
    if suffix in (".md", ".markdown"):
        with open(long_path(str(source_path)), encoding="utf-8-sig") as source_file:
            text = source_file.read()
        page_count = len(_PAGE_MARKER.findall(text))
        return text, page_count, []
    if suffix != ".pdf":
        raise ValueError(
            f"Nicht unterstütztes Format '{suffix}'. Unterstützt werden .md, .markdown und .pdf."
        )

    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError(
            "PDF-Lesen benötigt pypdf. Installieren Sie die Projekt-Abhängigkeiten "
            "mit 'python -m pip install -r requirements.txt'."
        ) from exc

    page_texts = []
    pages_without_text = []
    document = PdfReader(long_path(str(source_path)))
    if document.is_encrypted:
        raise ValueError(f"Das PDF ist passwortgeschützt: {source_path.name}")
    for index, page in enumerate(document.pages, start=1):
        page_text = (page.extract_text() or "").strip()
        if not page_text:
            pages_without_text.append(index)
            continue
        page_texts.append(f"**[Originalseite {index}]**\n{page_text}")

    if not page_texts:
        raise ValueError(
            f"Im PDF '{source_path.name}' wurde keine Textebene gefunden. "
            "Gescannte PDFs benötigen OCR; OCR wird derzeit nicht unterstützt."
        )
    return "\n\n".join(page_texts), len(document.pages), pages_without_text
