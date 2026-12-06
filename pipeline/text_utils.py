"""Gemeinsame Textnormalisierung für Evidenzzitate."""

import re
import unicodedata


def normalize_quote(quote: str) -> str:
    """Normalisiert Zitate für Vergleiche ohne Satzzeichen- und Großschreibungsunterschiede."""
    cleaned = unicodedata.normalize("NFKC", quote.lower())
    cleaned = re.sub(r"[\W_]+", " ", cleaned, flags=re.UNICODE)
    return " ".join(cleaned.split())
