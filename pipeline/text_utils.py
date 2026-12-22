"""Gemeinsame Textnormalisierung und Sprachheuristik für Evidenzzitate."""

import re
import unicodedata

_STOPWORDS_LANG = {
    "en": {
        "the", "and", "of", "to", "in", "is", "for", "with", "that", "as",
        "on", "are", "by", "from", "was", "were", "has", "have", "been", "not",
        "their", "which", "this", "these", "also", "between", "into", "against",
        "who", "they", "more", "than", "after", "when", "while", "such", "many",
    },
    "fr": {
        "le", "la", "les", "des", "du", "de", "et", "en", "un", "une", "est",
        "sont", "dans", "pour", "par", "sur", "avec", "qui", "que", "plus",
        "aux", "ce", "ces", "cette", "ont", "été", "pas", "leur", "leurs",
        "mais", "ou", "entre", "contre", "après", "avant", "selon", "sans",
    },
    "de": {
        "der", "die", "das", "und", "den", "des", "dem", "ein", "eine", "einer",
        "eines", "ist", "sind", "war", "waren", "für", "mit", "von", "auf",
        "aus", "bei", "nach", "über", "unter", "durch", "nicht", "auch", "als",
        "dass", "sich", "wird", "werden", "wurde", "wurden", "aber", "oder",
    },
}
_LANG_TOKEN_RE = re.compile(r"[a-zàâçéèêëîïôûùüÿñæœäöß]+", flags=re.IGNORECASE)


def normalize_quote(quote: str) -> str:
    """Normalisiert Zitate für Vergleiche ohne Satzzeichen- und Großschreibungsunterschiede."""
    cleaned = unicodedata.normalize("NFKC", (quote or "").lower())
    cleaned = re.sub(r"[\W_]+", " ", cleaned, flags=re.UNICODE)
    return " ".join(cleaned.split())


def detect_language(text: str, uppercase: bool = False) -> str:
    """Leichte Stoppwort-Heuristik für 'de', 'en', 'fr' oder 'other' (bzw. Großbuchstaben)."""
    tokens = _LANG_TOKEN_RE.findall((text or "").lower())
    if not tokens:
        return "OTHER" if uppercase else "other"
    counts = {lang: 0 for lang in _STOPWORDS_LANG}
    for tok in tokens:
        for lang, sw in _STOPWORDS_LANG.items():
            if tok in sw:
                counts[lang] += 1
    best_lang, best_cnt = max(counts.items(), key=lambda kv: kv[1])
    if best_cnt == 0:
        return "OTHER" if uppercase else "other"
    return best_lang.upper() if uppercase else best_lang
