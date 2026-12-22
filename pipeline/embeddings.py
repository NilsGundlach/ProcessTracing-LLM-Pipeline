"""embeddings.py — Gemeinsames, themenunabhaengiges Embedding-Hilfsmodul (Ollama).

Verwendet ausschliesslich Python-Standardbibliothek und NumPy (keine harte
Abhaengigkeit auf sklearn oder requests). Unterstuetzt optionales Caching
(*.npz) sowie eine injizierbare ``embed_fn`` fuer Offline-Unit-Tests.
"""
from __future__ import annotations

import json
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from pipeline.text_utils import detect_language

DEFAULT_EMBED_MODEL = "embeddinggemma-2:440m"
DEFAULT_EMBED_URL = "http://localhost:11434/api/embed"

EmbedFn = Callable[[Sequence[str]], np.ndarray]


def l2_normalize(arr: np.ndarray) -> np.ndarray:
    """L2-normalisiert eine 1D- oder 2D-Embedding-Matrix sicher (float32)."""
    mat = np.asarray(arr, dtype=np.float32)
    if mat.size == 0:
        return mat
    if mat.ndim == 1:
        norm = float(np.linalg.norm(mat))
        return mat / (norm if norm > 0.0 else 1.0)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    return mat / norms


def ollama_embed_texts(
    texts: Sequence[str],
    model: str = DEFAULT_EMBED_MODEL,
    url: str = DEFAULT_EMBED_URL,
    batch_size: int = 32,
    keep_alive: str = "10m",
    timeout: int = 180,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """Berechnet L2-normalisierte Embeddings in Batches ueber Ollama /api/embed."""
    items = [str(t or "") for t in texts]
    if not items:
        return np.zeros((0, 0), dtype=np.float32)
    if batch_size < 1:
        raise ValueError("batch_size muss mindestens 1 sein.")

    chunks: list[np.ndarray] = []
    n = len(items)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        payload = json.dumps(
            {
                "model": model,
                "input": items[start:end],
                "keep_alive": keep_alive,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            url,
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
        except urllib.error.URLError as exc:
            raise RuntimeError(
                f"Ollama Embedding-API unter '{url}' (Modell '{model}') nicht erreichbar: {exc}"
            ) from exc
        except (TimeoutError, json.JSONDecodeError, KeyError) as exc:
            raise RuntimeError(
                f"Fehlerhafte Antwort der Ollama Embedding-API unter '{url}' (Batch {start}:{end}): {exc}"
            ) from exc

        emb = data.get("embeddings")
        if not emb or len(emb) != (end - start):
            raise RuntimeError(
                f"Unerwartete Embedding-Anzahl von '{url}': erwartet {end - start}, erhalten {0 if not emb else len(emb)}."
            )
        chunks.append(l2_normalize(np.asarray(emb, dtype=np.float32)))
        if progress_cb is not None:
            progress_cb(end, n)

    return np.vstack(chunks).astype(np.float32)


def load_or_compute_embeddings(
    texts: Sequence[str],
    item_ids: Sequence[str],
    cache_path: Optional[Path] = None,
    model: str = DEFAULT_EMBED_MODEL,
    url: str = DEFAULT_EMBED_URL,
    batch_size: int = 32,
    embed_fn: Optional[EmbedFn] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """Laedt Embeddings aus .npz-Cache bei exaktem ID-/Modell-Match, sonst Neuberechnung."""
    if len(texts) != len(item_ids):
        raise ValueError("texts und item_ids muessen dieselbe Laenge haben.")
    ids_arr = np.asarray([str(i) for i in item_ids])

    if cache_path is not None and Path(cache_path).is_file():
        with np.load(cache_path, allow_pickle=True) as z:
            cached_model = str(z["model"]) if "model" in z else ""
            cached_ids = np.asarray(z["ids"]).astype(str) if "ids" in z else None
            if (
                cached_model == model
                and cached_ids is not None
                and cached_ids.shape == ids_arr.shape
                and bool(np.array_equal(cached_ids, ids_arr))
                and "embeddings" in z
            ):
                return l2_normalize(np.asarray(z["embeddings"], dtype=np.float32))

    if embed_fn is not None:
        mat = l2_normalize(np.asarray(embed_fn(texts), dtype=np.float32))
    else:
        mat = ollama_embed_texts(
            texts,
            model=model,
            url=url,
            batch_size=batch_size,
            progress_cb=progress_cb,
        )

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, embeddings=mat, model=model, ids=ids_arr)
    return mat


def detect_language_heuristic(text: str) -> str:
    """Leichte Stoppwort-Heuristik fuer 'de', 'en', 'fr' oder 'other'."""
    return detect_language(text, uppercase=False)
