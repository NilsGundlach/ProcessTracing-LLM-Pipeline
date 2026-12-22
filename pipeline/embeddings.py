"""embeddings.py — Provider-agnostisches Embedding-Modul (KI:connect, OpenAI-kompatibel, Ollama).

Standard-Provider ist ``kiconnect`` mit ``inferenz-qwen3-embedding-8b`` (4096d).
Lokales Ollama (``embeddinggemma-2:440m``) bleibt als Offline-Alternative
vollstaendig unterstuetzt. Verwendet ausschliesslich Python-Standardbibliothek
und NumPy sowie eine injizierbare ``embed_fn`` fuer Offline-Unit-Tests.
"""
from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable, Optional, Sequence

import numpy as np

from pipeline.provider_env import load_provider_env
from pipeline.text_utils import detect_language

DEFAULT_EMBED_PROVIDER = "kiconnect"
DEFAULT_KICONNECT_EMBED_MODEL = "inferenz-qwen3-embedding-8b"
DEFAULT_OLLAMA_EMBED_MODEL = "embeddinggemma-2:440m"
DEFAULT_OLLAMA_EMBED_URL = "http://localhost:11434/api/embed"
DEFAULT_EMBED_MODEL = DEFAULT_KICONNECT_EMBED_MODEL
DEFAULT_EMBED_URL = DEFAULT_OLLAMA_EMBED_URL
SUPPORTED_EMBED_PROVIDERS = ("kiconnect", "openai_compatible", "ollama")

EmbedFn = Callable[[Sequence[str]], np.ndarray]


def _normalize_embeddings_endpoint(base_or_url: str) -> str:
    cleaned = (base_or_url or "").strip().rstrip("/")
    if not cleaned:
        return ""
    if cleaned.endswith("/embeddings"):
        return cleaned
    return f"{cleaned}/embeddings"


def resolve_embed_settings(
    provider: str = DEFAULT_EMBED_PROVIDER,
    model: Optional[str] = None,
    url: Optional[str] = None,
) -> tuple[str, str, str, str]:
    """Loest (provider, model, endpoint_url, api_key) aus Argumenten und .env auf."""
    norm_provider = (provider or DEFAULT_EMBED_PROVIDER).strip().lower()
    if norm_provider not in SUPPORTED_EMBED_PROVIDERS:
        raise ValueError(
            f"Unbekannter Embedding-Provider '{provider}'. Erlaubt: {', '.join(SUPPORTED_EMBED_PROVIDERS)}"
        )

    if norm_provider in {"kiconnect", "openai_compatible"}:
        load_provider_env(Path(__file__).resolve().parent.parent)
        if norm_provider == "kiconnect":
            base = url or os.environ.get("KICONNECT_BASE_URL", "")
            api_key = os.environ.get("KICONNECT_API_KEY", "")
        else:
            base = url or os.environ.get("OPENAI_BASE_URL") or os.environ.get("KICONNECT_BASE_URL", "")
            api_key = os.environ.get("OPENAI_API_KEY") or os.environ.get("KICONNECT_API_KEY", "")
        endpoint = _normalize_embeddings_endpoint(base)
        eff_model = (model or "").strip() or DEFAULT_KICONNECT_EMBED_MODEL
        return norm_provider, eff_model, endpoint, api_key

    endpoint = (url or "").strip() or DEFAULT_OLLAMA_EMBED_URL
    eff_model = (model or "").strip() or DEFAULT_OLLAMA_EMBED_MODEL
    return norm_provider, eff_model, endpoint, ""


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
    model: str = DEFAULT_OLLAMA_EMBED_MODEL,
    url: str = DEFAULT_OLLAMA_EMBED_URL,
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


def openai_compatible_embed_texts(
    texts: Sequence[str],
    model: str = DEFAULT_KICONNECT_EMBED_MODEL,
    url: str = "",
    api_key: str = "",
    batch_size: int = 32,
    timeout: int = 180,
    max_retries: int = 5,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """Berechnet L2-normalisierte Embeddings ueber einen OpenAI-kompatiblen /embeddings Endpoint."""
    items = [str(t or "") for t in texts]
    if not items:
        return np.zeros((0, 0), dtype=np.float32)
    if batch_size < 1:
        raise ValueError("batch_size muss mindestens 1 sein.")
    endpoint = _normalize_embeddings_endpoint(url)
    if not endpoint:
        raise RuntimeError(
            "Kein Embedding-Endpoint konfiguriert. Bitte KICONNECT_BASE_URL / OPENAI_BASE_URL "
            "in .env setzen oder --embed-url angeben."
        )

    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    chunks: list[np.ndarray] = []
    n = len(items)
    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        payload = json.dumps({"model": model, "input": items[start:end]}).encode("utf-8")
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")

        data = None
        for attempt in range(max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                if exc.code in (429, 502, 503, 504) and attempt < max_retries:
                    ra = exc.headers.get("Retry-After") if exc.headers else None
                    wait_s = max(
                        int(ra.strip()) if ra and ra.strip().isdigit() else 0,
                        min(60, 5 * (2 ** attempt)),
                    )
                    time.sleep(wait_s)
                    continue
                raise RuntimeError(
                    f"Embedding-API HTTP {exc.code} unter '{endpoint}' (Modell '{model}', Batch {start}:{end}): {exc}"
                ) from exc
            except (urllib.error.URLError, TimeoutError) as exc:
                if attempt < max_retries:
                    time.sleep(min(60, 4 * (2 ** attempt)))
                    continue
                raise RuntimeError(
                    f"Embedding-API unter '{endpoint}' (Modell '{model}') nicht erreichbar: {exc}"
                ) from exc
            except json.JSONDecodeError as exc:
                raise RuntimeError(
                    f"Fehlerhafte JSON-Antwort der Embedding-API unter '{endpoint}' (Batch {start}:{end}): {exc}"
                ) from exc

        rows = data.get("data") if isinstance(data, dict) else None
        if not isinstance(rows, list) or len(rows) != (end - start):
            raise RuntimeError(
                f"Unerwartete Embedding-Anzahl von '{endpoint}': erwartet {end - start}, "
                f"erhalten {0 if not isinstance(rows, list) else len(rows)}."
            )
        rows_sorted = sorted(enumerate(rows), key=lambda pair: pair[1].get("index", pair[0]))
        vecs = [r.get("embedding") for _, r in rows_sorted]
        chunks.append(l2_normalize(np.asarray(vecs, dtype=np.float32)))
        if progress_cb is not None:
            progress_cb(end, n)

    return np.vstack(chunks).astype(np.float32)


def embed_texts(
    texts: Sequence[str],
    provider: str = DEFAULT_EMBED_PROVIDER,
    model: Optional[str] = None,
    url: Optional[str] = None,
    batch_size: int = 32,
    keep_alive: str = "10m",
    timeout: int = 180,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """Einheitlicher Dispatcher fuer KI:connect, OpenAI-kompatible APIs und Ollama."""
    norm_provider, eff_model, endpoint, api_key = resolve_embed_settings(provider, model, url)
    if norm_provider == "ollama":
        return ollama_embed_texts(
            texts,
            model=eff_model,
            url=endpoint,
            batch_size=batch_size,
            keep_alive=keep_alive,
            timeout=timeout,
            progress_cb=progress_cb,
        )
    return openai_compatible_embed_texts(
        texts,
        model=eff_model,
        url=endpoint,
        api_key=api_key,
        batch_size=batch_size,
        timeout=timeout,
        progress_cb=progress_cb,
    )


def load_or_compute_embeddings(
    texts: Sequence[str],
    item_ids: Sequence[str],
    cache_path: Optional[Path] = None,
    provider: str = DEFAULT_EMBED_PROVIDER,
    model: Optional[str] = None,
    url: Optional[str] = None,
    batch_size: int = 32,
    embed_fn: Optional[EmbedFn] = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
) -> np.ndarray:
    """Laedt Embeddings aus .npz-Cache bei exaktem ID-/Modell-Match, sonst Neuberechnung."""
    if len(texts) != len(item_ids):
        raise ValueError("texts und item_ids muessen dieselbe Laenge haben.")
    norm_provider, eff_model, _endpoint, _api_key = resolve_embed_settings(provider, model, url)
    ids_arr = np.asarray([str(i) for i in item_ids])

    if cache_path is not None and Path(cache_path).is_file():
        with np.load(cache_path, allow_pickle=True) as z:
            cached_model = str(z["model"]) if "model" in z else ""
            cached_ids = np.asarray(z["ids"]).astype(str) if "ids" in z else None
            if (
                cached_model == eff_model
                and cached_ids is not None
                and cached_ids.shape == ids_arr.shape
                and bool(np.array_equal(cached_ids, ids_arr))
                and "embeddings" in z
            ):
                return l2_normalize(np.asarray(z["embeddings"], dtype=np.float32))

    if embed_fn is not None:
        mat = l2_normalize(np.asarray(embed_fn(texts), dtype=np.float32))
    else:
        mat = embed_texts(
            texts,
            provider=norm_provider,
            model=eff_model,
            url=url,
            batch_size=batch_size,
            progress_cb=progress_cb,
        )

    if cache_path is not None:
        cp = Path(cache_path)
        cp.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(cp, embeddings=mat, model=eff_model, provider=norm_provider, ids=ids_arr)
    return mat


def detect_language_heuristic(text: str) -> str:
    """Leichte Stoppwort-Heuristik fuer 'de', 'en', 'fr' oder 'other'."""
    return detect_language(text, uppercase=False)
