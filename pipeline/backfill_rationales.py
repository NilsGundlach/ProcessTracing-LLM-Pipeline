"""backfill_rationales.py — Themenunabhaengiges XAI-Begründungs-Backfill.

Ergaenzt fehlende ``ambiguity_note``-Textbegruendungen in bereits extrahierten
Evidenz-JSONs (z. B. aus Laeufen vor Aktivierung der XAI-Begruendungspflicht),
**ohne** Klassifikationen, Kanten, Richtungen, Testtypen oder Zitate zu aendern.

Sicherheitsmechanismen:
  - Strikte Invarianz: mutiert ausschliesslich leere ``ambiguity_note``-Felder.
  - Kennzeichnet nachgetragene Begruendungen transparent (Standard: ``[Post-hoc] ``).
  - Einmaliges Backup vor In-Place-Update (endet bewusst NICHT auf ``_combined.json``,
    damit ``run_study.py`` es nicht als zusaetzlichen Coder laedt).
  - JSONL-Checkpoint-Cache (``--resume``) + Retry mit Backoff + Follow-up fuer
    fehlende Batch-Eintraege.

Aufruf:
    python pipeline/backfill_rationales.py ^
      --config config/sahel_final.json ^
      --input runs/sahel_final/01_peer_reviewed/openai_oss_combined.json ^
      --provider kiconnect --model "Open AI OSS kreativ student"
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
import logging
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

from pipeline.config_loader import PipelineConfig, load_config
from pipeline.provider_env import load_provider_env
from pipeline.qa_checks import atomic_write_text, read_text_long

_LOGGER = logging.getLogger(__name__)
_REPO_ROOT = Path(__file__).resolve().parent.parent
_PLACEHOLDER_NOTES = {
    "none",
    "null",
    "n/a",
    "na",
    "-",
    "--",
    "keine",
    "keine angabe",
    "unbekannt",
    "unknown",
    "siehe zitat",
}


def has_valid_xai_rationale(note: str | None, min_len: int = 15) -> bool:
    """Prueft, ob eine nicht-triviale XAI-Begruendung vorliegt (filtert Platzhalter)."""
    if not note:
        return False
    clean = re.sub(r"\s+", " ", str(note)).strip()
    if len(clean) < min_len:
        return False
    if clean.lower().rstrip(".") in _PLACEHOLDER_NOTES:
        return False
    return True


def _strip_code_fences(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = re.sub(r"^```(?:json)?\s*", "", txt, flags=re.IGNORECASE)
        txt = re.sub(r"\s*```$", "", txt)
    return txt.strip()


def _resolve_endpoint(provider: str, model: str | None) -> tuple[str, str, str]:
    if provider == "kiconnect":
        base = (os.environ.get("KICONNECT_BASE_URL") or "").rstrip("/")
        key = os.environ.get("KICONNECT_API_KEY") or ""
        if not base or not key:
            raise RuntimeError("KICONNECT_BASE_URL / KICONNECT_API_KEY fehlen in der Umgebung.")
        chosen = model or "Open AI OSS kreativ student"
        return base + "/chat/completions", key, chosen
    if provider == "openai_compatible":
        base = (os.environ.get("OPENAI_BASE_URL") or "").rstrip("/")
        key = os.environ.get("OPENAI_API_KEY") or ""
        if not base or not key:
            raise RuntimeError("OPENAI_BASE_URL / OPENAI_API_KEY fehlen in der Umgebung.")
        chosen = model or os.environ.get("OPENAI_MODEL") or "gpt-4o-mini"
        return base + "/chat/completions", key, chosen
    if provider == "nvidia":
        key = os.environ.get("NVIDIA_API_KEY") or ""
        if not key:
            raise RuntimeError("NVIDIA_API_KEY fehlt in der Umgebung.")
        return "https://integrate.api.nvidia.com/v1/chat/completions", key, (model or "minimaxai/minimax-m3.1-flash")
    if provider == "mistral":
        key = os.environ.get("MISTRAL_API_KEY") or ""
        if not key:
            raise RuntimeError("MISTRAL_API_KEY fehlt in der Umgebung.")
        return "https://api.mistral.ai/v1/chat/completions", key, (model or "mistral-small-latest")
    raise ValueError(f"Nicht unterstuetzter Provider fuer backfill_rationales: {provider}")


def _build_batch_prompt(cfg: PipelineConfig, batch_items: list[tuple[int, dict]]) -> str:
    compact = []
    for idx, ev in batch_items:
        compact.append({
            "idx": idx,
            "case_unit": ev.get("case_unit", ""),
            "phase": ev.get("phase", ""),
            "edge": f"{ev.get('source_node', '')} -> {ev.get('target_node', '')}",
            "test_type": ev.get("test_type", ""),
            "mechanism_direction": ev.get("mechanism_direction", ""),
            "evidence_quote": (ev.get("evidence_quote") or "")[:900],
        })
    ctx = (cfg.prompt_context or "").strip()
    ctx_block = f"Forschungsfrage / Kontext: {ctx}\n\n" if ctx else ""
    return (
        f"{ctx_block}"
        "Aufgabe (XAI-Begründungs-Backfill): Du erhältst bereits fertig klassifizierte "
        "Evidenz-Einträge. Ändere KEINE Klassifikation und erfinde KEINE neuen Fakten. "
        "Formuliere zu JEDEM Eintrag eine knappe, präzise deutsche Begründung in 1–2 Sätzen "
        "(mindestens 25 Zeichen), direkt bezogen auf das Zitat: Warum passen "
        "`case_unit`, `phase`, `edge`, `mechanism_direction` und `test_type`? "
        "Nenne verbleibende Zweifel kurz, falls erkennbar.\n\n"
        "Gib AUSSCHLIESSLICH gültiges JSON in exakt diesem Format zurück:\n"
        '{"rationales": [{"idx": 0, "ambiguity_note": "1-2 präzise deutsche Sätze..."}]}\n\n'
        f"Einträge:\n{json.dumps(compact, ensure_ascii=False, indent=2)}"
    )


def _call_chat_json(
    endpoint: str,
    api_key: str,
    model: str,
    prompt: str,
    max_retries: int = 4,
    timeout: int = 180,
) -> dict:
    low = model.lower()
    is_mistral = "mistral" in low
    is_qwen = "qwen" in low
    use_chat_template = not is_mistral
    use_response_format = not is_qwen
    last_err: Exception | None = None

    for attempt in range(max_retries + 1):
        payload: dict = {
            "model": model,
            "temperature": 0.0,
            "messages": [
                {
                    "role": "system",
                    "content": "Du bist ein präziser wissenschaftlicher Codier-Assistent. Antworte ausschließlich mit validem JSON.",
                },
                {"role": "user", "content": prompt},
            ],
        }
        if use_response_format:
            payload["response_format"] = {"type": "json_object"}
        if use_chat_template:
            payload["chat_template_kwargs"] = {"enable_thinking": False}

        req = urllib.request.Request(
            endpoint,
            data=json.dumps(payload).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                raw_body = resp.read().decode("utf-8", errors="replace")
            body = json.loads(raw_body)
            content = body["choices"][0]["message"]["content"]
            if not content or not content.strip():
                raise ValueError("Leere Modellantwort")
            cleaned = _strip_code_fences(content)
            return json.loads(cleaned)
        except urllib.error.HTTPError as exc:
            err_body = ""
            try:
                err_body = exc.read().decode("utf-8", errors="replace")
            except Exception:
                pass
            if exc.code == 400 and use_chat_template and "chat_template" in err_body.lower():
                use_chat_template = False
                last_err = exc
                continue
            if exc.code == 400 and use_response_format and "response_format" in err_body.lower():
                use_response_format = False
                last_err = exc
                continue
            last_err = exc
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = float(ra) if ra and ra.isdigit() else min(30.0, 2.0 * (2 ** attempt))
                _LOGGER.warning("HTTP %s bei Backfill (Versuch %d/%d), warte %.1fs", exc.code, attempt + 1, max_retries + 1, wait_s)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"HTTP {exc.code}: {err_body[:300]}") from exc
        except (urllib.error.URLError, ConnectionError, http.client.HTTPException, TimeoutError, ValueError, KeyError, json.JSONDecodeError) as exc:
            last_err = exc
            if attempt < max_retries:
                wait_s = min(20.0, 2.0 * (2 ** attempt))
                _LOGGER.warning("Fehler bei Backfill (Versuch %d/%d): %s — warte %.1fs", attempt + 1, max_retries + 1, exc, wait_s)
                time.sleep(wait_s)
                continue
            raise RuntimeError(f"Backfill-Anfrage fehlgeschlagen: {exc}") from exc
    raise RuntimeError(f"Backfill-Anfrage fehlgeschlagen: {last_err}")


def _extract_valid_rationales(parsed: dict, allowed_indices: set[int]) -> dict[int, str]:
    items = parsed.get("rationales")
    if not isinstance(items, list):
        return {}
    found: dict[int, str] = {}
    for entry in items:
        if not isinstance(entry, dict):
            continue
        raw_idx = entry.get("idx")
        note = entry.get("ambiguity_note")
        try:
            idx = int(raw_idx)
        except (TypeError, ValueError):
            continue
        if idx not in allowed_indices or not isinstance(note, str):
            continue
        txt = re.sub(r"\s+", " ", note).strip()
        if len(txt) >= 15:
            found[idx] = txt
    return found


def _load_cache(cache_path: Path) -> dict[int, str]:
    cache: dict[int, str] = {}
    if not cache_path.is_file():
        return cache
    for line in cache_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
            idx = int(rec["index"])
            note = str(rec.get("ambiguity_note") or "").strip()
            if len(note) >= 15:
                cache[idx] = note
        except Exception:
            continue
    return cache


def _append_cache(cache_path: Path, entries: dict[int, str], evidences: list[dict]) -> None:
    if not entries:
        return
    with cache_path.open("a", encoding="utf-8") as f:
        for idx, note in sorted(entries.items()):
            rec = {
                "index": idx,
                "evidence_id": evidences[idx].get("evidence_id", ""),
                "ambiguity_note": note,
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _apply_prefix(text: str, prefix: str) -> str:
    clean = text.strip()
    if prefix and not clean.startswith(prefix.strip()):
        return f"{prefix}{clean}"
    return clean


def _backup_path_for(in_path: Path) -> Path:
    stem = in_path.stem
    if stem.endswith("_combined"):
        stem = stem[: -len("_combined")]
    return in_path.with_name(f"{stem}_pre_backfill.bak.json")


def backfill_rationales_file(
    cfg: PipelineConfig,
    input_path: str | Path,
    output_path: str | Path | None = None,
    provider: str = "kiconnect",
    model: str | None = "Open AI OSS kreativ student",
    batch_size: int = 12,
    delay_s: float = 0.4,
    prefix: str = "[Post-hoc] ",
    resume: bool = True,
    dry_run: bool = False,
    max_retries: int = 4,
) -> dict:
    """Fuellt leere ``ambiguity_note``-Felder einer Evidenz-JSON deterministisch auf."""
    in_path = Path(input_path).resolve()
    out_path = Path(output_path).resolve() if output_path else in_path
    cache_path = in_path.parent / f".backfill_{in_path.stem}_cache.jsonl"

    raw_text = read_text_long(in_path)
    payload = json.loads(raw_text)
    evidences: list[dict] = list(payload.get("evidences", []))

    missing_indices = [
        i for i, ev in enumerate(evidences)
        if not has_valid_xai_rationale(ev.get("ambiguity_note"))
    ]
    already_filled = len(evidences) - len(missing_indices)

    if dry_run or not missing_indices:
        return {
            "file": str(in_path),
            "total_evidences": len(evidences),
            "already_filled": already_filled,
            "missing_initial": len(missing_indices),
            "cached_reused": 0,
            "backfilled_now": 0,
            "still_empty": len(missing_indices),
            "api_calls": 0,
            "output_path": str(out_path),
        }

    cached = _load_cache(cache_path) if resume else {}
    cached_reused = 0
    todo: list[int] = []
    for idx in missing_indices:
        if idx in cached:
            evidences[idx]["ambiguity_note"] = _apply_prefix(cached[idx], prefix)
            cached_reused += 1
        else:
            todo.append(idx)

    api_calls = 0
    backfilled_now = 0

    if todo:
        endpoint, api_key, chosen_model = _resolve_endpoint(provider, model)
        eff_bs = max(1, batch_size)
        for start in range(0, len(todo), eff_bs):
            chunk_idxs = todo[start:start + eff_bs]
            chunk_items = [(i, evidences[i]) for i in chunk_idxs]
            prompt = _build_batch_prompt(cfg, chunk_items)
            parsed = _call_chat_json(endpoint, api_key, chosen_model, prompt, max_retries=max_retries)
            api_calls += 1
            got = _extract_valid_rationales(parsed, set(chunk_idxs))

            # Gezieltes Follow-up fuer fehlende Eintraege im Batch (erst klein, dann einzeln)
            still_missing = [i for i in chunk_idxs if i not in got]
            if still_missing:
                if delay_s > 0:
                    time.sleep(delay_s)
                sub_prompt = _build_batch_prompt(cfg, [(i, evidences[i]) for i in still_missing])
                sub_parsed = _call_chat_json(endpoint, api_key, chosen_model, sub_prompt, max_retries=max_retries)
                api_calls += 1
                got.update(_extract_valid_rationales(sub_parsed, set(still_missing)))
                still_missing = [i for i in chunk_idxs if i not in got]

            for miss_idx in still_missing:
                if delay_s > 0:
                    time.sleep(delay_s)
                one_prompt = _build_batch_prompt(cfg, [(miss_idx, evidences[miss_idx])])
                one_parsed = _call_chat_json(endpoint, api_key, chosen_model, one_prompt, max_retries=max_retries)
                api_calls += 1
                got.update(_extract_valid_rationales(one_parsed, {miss_idx}))

            if got:
                _append_cache(cache_path, got, evidences)
                for idx, note in got.items():
                    evidences[idx]["ambiguity_note"] = _apply_prefix(note, prefix)
                    backfilled_now += 1

            print(
                f"[{in_path.parent.name}/{in_path.name}] "
                f"batch {start // eff_bs + 1}: +{len(got)}/{len(chunk_idxs)} "
                f"(gesamt neu: {backfilled_now}/{len(todo)}, calls={api_calls})",
                flush=True,
            )
            if delay_s > 0 and (start + eff_bs) < len(todo):
                time.sleep(delay_s)

    still_empty = sum(1 for ev in evidences if not has_valid_xai_rationale(ev.get("ambiguity_note")))

    # Backup nur einmal anlegen (endet bewusst NICHT auf _combined.json!)
    if out_path == in_path:
        bak_path = _backup_path_for(in_path)
        if not bak_path.exists():
            atomic_write_text(bak_path, raw_text)

    out_payload = dict(payload)
    out_payload["evidences"] = evidences
    atomic_write_text(out_path, json.dumps(out_payload, ensure_ascii=False, indent=2) + "\n")

    return {
        "file": str(in_path),
        "total_evidences": len(evidences),
        "already_filled": already_filled,
        "missing_initial": len(missing_indices),
        "cached_reused": cached_reused,
        "backfilled_now": backfilled_now,
        "still_empty": still_empty,
        "api_calls": api_calls,
        "output_path": str(out_path),
    }


def complete_missing_rationales_inline(
    cfg: PipelineConfig,
    evidences: list,
    provider: str,
    model: str | None = None,
    max_retries: int = 2,
) -> int:
    """Ergaenzt fehlende XAI-Begruendungen live waehrend der Extraktion (ohne [Post-hoc])."""
    missing_indices = [
        i for i, ev in enumerate(evidences)
        if not has_valid_xai_rationale(getattr(ev, "ambiguity_note", None))
    ]
    if not missing_indices:
        return 0

    batch_items = [
        (
            i,
            {
                "case_unit": evidences[i].case_unit,
                "phase": evidences[i].phase,
                "source_node": evidences[i].source_node,
                "target_node": evidences[i].target_node,
                "test_type": evidences[i].test_type,
                "mechanism_direction": evidences[i].mechanism_direction,
                "evidence_quote": evidences[i].evidence_quote,
            },
        )
        for i in missing_indices
    ]
    prompt = _build_batch_prompt(cfg, batch_items)

    def _request(p_text: str) -> dict:
        if provider == "gemini":
            from google import genai
            from google.genai import types
            client = genai.Client()
            m = model or cfg.provider_defaults["gemini_lite"]["model"]
            resp = client.models.generate_content(
                model=m,
                contents=p_text,
                config=types.GenerateContentConfig(
                    temperature=0.0,
                    response_mime_type="application/json",
                ),
            )
            return json.loads(_strip_code_fences(resp.text or "{}"))
        endpoint, api_key, chosen_model = _resolve_endpoint(provider, model)
        return _call_chat_json(endpoint, api_key, chosen_model, p_text, max_retries=max_retries)

    try:
        parsed = _request(prompt)
        got = _extract_valid_rationales(parsed, set(missing_indices))
        still_missing = [i for i in missing_indices if i not in got]
        if still_missing:
            sub_items = [item for item in batch_items if item[0] in set(still_missing)]
            sub_parsed = _request(_build_batch_prompt(cfg, sub_items))
            got.update(_extract_valid_rationales(sub_parsed, set(still_missing)))
    except Exception as exc:
        _LOGGER.warning("Inline-XAI-Begruendungs-Nachforderung fehlgeschlagen (%s/%s): %s", provider, model, exc)
        return 0

    filled = 0
    for idx, note in got.items():
        if has_valid_xai_rationale(note):
            evidences[idx].ambiguity_note = note
            filled += 1
    return filled


def main() -> int:
    ap = argparse.ArgumentParser(description="Generisches XAI-Begründungs-Backfill für Evidenz-JSONs")
    ap.add_argument("--config", required=True, help="Pfad zur Projekt-Config (JSON)")
    ap.add_argument("--input", nargs="+", required=True, help="Eine oder mehrere Evidenz-JSON-Dateien")
    ap.add_argument("--provider", choices=("kiconnect", "openai_compatible", "nvidia", "mistral"), default="kiconnect")
    ap.add_argument("--model", default="Open AI OSS kreativ student")
    ap.add_argument("--batch-size", type=int, default=12)
    ap.add_argument("--delay", type=float, default=0.4)
    ap.add_argument("--prefix", default="[Post-hoc] ")
    ap.add_argument("--no-resume", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--workers", type=int, default=1, help="Parallele Worker über mehrere Eingabedateien")
    args = ap.parse_args()

    logging.basicConfig(level=logging.WARNING, format="%(levelname)s: %(message)s")
    load_provider_env(_REPO_ROOT)
    cfg = load_config(args.config)

    def _run_one(path_str: str) -> dict:
        return backfill_rationales_file(
            cfg,
            path_str,
            provider=args.provider,
            model=args.model,
            batch_size=args.batch_size,
            delay_s=args.delay,
            prefix=args.prefix,
            resume=not args.no_resume,
            dry_run=args.dry_run,
        )

    if args.workers > 1 and len(args.input) > 1:
        with ThreadPoolExecutor(max_workers=min(args.workers, len(args.input))) as pool:
            results = list(pool.map(_run_one, args.input))
    else:
        results = [_run_one(p) for p in args.input]

    print(json.dumps(results, ensure_ascii=False, indent=2))
    return 0 if all(r["still_empty"] == 0 or args.dry_run for r in results) else 2


if __name__ == "__main__":
    raise SystemExit(main())
