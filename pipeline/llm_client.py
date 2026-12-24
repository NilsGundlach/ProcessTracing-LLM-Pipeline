"""Provider-agnostischer LLM-Client mit Streaming, Non-Reasoning und Rate-Limit-Backoff."""

import http.client
import json
import logging
import os
import time
import urllib.error
import urllib.request

from pipeline.backfill_rationales import complete_missing_rationales_inline, has_valid_xai_rationale
from pipeline.config_loader import PipelineConfig
from pipeline.models import CaseExtractionBatch, ProcessEvidence

_LOGGER = logging.getLogger(__name__)


def build_json_schema_from_config(cfg: PipelineConfig) -> dict:
    """Erzeugt ein generisches JSON-Schema mit dynamischen enum-Constraints aus PipelineConfig."""
    schema = CaseExtractionBatch.model_json_schema()
    test_types = cfg.test_types
    directions = cfg.mechanism_directions
    enum_map = {
        "case_unit": list(cfg.case_units),
        "phase": list(cfg.phases),
        "source_node": list(cfg.process_nodes),
        "target_node": list(cfg.process_nodes),
        "test_type": test_types,
        "mechanism_direction": directions,
    }
    pe_def = schema.get("$defs", {}).get("ProcessEvidence", {})
    props = pe_def.get("properties", {})
    for field_name, allowed in enum_map.items():
        if field_name in props and allowed:
            props[field_name]["enum"] = allowed
    if "ambiguity_note" in props:
        props["ambiguity_note"] = {
            "type": "string",
            "minLength": 20,
            "description": (
                "Pflichtfeld (XAI-Begründung, 1-2 kurze Sätze): Begründe knapp direkt am Zitat, "
                "warum genau diese Untersuchungseinheit, Zeitphase, Kausalkante, Richtung und "
                "dieser Testtyp gewählt wurden (ggf. inkl. verbleibender Zweifel). Niemals leer oder null."
            ),
        }
        req_list = pe_def.setdefault("required", [])
        if "ambiguity_note" not in req_list:
            req_list.append("ambiguity_note")
    req_flags = cfg.coding_rules.get("required_flags", [])
    if "rule_flags" in props and req_flags:
        props["rule_flags"]["properties"] = {
            rule["name"]: {"type": "boolean"}
            for rule in req_flags
            if isinstance(rule, dict) and rule.get("name")
        }
    return schema


def _strip_additional_properties(obj):
    """Entfernt 'additionalProperties' rekursiv für Gemini Developer API Kompatibilität."""
    if isinstance(obj, dict):
        return {k: _strip_additional_properties(v) for k, v in obj.items() if k != "additionalProperties"}
    if isinstance(obj, list):
        return [_strip_additional_properties(item) for item in obj]
    return obj


def build_prompt_from_config(cfg: PipelineConfig, text_excerpt: str, source_document: str) -> str:
    """Erstellt einen themenunabhängigen Extraktionsprompt direkt aus PipelineConfig."""
    edges_txt = "\n".join(f"   - {src} -> {dst}" for src, dst in cfg.allowed_edges)
    hoop_txt = ", ".join(f"{s}->{t}" for s, t in cfg.coding_rules.get("hoop_edges", []))
    sg_txt = ", ".join(f"{s}->{t}" for s, t in cfg.coding_rules.get("smoking_gun_edges", []))
    test_types = cfg.test_types
    directions = cfg.mechanism_directions
    required_flags = cfg.coding_rules.get("required_flags", [])
    required_flags_txt = "\n".join(
        f"   - {rule['name']} bei {', '.join(f'{src}->{dst}' for src, dst in rule['edges'])}"
        for rule in required_flags
    )
    rule_note = cfg.coding_rules.get("no_conflation_note", "")
    context_line = f"Forschungsfrage / Hypothesenkontext: {cfg.prompt_context}\n" if cfg.prompt_context else ""
    fallback_units = [u for u in cfg.case_units if u not in cfg.target_case_units]
    unit_note = (
        f" (Ziel-Einheiten: {', '.join(cfg.target_case_units)}; Kontext-/Fallback-Einheiten für übergeordnete oder sonstige Fälle: {', '.join(fallback_units)}"
        " — ordne allgemeine oder übergeordnete Kontextbelege zwingend dort ein, statt sie auszulassen oder auf Ziel-Einheiten umzumappen)"
        if fallback_units
        else ""
    )
    fallback_phases = [p for p in cfg.phases if p not in cfg.target_phases]
    phase_note = (
        f" (Ziel-Phasen: {', '.join(cfg.target_phases)}; Fallback-Phasen außerhalb des Zielzeitraums: {', '.join(fallback_phases)};"
        " richte 'phase' strikt nach dem beschriebenen historischen Ereigniszeitraum, nicht nach dem Publikationsjahr)"
        if fallback_phases
        else ""
    )
    test_guidance = (
        "   Methodik-Hinweis (strenge Anti-Inflation-Regel): 'Hoop' ist der STANDARD für "
        "notwendige Struktur-/Kontextbedingungen, allgemeine Einschätzungen oder Zusammenfassungen. "
        "'Smoking_Gun' darf NUR vergeben werden, wenn das wörtliche Zitat selbst einen konkreten, "
        "beobachtbaren Mechanismus (Akteur + konkrete Handlung/Verfahren + Wirkung) beschreibt, "
        "der unter den Alternativhypothesen deutlich unplausibler ist. "
        "Die Zugehörigkeit zu smoking_gun_edges ist KEIN Automatismus für 'Smoking_Gun' – im Zweifel immer 'Hoop'.\n"
        if "Hoop" in test_types or "Smoking_Gun" in test_types
        else ""
    )
    node_defs_lines = []
    for node_name, ndef in cfg.node_definitions.items():
        parts = []
        if ndef.include:
            parts.append(f"Einschluss: {ndef.include}")
        if ndef.exclude:
            parts.append(f"AUSSCHLUSS (nicht codieren): {ndef.exclude}")
        if parts:
            node_defs_lines.append(f"   - {node_name}: {' | '.join(parts)}")
    node_defs_block = (
        "   Knoten-Definitionen & Abgrenzungen:\n" + "\n".join(node_defs_lines) + "\n"
        if node_defs_lines
        else ""
    )
    return (
        f"Analysiere den folgenden sozialwissenschaftlichen Textauszug (Projekt: {cfg.project_name}).\n"
        f"{context_line}"
        "Extrahiere ausschließlich explizit belegte Kausalzusammenhänge gemäß Schema.\n"
        f"1. Erlaubte Untersuchungseinheiten ('case_unit'): {', '.join(cfg.case_units)}{unit_note}\n"
        f"2. Erlaubte Zeitphasen ('phase'): {', '.join(cfg.phases)}{phase_note}\n"
        f"3. Erlaubte Kausalkette (Whitelist):\n{edges_txt}\n"
        f"4. Erlaubte Evidenztests ('test_type'): {', '.join(test_types)}. "
        f"Erlaubte Richtungen ('mechanism_direction'): {', '.join(directions)}.\n"
        f"{test_guidance}"
        f"5. Projektregeln: {rule_note}\n"
        f"{node_defs_block}"
        f"   Hoop-Kanten: {hoop_txt or 'keine'}; "
        f"Kandidaten-Kanten für Smoking_Gun (nur bei konkretem Akteur-Handlung-Wirkung-Beleg, sonst 'Hoop'): {sg_txt or 'keine'}.\n"
        f"6. Für folgende Kanten sind diese rule_flags erforderlich:\n{required_flags_txt or '   - keine'}\n"
        "7. Granularität & Empirie-Gebot:\n"
        "   - Belegt ein Absatz oder eine Aufzählung mehrere unterschiedliche Kausalkanten, Einheiten oder Phasen, extrahiere jeden eigenständigen Beleg.\n"
        "   - Bündele jedoch mehrere Sätze, die im selben Absatz denselben Mechanismus für dieselbe Einheit und Phase nur wiederholen oder ausführen, zu EINEM zusammenhängenden Beleg.\n"
        "   - Ignoriere reine Literaturüberblicke, Theorie-Referate oder Forschungsstand-Zusammenfassungen ohne eigenen empirischen Prozessbezug.\n"
        "8. Setze verified_by_human immer auf false.\n"
        "9. XAI-Begründungspflicht: Fülle 'ambiguity_note' für JEDEN extrahierten Beleg "
        "(auch bei eindeutigen Fällen!) mit 1–2 prägnanten Sätzen aus, die Untersuchungseinheit, "
        "Zeitphase, Kausalkante, Richtung und Testtyp direkt am Zitat begründen – niemals null oder leer lassen.\n\n"
        f"Quelle: {source_document}\nText:\n{text_excerpt}"
    )


def _strip_json_fences(raw_text: str) -> str:
    cleaned = (raw_text or "").strip()
    if cleaned.startswith("```"):
        cleaned = cleaned.split("\n", 1)[-1].strip()
    if cleaned.endswith("```"):
        cleaned = cleaned[:-3].strip()
    return cleaned


def _validate_items_individually(cleaned_json: str, source_document: str, cfg: PipelineConfig) -> CaseExtractionBatch:
    """Validiert Einzelbelege gegen Schema & PipelineConfig, ohne ganze Chunks zu verlieren."""
    cleaned_json = _strip_json_fences(cleaned_json)
    if not cleaned_json:
        raise ValueError("Leere Modellantwort.")
    try:
        raw_obj = json.loads(cleaned_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Ungültiges JSON in Modellantwort: {exc.msg}") from exc
    if not isinstance(raw_obj, dict):
        raise TypeError("Ungültiges CaseExtractionBatch-JSON: Antwort muss ein JSON-Objekt sein.")
    if not raw_obj:
        _LOGGER.warning(
            "Leeres JSON-Objekt '{}' bei '%s'; als 0 Evidenzkandidaten interpretiert.",
            source_document,
        )
        return CaseExtractionBatch(source_document=source_document, evidences=[])
    try:
        batch = CaseExtractionBatch.model_validate_json(cleaned_json)
        valid = []
        for ev in batch.evidences:
            ev.validate_against_config(cfg)
            valid.append(ev)
        return CaseExtractionBatch(source_document=batch.source_document, evidences=valid)
    except (ValueError, TypeError) as exc:
        if not isinstance(raw_obj, dict) or not isinstance(raw_obj.get("evidences"), list):
            raise TypeError(f"Ungültiges CaseExtractionBatch-JSON: {exc}") from exc
        valid_evidences: list[ProcessEvidence] = []
        for item_index, item in enumerate(raw_obj["evidences"], start=1):
            try:
                ev = ProcessEvidence.model_validate(item).validate_against_config(cfg)
                valid_evidences.append(ev)
            except (ValueError, TypeError) as item_exc:
                _LOGGER.warning(
                    "Evidenzkandidat %d aus '%s' verworfen: %s",
                    item_index,
                    source_document,
                    item_exc,
                )
                continue
        src_doc = str(raw_obj.get("source_document") or source_document).strip() or source_document
        return CaseExtractionBatch(source_document=src_doc, evidences=valid_evidences)


def _call_openai_compatible(
    prompt: str,
    source_document: str,
    cfg: PipelineConfig,
    endpoint_url: str,
    api_key: str,
    model: str,
    stream: bool = False,
    no_thinking: bool = True,
    use_response_format: bool = True,
    max_tokens: int = 8192,
    timeout: int = 240,
    chat_template_kwargs: dict | None = None,
) -> CaseExtractionBatch:
    schema_str = json.dumps(build_json_schema_from_config(cfg), ensure_ascii=False)
    full_prompt = prompt + f"\n\nAntworte ausschließlich als valides JSON gemäß diesem Schema:\n{schema_str}"
    payload = {
        "model": model,
        "temperature": 0.0,
        "max_tokens": max_tokens,
        "messages": [{"role": "user", "content": full_prompt}],
    }
    if use_response_format:
        payload["response_format"] = {"type": "json_object"}
    if stream:
        payload["stream"] = True
    if chat_template_kwargs:
        payload["chat_template_kwargs"] = chat_template_kwargs
    elif no_thinking:
        payload["chat_template_kwargs"] = {"thinking": False}

    req = urllib.request.Request(
        endpoint_url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    if stream:
        parts = []
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            for raw_line in resp:
                line = raw_line.decode("utf-8", errors="ignore").strip()
                if not line.startswith("data: "):
                    continue
                data_s = line[6:]
                if data_s == "[DONE]":
                    break
                try:
                    delta = (json.loads(data_s).get("choices") or [{}])[0].get("delta") or {}
                    if delta.get("content"):
                        parts.append(delta["content"])
                except json.JSONDecodeError:
                    continue
        content = "".join(parts)
    else:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        content = data["choices"][0]["message"]["content"]

    return _validate_items_individually(content or "", source_document, cfg)


def _ensure_batch_rationales(
    cfg: PipelineConfig,
    batch: CaseExtractionBatch,
    provider: str,
    model: str | None,
    source_document: str,
    require_rationale: bool,
) -> CaseExtractionBatch:
    if not require_rationale or not batch.evidences:
        return batch
    missing_before = sum(1 for ev in batch.evidences if not has_valid_xai_rationale(ev.ambiguity_note))
    if missing_before == 0:
        return batch
    filled = complete_missing_rationales_inline(cfg, batch.evidences, provider=provider, model=model)
    missing_after = sum(1 for ev in batch.evidences if not has_valid_xai_rationale(ev.ambiguity_note))
    if missing_after > 0:
        _LOGGER.warning(
            "XAI-Begründung fehlt noch bei %d/%d Beleg(en) in '%s' (%s/%s, nachgefüllt: %d).",
            missing_after,
            len(batch.evidences),
            source_document,
            provider,
            model or "default",
            filled,
        )
    return batch


def extract_with_retry(
    cfg: PipelineConfig,
    text_excerpt: str,
    source_document: str,
    provider: str = "nvidia",
    model: str | None = None,
    max_retries: int = 5,
    require_rationale: bool = True,
) -> CaseExtractionBatch:
    """Führt Extraktion mit Retry-After-Backoff über den gewählten Provider aus."""
    prompt = build_prompt_from_config(cfg, text_excerpt, source_document)
    for attempt in range(max_retries + 1):
        try:
            if provider == "gemini":
                from google import genai
                from google.genai import types
                client = genai.Client()
                m = model or cfg.provider_defaults["gemini_lite"]["model"]
                resp = client.models.generate_content(
                    model=m,
                    contents=prompt,
                    config=types.GenerateContentConfig(
                        temperature=0.0,
                        response_mime_type="application/json",
                        response_schema=_strip_additional_properties(build_json_schema_from_config(cfg)),
                    ),
                )
                batch = _validate_items_individually(resp.text, source_document, cfg)
                return _ensure_batch_rationales(cfg, batch, provider, m, source_document, require_rationale)
            if provider == "nvidia":
                key = os.environ.get("NVIDIA_API_KEY", "")
                if not key:
                    raise RuntimeError("NVIDIA_API_KEY nicht gesetzt.")
                m = model or cfg.provider_defaults["nvidia"]["model"]
                batch = _call_openai_compatible(
                    prompt, source_document, cfg,
                    "https://integrate.api.nvidia.com/v1/chat/completions",
                    key, m, stream=True, no_thinking=True, use_response_format=False,
                )
                return _ensure_batch_rationales(cfg, batch, provider, m, source_document, require_rationale)
            if provider == "mistral":
                key = os.environ.get("MISTRAL_API_KEY", "")
                if not key:
                    raise RuntimeError("MISTRAL_API_KEY nicht gesetzt.")
                m = model or "mistral-small-latest"
                batch = _call_openai_compatible(
                    prompt, source_document, cfg,
                    "https://api.mistral.ai/v1/chat/completions",
                    key, m, stream=False, no_thinking=False,
                )
                return _ensure_batch_rationales(cfg, batch, provider, m, source_document, require_rationale)
            p_cfg = cfg.provider_defaults.get(provider, {})
            if provider in ("kiconnect", "openai_compatible") or (isinstance(p_cfg, dict) and p_cfg.get("base_url")):
                if provider == "kiconnect":
                    base_url = p_cfg.get("base_url") or os.environ.get("KICONNECT_BASE_URL", "")
                    key_env = p_cfg.get("api_key_env") or "KICONNECT_API_KEY"
                    default_model = p_cfg.get("model") or "inferenz-mistral-small-4-119b"
                else:
                    base_url = p_cfg.get("base_url") or os.environ.get("OPENAI_BASE_URL") or os.environ.get("KICONNECT_BASE_URL", "")
                    key_env = p_cfg.get("api_key_env") or ("OPENAI_API_KEY" if os.environ.get("OPENAI_API_KEY") else "KICONNECT_API_KEY")
                    default_model = p_cfg.get("model") or ""
                if not base_url:
                    raise RuntimeError(f"Base-URL für Provider '{provider}' nicht gesetzt.")
                key = os.environ.get(key_env, "")
                if not key:
                    raise RuntimeError(f"{key_env} nicht gesetzt.")
                chosen_model = model or default_model
                if not chosen_model:
                    raise RuntimeError(f"Kein Modell für Provider '{provider}' angegeben.")
                endpoint = base_url.rstrip("/")
                if not endpoint.endswith("/chat/completions"):
                    endpoint = f"{endpoint}/chat/completions"
                is_qwen = "qwen" in chosen_model.lower()
                is_mistral = "mistral" in chosen_model.lower()
                template_kwargs = p_cfg.get("chat_template_kwargs")
                if template_kwargs is None and is_qwen:
                    template_kwargs = {"enable_thinking": False}
                batch = _call_openai_compatible(
                    prompt,
                    source_document,
                    cfg,
                    endpoint,
                    key,
                    chosen_model,
                    stream=bool(p_cfg.get("stream", is_qwen)),
                    no_thinking=bool(p_cfg.get("thinking") is False and not is_mistral),
                    use_response_format=bool(p_cfg.get("use_response_format", not is_qwen)),
                    chat_template_kwargs=template_kwargs,
                )
                return _ensure_batch_rationales(cfg, batch, provider, chosen_model, source_document, require_rationale)
            raise ValueError(f"Unbekannter Provider: {provider}")
        except urllib.error.HTTPError as exc:
            if exc.code in (429, 502, 503, 504) and attempt < max_retries:
                ra = exc.headers.get("Retry-After") if exc.headers else None
                wait_s = max(int(ra.strip()) if ra and ra.strip().isdigit() else 0, min(60, 10 * (2 ** attempt)))
                time.sleep(wait_s)
                continue
            raise
        except (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException):
            if attempt < max_retries:
                time.sleep(min(60, 8 * (2 ** attempt)))
                continue
            raise
        except (ValueError, TypeError) as exc:
            msg = str(exc)
            if (
                attempt < min(2, max_retries)
                and any(tok in msg for tok in ("Ungültiges JSON", "Leere Modellantwort", "CaseExtractionBatch"))
            ):
                _LOGGER.warning(
                    "Ungültige Modellantwort bei '%s' (Versuch %d): %s — wiederhole.",
                    source_document,
                    attempt + 1,
                    msg,
                )
                time.sleep(min(15, 5 * (attempt + 1)))
                continue
            raise
        except Exception as exc:
            status_code = getattr(exc, "code", None) or getattr(exc, "status_code", None)
            if status_code in (429, 502, 503, 504) and attempt < max_retries:
                time.sleep(min(60, 10 * (2 ** attempt)))
                continue
            raise
