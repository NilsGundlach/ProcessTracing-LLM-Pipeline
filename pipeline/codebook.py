"""Automatische Generierung eines projektspezifischen Codebuchs aus PipelineConfig."""

import json
from pathlib import Path
from typing import Optional

from pipeline.config_loader import PipelineConfig
from pipeline.qa_checks import atomic_write_text, read_text_long


def _load_manifest_rows(manifest_path: Optional[str | Path]) -> list[dict]:
    if manifest_path is None:
        return []
    path = Path(manifest_path)
    if not path.is_file():
        raise FileNotFoundError(f"Quellenmanifest nicht gefunden: {path}")
    data = json.loads(read_text_long(path))
    sources = data.get("sources", [])
    return sources if isinstance(sources, list) else []


def generate_project_codebook(
    cfg: PipelineConfig,
    output_path: str | Path,
    sources_manifest_path: Optional[str | Path] = None,
) -> Path:
    """Erzeugt automatisch ein vollständiges Projekt-Codebuch im Markdown-Format."""
    out_file = Path(output_path)
    manifest_rows = _load_manifest_rows(sources_manifest_path)
    if sources_manifest_path is not None and out_file.resolve() == Path(sources_manifest_path).resolve():
        raise ValueError("Das Codebuch darf das Quellenmanifest nicht überschreiben.")
    out_file.parent.mkdir(parents=True, exist_ok=True)

    fallback_units = [u for u in cfg.case_units if u not in cfg.target_case_units]
    fallback_phases = [p for p in cfg.phases if p not in cfg.target_phases]
    hoop_edges = {tuple(e) for e in cfg.coding_rules.get("hoop_edges", [])}
    sg_edges = {tuple(e) for e in cfg.coding_rules.get("smoking_gun_edges", [])}
    required_flags = cfg.coding_rules.get("required_flags", [])
    incompat = cfg.coding_rules.get("incompatible_directions", [])

    lines = [
        f"# Projekt-Codebuch: {cfg.project_name} (v{cfg.schema_version})",
        "",
        "Dieses Dokument wurde automatisch aus der Projektkonfiguration auf Basis des [allgemeinen Pipeline-Codebuchs](CODEBOOK.md) erzeugt.",
        "",
    ]
    if cfg.prompt_context:
        lines.extend([
            "## Forschungsfrage & Hypothesenkontext",
            "",
            cfg.prompt_context,
            "",
        ])

    lines.extend([
        "---",
        "",
        "## Teil A: Angewandte Pipeline-Regeln",
        "",
        "Es gelten die allgemeinen, themenunabhängigen Regeln aus [`CODEBOOK.md`](CODEBOOK.md) (Teil A).",
        "",
        "---",
        "",
        "## Teil B: Quellen- und ID-Register",
        "",
    ])

    if manifest_rows:
        lines.extend([
            "| `source_id` | Quelldatei | Bibliographische Kurzangabe | Vollbeleg | Chunks | Primärer Fallfokus |",
            "| :--- | :--- | :--- | :--- | :---: | :--- |",
        ])
        for row in manifest_rows:
            sid = row.get("source_id", "-")
            fn = row.get("filename", "-")
            short_c = row.get("citation_short", "-")
            full_c = row.get("full_citation", "-")
            chunks = row.get("chunks", "-")
            focus = row.get("primary_case_focus", "-")
            lines.append(f"| **`{sid}`** | `{fn}` | {short_c} | {full_c} | {chunks} | {focus} |")
    else:
        lines.append("Kein `sources_manifest.json` übergeben; Quelldateien und `source_id`s gemäß `--source-id` dokumentieren.")

    lines.extend([
        "",
        "---",
        "",
        "## Teil C: Projektspezifische Operationalisierung",
        "",
        "### 1. Untersuchungseinheiten & Zeitphasen",
        f"- **`target_case_units`:** {', '.join(f'`{u}`' for u in cfg.target_case_units)}",
        f"- **Fallback-Einheiten:** {', '.join(f'`{u}`' for u in fallback_units) if fallback_units else 'keine'}",
        f"- **`target_phases`:** {', '.join(f'`{p}`' for p in cfg.target_phases)}",
        f"- **Fallback-Phasen:** {', '.join(f'`{p}`' for p in fallback_phases) if fallback_phases else 'keine'}",
        "",
        "### 2. Prozessknoten & Kausal-Whitelist (`allowed_edges`)",
        f"- **Prozessknoten:** {', '.join(f'`{n}`' for n in cfg.process_nodes)}",
        "",
    ])

    for idx, (src, dst) in enumerate(cfg.allowed_edges, start=1):
        notes = []
        if (src, dst) in hoop_edges:
            notes.append("Hoop-Kante")
        if (src, dst) in sg_edges:
            notes.append("Smoking-Gun-Kante")
        for rule in required_flags:
            if (src, dst) in {tuple(e) for e in rule.get("edges", [])}:
                notes.append(f"erfordert `{rule['name']}=true`")
        for rule in incompat:
            if rule.get("source_node") == src:
                notes.append(f"verboten mit `{rule['forbidden_direction']}`")
        suffix = f" *({', '.join(notes)})*" if notes else ""
        lines.append(f"{idx}. `{src} -> {dst}`{suffix}")

    no_conflation = cfg.coding_rules.get("no_conflation_note", "").strip()
    regex_rules = cfg.qa_settings.get("regex_exclusion_rules", [])
    if no_conflation or cfg.node_definitions or regex_rules:
        lines.extend(["", "### 3. Abgrenzungsregeln"])
        if no_conflation:
            lines.append(no_conflation)
        if cfg.node_definitions:
            lines.extend(["", "**Knoten-Definitionen (`node_definitions`):**"])
            for node_name, ndef in cfg.node_definitions.items():
                parts = []
                if ndef.include:
                    parts.append(f"Einschluss: {ndef.include}")
                if ndef.exclude:
                    parts.append(f"Ausschluss: {ndef.exclude}")
                if parts:
                    lines.append(f"- `{node_name}`: {' | '.join(parts)}")
        if regex_rules:
            lines.extend(["", "**Deterministische Ausschlussregeln (`verify-rules` / `regex_exclusion_rules`):**"])
            for rule in regex_rules:
                if not isinstance(rule, dict):
                    continue
                rname = rule.get("name", "regex_exclusion")
                scope_parts = [
                    f"{k}={rule[k]}"
                    for k in ("case_unit", "phase", "source_node", "target_node", "test_type", "mechanism_direction")
                    if rule.get(k) is not None
                ]
                scope_txt = f"Scope: {', '.join(f'`{s}`' for s in scope_parts)}" if scope_parts else "Scope: global"
                has_unless = " (mit `unless_regex`-Ausnahme)" if rule.get("unless_regex") else ""
                lines.append(f"- `{rname}` ({scope_txt}): Ausschluss über `match_regex`{has_unless}; exakte Muster in der Projekt-Config.")

    if cfg.bayesian is None:
        lines.extend([
            "",
            "### 4. Deskriptiver Auswertungsmodus",
            "Es werden verifizierte Belege nach Untersuchungseinheit, Phase, Testtyp und Richtung gezählt. "
            "Es werden keine Priors, Likelihoods oder Hypothesen-Posteriors berechnet.",
            f"- **Evidenztests:** {', '.join(f'`{value}`' for value in cfg.test_types)}",
            f"- **Evidenzrichtungen:** {', '.join(f'`{value}`' for value in cfg.mechanism_directions)}",
        ])
    else:
        hyps = cfg.bayesian.hypotheses
        prior_str = ", ".join(f"`{h}`={cfg.bayesian.prior[h]:.3f}" for h in hyps)
        lines.extend([
            "",
            f"### 4. Bayesianische Parameter (`gamma_within_study = {cfg.bayesian.gamma_within_study}`)",
            f"- **Prior:** {prior_str}",
            "",
            "| Evidenztyp \\| Richtung | " + " | ".join(f"`{h}`" for h in hyps) + " |",
            "| :--- | " + " | ".join(":---:" for _ in hyps) + " |",
        ])
        for key, lmap in cfg.bayesian.likelihoods.items():
            vals = " | ".join(f"`{lmap[h]:.2f}`" for h in hyps)
            lines.append(f"| `{key}` | {vals} |")

        if cfg.bayesian.absence_rules:
            lines.extend(["", "**Absence-of-Evidence-Regeln:**"])
            for rule in cfg.bayesian.absence_rules:
                rvals = ", ".join(f"`{h}`={rule.likelihoods[h]:.2f}" for h in hyps)
                lines.append(f"- `{rule.name}`: {rvals}")

    atomic_write_text(out_file, "\n".join(lines) + "\n")
    return out_file
