"""Typsicheres Laden und Validieren externer Projekt-Konfigurationen."""

import json
import hashlib
import math
from pathlib import Path
from typing import Dict, List, Literal, Tuple, Union
from pydantic import AliasChoices, BaseModel, Field, model_validator

from .constants import DB_ASYMMETRY_WARNING_RATIO, JOINT_HYPOTHESIS_MARKERS
from .helpers import infer_outcome_nodes, is_non_directional


class AbsenceRule(BaseModel):
    name: str
    match_any: List[Dict[str, Union[str, List[str]]]]
    likelihoods: Dict[str, float]

    @model_validator(mode="after")
    def validate_rule(self):
        if not self.match_any:
            raise ValueError(f"Abwesenheitsregel '{self.name}' benötigt mindestens einen Match.")
        for selector in self.match_any:
            if not selector:
                raise ValueError(f"Abwesenheitsregel '{self.name}' enthält einen leeren Match.")
            for selected in selector.values():
                if isinstance(selected, list) and not selected:
                    raise ValueError(
                        f"Abwesenheitsregel '{self.name}' enthält eine leere Match-Liste."
                    )
        if any(not (0.0 < value <= 1.0) for value in self.likelihoods.values()):
            raise ValueError(f"Ungültige Abwesenheits-Likelihood in Regel '{self.name}'.")
        return self


class BayesianConfig(BaseModel):
    hypotheses: List[str]
    prior: Dict[str, float]
    gamma_within_study: float = Field(gt=0.0, le=1.0)
    likelihoods: Dict[str, Dict[str, float]]
    absence_penalties: Dict[str, Dict[str, float]] = Field(default_factory=dict)
    absence_rules: List[AbsenceRule] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_probabilities(self):
        if not self.hypotheses or len(set(self.hypotheses)) != len(self.hypotheses):
            raise ValueError("hypotheses müssen nicht leer und eindeutig sein.")
        if any(not (0.0 < value <= 1.0) for value in self.prior.values()):
            raise ValueError("Alle Prior-Wahrscheinlichkeiten müssen in (0, 1] liegen.")
        prior_sum = sum(self.prior.get(h, 0.0) for h in self.hypotheses)
        if abs(prior_sum - 1.0) > 1e-6:
            raise ValueError(f"Prior-Summe muss 1.0 ergeben, ist aber {prior_sum}")
        if set(self.prior) != set(self.hypotheses):
            raise ValueError("Der Prior muss genau einen Wert für jede Hypothese enthalten.")
        for key, dist in self.likelihoods.items():
            if set(dist) != set(self.hypotheses):
                raise ValueError(f"Likelihood {key} muss genau alle definierten Hypothesen enthalten.")
            for h in self.hypotheses:
                val = dist.get(h, -1.0)
                if not (0.0 < val <= 1.0):
                    raise ValueError(f"Ungültige Likelihood {key}[{h}]={val}")
        for rule in self.absence_rules:
            if set(rule.likelihoods) != set(self.hypotheses):
                raise ValueError(
                    f"Abwesenheitsregel '{rule.name}' muss genau eine Likelihood "
                    "für jede Hypothese enthalten."
                )
        for name, dist in self.absence_penalties.items():
            for h in self.hypotheses:
                val = dist.get(h, -1.0)
                if not (0.0 < val <= 1.0):
                    raise ValueError(f"Ungültige Abwesenheits-Likelihood {name}[{h}]={val}")
        return self


Bayes3HConfig = BayesianConfig


class NodeDefinition(BaseModel):
    include: str = ""
    exclude: str = ""


class PipelineConfig(BaseModel):
    project_name: str
    schema_version: str
    analysis_mode: Literal["bayesian", "descriptive"] = "bayesian"
    iteration_stage: Literal["preregistered", "exploratory_revision"] | None = None
    prompt_context: str = ""
    case_units: List[str] = Field(validation_alias=AliasChoices("case_units", "regions"))
    target_case_units: List[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("target_case_units", "target_regions"),
    )
    phases: List[str]
    target_phases: List[str] = Field(default_factory=list)
    process_nodes: List[str]
    control_nodes: List[str] = Field(default_factory=list)
    outcome_nodes: List[str] = Field(default_factory=list)
    coding_test_types: List[str] = Field(default_factory=list)
    coding_directions: List[str] = Field(default_factory=list)
    node_definitions: Dict[str, NodeDefinition] = Field(default_factory=dict)
    governance_node: str | None = None
    h2_node: str | None = None
    allowed_edges: List[Tuple[str, str]]
    coding_rules: dict
    bayesian: BayesianConfig | None = Field(
        default=None,
        validation_alias=AliasChoices("bayesian", "bayes_3h"),
    )
    qa_settings: dict
    provider_defaults: dict

    @model_validator(mode="after")
    def validate_config_integrity(self):
        if self.analysis_mode == "bayesian" and self.bayesian is None:
            raise ValueError("analysis_mode='bayesian' benötigt eine Bayesian-Konfiguration.")
        if self.analysis_mode == "descriptive":
            if self.bayesian is not None:
                raise ValueError("analysis_mode='descriptive' darf keine Bayesian-Konfiguration enthalten.")
            if not self.coding_test_types or not self.coding_directions:
                raise ValueError(
                    "Der deskriptive Modus benötigt coding_test_types und coding_directions."
                )
        if len(set(self.coding_test_types)) != len(self.coding_test_types):
            raise ValueError("coding_test_types dürfen keine Duplikate enthalten.")
        if len(set(self.coding_directions)) != len(self.coding_directions):
            raise ValueError("coding_directions dürfen keine Duplikate enthalten.")
        if not self.target_case_units:
            self.target_case_units = list(self.case_units)
        if not self.target_phases:
            self.target_phases = list(self.phases)
        if not set(self.case_units).issuperset(self.target_case_units):
            raise ValueError("target_case_units müssen in case_units enthalten sein.")
        if not set(self.phases).issuperset(self.target_phases):
            raise ValueError("target_phases müssen in phases enthalten sein.")
        if len(set(self.case_units)) != len(self.case_units):
            raise ValueError("case_units dürfen keine Duplikate enthalten.")
        if len(set(self.phases)) != len(self.phases):
            raise ValueError("phases dürfen keine Duplikate enthalten.")

        nodes = set(self.process_nodes)
        for node_name in self.control_nodes:
            if node_name not in nodes:
                raise ValueError(f"control_nodes enthält unbekannten Knoten: {node_name}")
        for node_name in self.outcome_nodes:
            if node_name not in nodes:
                raise ValueError(f"outcome_nodes enthält unbekannten Knoten: {node_name}")
        for node_name in self.node_definitions:
            if node_name not in nodes:
                raise ValueError(f"node_definitions enthält unbekannten Knoten: {node_name}")
        for src, dst in self.allowed_edges:
            if src not in nodes or dst not in nodes:
                raise ValueError(f"Kante ({src} -> {dst}) enthält unbekannten Knoten.")
            if src == dst:
                raise ValueError(f"Selbstschleife unzulässig: {src}")
        for rule in self.coding_rules.get("required_flags", []):
            if not rule.get("name") or not rule.get("edges"):
                raise ValueError("Jede required_flag-Regel benötigt einen Namen und mindestens eine Kante.")
            for edge in rule["edges"]:
                if tuple(edge) not in set(self.allowed_edges):
                    raise ValueError(f"required_flag-Regel enthält unbekannte Kante: {edge}.")
        for rule in self.coding_rules.get("edge_direction_rules", []):
            if not rule.get("edges"):
                raise ValueError("Jede edge_direction_rule benötigt mindestens eine Kante.")
            if not rule.get("allowed_directions") and not rule.get("forbidden_directions"):
                raise ValueError(
                    "Jede edge_direction_rule benötigt 'allowed_directions' oder 'forbidden_directions'."
                )
            for edge in rule["edges"]:
                if tuple(edge) not in set(self.allowed_edges):
                    raise ValueError(f"edge_direction_rule enthält unbekannte Kante: {edge}.")
        for rule in self.bayesian.absence_rules if self.bayesian else []:
            for selector in rule.match_any:
                unknown = set(selector) - {
                    "case_unit", "phase", "source_node", "target_node", "test_type", "mechanism_direction"
                }
                if unknown:
                    raise ValueError(
                        f"Abwesenheitsregel '{rule.name}' enthält unbekannte Match-Felder: "
                        f"{', '.join(sorted(unknown))}."
                    )
                valid_values = {
                    "case_unit": set(self.case_units),
                    "phase": set(self.phases),
                    "source_node": set(self.process_nodes),
                    "target_node": set(self.process_nodes),
                    "test_type": set(self.test_types),
                    "mechanism_direction": set(self.mechanism_directions),
                }
                for field_name, selected in selector.items():
                    values = selected if isinstance(selected, list) else [selected]
                    if any(not isinstance(value, str) or value not in valid_values[field_name] for value in values):
                        raise ValueError(
                            f"Abwesenheitsregel '{rule.name}' enthält unbekannte Werte "
                            f"für '{field_name}': {selected}"
                        )
        return self

    @property
    def regions(self) -> List[str]:
        """Kompatibilitätsalias für Konfigurationen und Aufrufer aus Version 2."""
        return self.case_units

    @property
    def target_regions(self) -> List[str]:
        """Kompatibilitätsalias für Konfigurationen und Aufrufer aus Version 2."""
        return self.target_case_units

    @property
    def bayes_3h(self) -> BayesianConfig | None:
        """Kompatibilitätsalias für Konfigurationen und Aufrufer aus Version 2."""
        return self.bayesian

    @property
    def test_types(self) -> List[str]:
        if self.coding_test_types:
            return self.coding_test_types
        if self.bayesian is None:
            return []
        return sorted({key.split("|", 1)[0] for key in self.bayesian.likelihoods if "|" in key})

    @property
    def mechanism_directions(self) -> List[str]:
        if self.coding_directions:
            return self.coding_directions
        if self.bayesian is None:
            return []
        return sorted({key.split("|", 1)[1] for key in self.bayesian.likelihoods if "|" in key})


def check_likelihood_discrimination(cfg: PipelineConfig) -> List[str]:
    """Prüft die Likelihood-Matrix auf Ambivalenz-Neutralität, dB-Asymmetrien und Kontrollknoten-Bereitschaft."""
    warnings: List[str] = []
    if cfg.bayesian is not None:
        hyps = cfg.bayesian.hypotheses
        for key, dist in cfg.bayesian.likelihoods.items():
            if is_non_directional(key):
                vals = [dist[h] for h in hyps]
                if max(vals) - min(vals) > 1e-6:
                    warnings.append(
                        f"Ambivalenz-/Kontext-Likelihood '{key}' ist nicht neutral über Hypothesen "
                        f"({dist}); dies kann eine Hypothese ohne Gegenbeleg systematisch bevorzugen."
                    )

        for i, ha in enumerate(hyps):
            for hb in hyps[i + 1 :]:
                pos_dbs = [10.0 * math.log10(d[ha] / d[hb]) for d in cfg.bayesian.likelihoods.values() if d[ha] > d[hb]]
                neg_dbs = [10.0 * math.log10(d[hb] / d[ha]) for d in cfg.bayesian.likelihoods.values() if d[hb] > d[ha]]
                if pos_dbs and neg_dbs:
                    max_pos, max_neg = max(pos_dbs), max(neg_dbs)
                    ratio = max(max_pos, max_neg) / max(1e-9, min(max_pos, max_neg))
                    if ratio > DB_ASYMMETRY_WARNING_RATIO:
                        warnings.append(
                            f"Starke dB-Asymmetrie zwischen '{ha}' und '{hb}': "
                            f"max +{max_pos:.2f} dB vs. -{max_neg:.2f} dB (Faktor {ratio:.1f}x)."
                        )

        # Ockham-/Komplexitäts-Prior-Hinweis für kombinierte/Interaktionshypothesen
        priors = cfg.bayesian.prior
        joint_hyps = [
            h for h in hyps
            if any(m in h.lower() for m in JOINT_HYPOTHESIS_MARKERS)
            or ("xh" in h.lower())
        ]
        simple_hyps = [h for h in hyps if h not in joint_hyps]
        if joint_hyps and simple_hyps:
            min_simple_prior = min(priors[h] for h in simple_hyps)
            for jh in joint_hyps:
                if priors[jh] >= min_simple_prior - 1e-9:
                    warnings.append(
                        f"Komplexitäts-Prior-Hinweis (Fairfield & Charman 2022, Kap. 4.5.4): "
                        f"Die kombinierte Hypothese '{jh}' hat Prior {priors[jh]:.3f} >= "
                        f"Einzelhypothesen-Minimum {min_simple_prior:.3f}; prüfe, ob ein konservativerer "
                        "Prior für die höhere Modellkomplexität begründet ist."
                    )

        sg_edges = cfg.coding_rules.get("smoking_gun_edges", [])
        if sg_edges and cfg.coding_rules.get("hoop_edges", []):
            warnings.append(
                f"Testtyp-Design-Hinweis: {len(sg_edges)} Kante(n) sind in coding_rules.smoking_gun_edges gelistet. "
                "Dies kann LLM-seitig zu einer Smoking_Gun-Inflation gegenüber anderen Hypothesenpfaden führen; "
                "Smoking_Gun nur auf Zitatebene vergeben und nach Extraktion mit 'audit-corpus' sowie "
                "'analyze --robustness' (equal_test_type) prüfen."
            )
    for cnode in cfg.control_nodes:
        outcome_set = infer_outcome_nodes(cfg)
        has_incoming = any(dst == cnode and src != cnode for src, dst in cfg.allowed_edges)
        has_bridge = any(
            src == cnode and dst != cnode and dst not in outcome_set
            for src, dst in cfg.allowed_edges
        )
        if not has_incoming or not has_bridge:
            warnings.append(
                f"Kontrollknoten '{cnode}' hat in allowed_edges "
                f"{'keine eingehenden Kanten' if not has_incoming else ''}"
                f"{' und ' if not has_incoming and not has_bridge else ''}"
                f"{'keine Brückenkanten zu Kernknoten' if not has_bridge else ''}; "
                "eine empirische Trennung zwischen Kontextvariable (Moderator) und Mediator ist so eingeschränkt."
            )
    return warnings


def analysis_fingerprint(cfg: PipelineConfig) -> str:
    """Fingerprint der Einstellungen, die Evidenzvalidierung und Analyseergebnis bestimmen."""
    payload = {
        "analysis_mode": cfg.analysis_mode,
        "bayesian": cfg.bayesian.model_dump(mode="json") if cfg.bayesian else None,
        "coding_test_types": cfg.test_types,
        "coding_directions": cfg.mechanism_directions,
        "case_units": cfg.case_units,
        "target_case_units": cfg.target_case_units,
        "phases": cfg.phases,
        "target_phases": cfg.target_phases,
        "process_nodes": cfg.process_nodes,
        "control_nodes": cfg.control_nodes,
        "outcome_nodes": cfg.outcome_nodes,
        "node_definitions": {
            name: definition.model_dump(mode="json")
            for name, definition in cfg.node_definitions.items()
        },
        "coding_rules": cfg.coding_rules,
    }
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def load_config(config_path: str | Path) -> PipelineConfig:
    with open(config_path, encoding="utf-8") as f:
        return PipelineConfig.model_validate(json.load(f))
