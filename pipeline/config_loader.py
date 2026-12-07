"""Typsicheres Laden und Validieren externer Projekt-Konfigurationen."""

import json
from pathlib import Path
from typing import Dict, List, Tuple, Union
from pydantic import AliasChoices, BaseModel, Field, model_validator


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


class PipelineConfig(BaseModel):
    project_name: str
    schema_version: str
    prompt_context: str = ""
    case_units: List[str] = Field(validation_alias=AliasChoices("case_units", "regions"))
    target_case_units: List[str] = Field(
        default_factory=list,
        validation_alias=AliasChoices("target_case_units", "target_regions"),
    )
    phases: List[str]
    target_phases: List[str] = Field(default_factory=list)
    process_nodes: List[str]
    governance_node: str | None = None
    h2_node: str | None = None
    allowed_edges: List[Tuple[str, str]]
    coding_rules: dict
    bayesian: BayesianConfig = Field(validation_alias=AliasChoices("bayesian", "bayes_3h"))
    qa_settings: dict
    provider_defaults: dict

    @model_validator(mode="after")
    def validate_config_integrity(self):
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
        for rule in self.bayesian.absence_rules:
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
                    "test_type": {
                        key.split("|", 1)[0]
                        for key in self.bayesian.likelihoods
                        if "|" in key
                    },
                    "mechanism_direction": {
                        key.split("|", 1)[1]
                        for key in self.bayesian.likelihoods
                        if "|" in key
                    },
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
    def bayes_3h(self) -> BayesianConfig:
        """Kompatibilitätsalias für Konfigurationen und Aufrufer aus Version 2."""
        return self.bayesian


def load_config(config_path: str | Path) -> PipelineConfig:
    with open(config_path, encoding="utf-8") as f:
        return PipelineConfig.model_validate(json.load(f))
