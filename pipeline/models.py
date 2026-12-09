"""Themenunabhängige Datenmodelle und Validatoren auf Basis von PipelineConfig."""

from typing import Dict, List, Optional, Tuple
from pydantic import BaseModel, Field, field_validator, model_validator


class ProcessEvidence(BaseModel):
    """Einzelner empirischer Beleg für eine Kausalkante im Process/Policy Tracing."""

    evidence_id: str = Field(description="Eindeutige Beleg-ID, z. B. 'CASE-01'")
    case_unit: str = Field(description="Untersuchungseinheit / Fall / Region gemäß Config")
    phase: str = Field(description="Zeitphase gemäß Config")
    source_node: str
    target_node: str
    test_type: str = Field(description="z. B. 'Hoop' oder 'Smoking_Gun'")
    mechanism_direction: str = Field(description="z. B. 'stuetzt_H1', 'stuetzt_H2', 'ambivalent_oder_gegenbeleg'")
    rule_flags: Dict[str, bool] = Field(
        default_factory=dict,
        description="Projektbezogene Prüf- und Codierflags gemäß PipelineConfig.",
    )
    rule_flag_checked: bool = Field(
        default=False,
        description="Legacy-Flag; neue Projekte verwenden rule_flags.",
    )
    evidence_quote: str = Field(min_length=15)
    source_citation: str
    source_id: Optional[str] = None
    ambiguity_note: Optional[str] = None
    verified_by_human: bool = Field(default=False)

    @field_validator("evidence_id", "source_citation", "evidence_quote", "case_unit", "phase")
    @classmethod
    def validate_required_text(cls, value: str, info):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} darf nicht leer sein")
        return cleaned

    def validate_against_config(self, cfg) -> "ProcessEvidence":
        """Erzwingt alle projektbezogenen Regeln aus PipelineConfig deterministisch."""
        if self.case_unit not in cfg.regions:
            raise ValueError(f"Unbekannte Untersuchungseinheit '{self.case_unit}'.")
        if self.phase not in cfg.phases:
            raise ValueError(f"Unbekannte Zeitphase '{self.phase}'.")
        if cfg.analysis_mode == "bayesian":
            likelihood_key = f"{self.test_type}|{self.mechanism_direction}"
            if cfg.bayesian is None or likelihood_key not in cfg.bayesian.likelihoods:
                raise ValueError(
                    f"Keine Bayesianische Likelihood für Evidenztyp/Richtung "
                    f"'{likelihood_key}' konfiguriert."
                )
        elif self.test_type not in cfg.test_types:
            raise ValueError(f"Unbekannter Evidenztest '{self.test_type}'.")
        elif self.mechanism_direction not in cfg.mechanism_directions:
            raise ValueError(f"Unbekannte Evidenzrichtung '{self.mechanism_direction}'.")
        edge: Tuple[str, str] = (self.source_node, self.target_node)
        if edge not in set(cfg.allowed_edges):
            raise ValueError(f"Ungültige Kausalkante: '{self.source_node} -> {self.target_node}'.")
        required_flags = cfg.coding_rules.get("required_flags", [])
        if required_flags:
            for rule in required_flags:
                if edge in {tuple(configured_edge) for configured_edge in rule["edges"]}:
                    is_set = self.rule_flags.get(rule["name"], False)
                    if rule["name"] == "governance_not_violence":
                        is_set = is_set or self.rule_flag_checked
                    if not is_set:
                        raise ValueError(
                            f"Codierregel verletzt: Für '{self.source_node} -> {self.target_node}' "
                            f"muss rule_flags['{rule['name']}']=True gesetzt sein."
                        )
        elif (
            cfg.governance_node
            and (self.source_node == cfg.governance_node or self.target_node == cfg.governance_node)
            and not self.rule_flag_checked
        ):
            raise ValueError(
                f"Abgrenzungsregel verletzt: Für '{cfg.governance_node}' muss rule_flag_checked=True gesetzt sein."
            )
        for rule in cfg.coding_rules.get("edge_direction_rules", []):
            if edge in {tuple(configured_edge) for configured_edge in rule["edges"]}:
                allowed = rule.get("allowed_directions")
                if allowed and self.mechanism_direction not in allowed:
                    raise ValueError(
                        f"Logischer Widerspruch: '{self.source_node} -> {self.target_node}' "
                        f"erlaubt nur Richtungen {allowed}, nicht '{self.mechanism_direction}'."
                    )
                forbidden = rule.get("forbidden_directions", [])
                if self.mechanism_direction in forbidden:
                    raise ValueError(
                        f"Logischer Widerspruch: '{self.source_node} -> {self.target_node}' "
                        f"darf nicht mit '{self.mechanism_direction}' kombiniert werden."
                    )
        if cfg.h2_node and self.source_node == cfg.h2_node and self.mechanism_direction == "stuetzt_H1":
            raise ValueError(f"Logischer Widerspruch: '{cfg.h2_node}' darf nicht mit 'stuetzt_H1' kombiniert werden.")
        return self


class CaseExtractionBatch(BaseModel):
    """Container für mehrere extrahierte Process-Tracing-Belege aus einem Dokumentabschnitt."""

    source_document: str
    evidences: List[ProcessEvidence]
    provenance: Dict[str, object] | None = None

    @field_validator("source_document")
    @classmethod
    def validate_non_empty(cls, value: str):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("source_document darf nicht leer sein")
        return cleaned


class CoverageRecord(BaseModel):
    """Menschlich bestätigte Quellenabdeckung für eine Einheit und Phase."""

    case_unit: str
    phase: str
    reviewed_source_ids: List[str] = Field(min_length=1)
    complete: bool

    @field_validator("case_unit", "phase")
    @classmethod
    def validate_scope_text(cls, value: str, info):
        cleaned = value.strip()
        if not cleaned:
            raise ValueError(f"{info.field_name} darf nicht leer sein")
        return cleaned

    @field_validator("reviewed_source_ids")
    @classmethod
    def validate_source_ids(cls, values: List[str]):
        cleaned = [value.strip() for value in values]
        if any(not value for value in cleaned):
            raise ValueError("reviewed_source_ids dürfen keine leeren IDs enthalten.")
        if len(set(cleaned)) != len(cleaned):
            raise ValueError("reviewed_source_ids dürfen keine Duplikate enthalten.")
        return cleaned


class CoverageManifest(BaseModel):
    """Dokumentiert, welche Quellen in welchen Ziel-Scope vollständig geprüft wurden."""

    project_name: str
    records: List[CoverageRecord]

    @model_validator(mode="after")
    def validate_unique_scopes(self):
        scopes = [(record.case_unit, record.phase) for record in self.records]
        if len(set(scopes)) != len(scopes):
            raise ValueError("coverage records dürfen keine doppelten Einheiten-/Phasenkombinationen enthalten.")
        return self
