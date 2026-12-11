"""Gemeinsame domänenagnostische Hilfsfunktionen für Analyse, Audit und Merge."""

from __future__ import annotations

import collections
from typing import TYPE_CHECKING, Iterable

if TYPE_CHECKING:
    from .config_loader import PipelineConfig
    from .models import ProcessEvidence


def source_key(e: ProcessEvidence) -> str:
    """Liefert den kanonischen Studienschlüssel (source_id oder Autorenpräfix)."""
    return e.source_id or e.source_citation.split(",", 1)[0].strip()


def is_non_directional(direction: str) -> bool:
    """Prüft, ob eine Richtungsangabe ambivalent, gegenläufig oder neutral ist."""
    low = (direction or "").lower()
    return "ambivalent" in low or "gegen" in low or "neutral" in low


def is_contra(direction: str) -> bool:
    """Prüft auf explizite Gegenbelege (ohne ambivalente Einträge)."""
    low = (direction or "").lower()
    return "gegen" in low and "ambivalent" not in low


def infer_outcome_nodes(cfg: PipelineConfig) -> set[str]:
    """Ermittelt konfigurierte oder graph-abgeleitete Endknoten (Senken)."""
    if cfg.outcome_nodes:
        return set(cfg.outcome_nodes)
    sources_in_graph = {src for src, _ in cfg.allowed_edges}
    targets_in_graph = {dst for _, dst in cfg.allowed_edges}
    return targets_in_graph - sources_in_graph


def test_type_mean_spreads(cfg: PipelineConfig) -> dict[str, float]:
    """Berechnet die mittlere Likelihood-Ratio-Spanne (max/min) je Testtyp."""
    if not cfg.bayesian or not cfg.bayesian.likelihoods:
        return {}
    spreads: dict[str, list[float]] = collections.defaultdict(list)
    for key, lmap in cfg.bayesian.likelihoods.items():
        if "|" not in key or not lmap:
            continue
        t_type, _ = key.split("|", 1)
        vals = [v for v in lmap.values() if v > 0]
        if len(vals) >= 2:
            spreads[t_type].append(max(vals) / min(vals))
    return {t: sum(v) / len(v) for t, v in spreads.items()}


def tally_majority_votes(grouped: dict[object, collections.Counter]) -> dict[str, int]:
    """Aggregiert Mehrheitsvoten (inkl. symmetrischer Gleichstand-Labels) über Gruppen."""
    votes: collections.Counter = collections.Counter()
    for cnt in grouped.values():
        if not cnt:
            continue
        top_val = max(cnt.values())
        winners = sorted(k for k, v in cnt.items() if v == top_val)
        if len(winners) == 1:
            votes[f"{winners[0]}_dominant"] += 1
        else:
            votes["tie_" + "_eq_".join(winners)] += 1
    return dict(sorted(votes.items()))
