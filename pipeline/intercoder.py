"""Cross-Model-Intercoder-Reliabilitätsvergleich (Jaccard & Richtungs-Übereinstimmung)."""

import collections
from typing import Iterable

from pipeline.models import ProcessEvidence


def compare_batches(evidences_a: Iterable[ProcessEvidence], evidences_b: Iterable[ProcessEvidence]) -> dict:
    """Vergleicht zwei Modell-Extraktionen auf Kanten- und Richtungsebene."""
    list_a = list(evidences_a)
    list_b = list(evidences_b)
    edges_a = {(e.case_unit, e.phase, e.source_node, e.target_node) for e in list_a}
    edges_b = {(e.case_unit, e.phase, e.source_node, e.target_node) for e in list_b}

    shared = sorted(edges_a & edges_b)
    union = edges_a | edges_b
    jaccard = len(shared) / len(union) if union else 0.0

    dir_a = collections.defaultdict(set)
    dir_b = collections.defaultdict(set)
    for e in list_a:
        dir_a[(e.case_unit, e.phase, e.source_node, e.target_node)].add(e.mechanism_direction)
    for e in list_b:
        dir_b[(e.case_unit, e.phase, e.source_node, e.target_node)].add(e.mechanism_direction)

    direction_exact = 0
    direction_partial = 0
    direction_conflict = 0
    for edge in shared:
        directions_a = dir_a[edge]
        directions_b = dir_b[edge]
        if directions_a == directions_b:
            direction_exact += 1
        elif directions_a & directions_b:
            direction_partial += 1
        else:
            direction_conflict += 1

    denominator = len(shared)
    return {
        "count_a": len(list_a),
        "count_b": len(list_b),
        "unique_edges_a": len(edges_a),
        "unique_edges_b": len(edges_b),
        "shared_edges": len(shared),
        "union_edges": len(union),
        "jaccard": jaccard,
        "direction_agreement": direction_exact / denominator if denominator else 0.0,
        "direction_partial_agreement": direction_partial / denominator if denominator else 0.0,
        "direction_conflict_rate": direction_conflict / denominator if denominator else 0.0,
        "direction_exact_count": direction_exact,
        "direction_partial_count": direction_partial,
        "direction_conflict_count": direction_conflict,
    }
