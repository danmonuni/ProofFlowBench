"""Benchmark scaffolding: tracks, splits, metrics, baselines, suite runner."""

from __future__ import annotations

from .baselines import TOPOLOGIES, broadcast_team, oracle_team, silent_team, topology_team
from .metrics import (Aggregate, RunMetrics, StructureMetrics, aggregate,
                      evaluate_run, score_graph, stability, undo_permutation)
from .splits import LeakageError, Split, base_theory_key, held_out_shapes, split_by_theory
from .suite import Condition, SuiteResult, run_condition, run_suite, standard_conditions
from .tracks import (ACTIVE, BEHAVIOUR_ONLY, EXACT_TRACK, ORACLE_DIAGNOSTIC,
                     TRACKS, IncomparableTracks, InformationAccess, Track,
                     comparable, require_comparable)

__all__ = [
    "Track", "TRACKS", "EXACT_TRACK", "InformationAccess", "BEHAVIOUR_ONLY",
    "ACTIVE", "ORACLE_DIAGNOSTIC", "comparable", "require_comparable",
    "IncomparableTracks",
    "Split", "split_by_theory", "held_out_shapes", "base_theory_key", "LeakageError",
    "RunMetrics", "StructureMetrics", "Aggregate", "evaluate_run", "score_graph",
    "aggregate", "stability", "undo_permutation",
    "Condition", "SuiteResult", "run_suite", "run_condition", "standard_conditions",
    "TOPOLOGIES", "oracle_team", "silent_team", "broadcast_team", "topology_team",
]
