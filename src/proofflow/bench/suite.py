"""Running a grid of instances by conditions, and reporting it.

The reporting rules are applied here rather than left to the
reader: cost appears only alongside success, the oracle is printed as a
reference line rather than a competitor, and a condition that declares
different information access cannot be silently tabulated next to one that does
not.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import (Callable, Dict, Iterable, List, Mapping, Optional,
                    Sequence, Tuple)

from ..core.instance import Instance
from ..partition.ownership import AgentId
from ..runtime.agents import Agent
from ..runtime.engine import RunConfig, run
from ..topology.reachability import Channel
from .baselines import TOPOLOGIES, broadcast_team, oracle_team, silent_team, topology_team
from .metrics import Aggregate, RunMetrics, aggregate, evaluate_run, stability
from .tracks import EXACT_TRACK, Track, require_comparable

TeamFactory = Callable[[Instance, int], Mapping[AgentId, Agent]]


@dataclass(frozen=True)
class Condition:
    """One thing being compared: a team, a track, and any proposed graph."""

    name: str
    team: TeamFactory
    track: Track = EXACT_TRACK
    #: Channels the runtime permits.  ``None`` means every ordered pair, which
    #: is not the same as the team choosing to use them all.
    channels: Optional[Callable[[Instance, int], Iterable[Channel]]] = None
    #: A graph this condition *proposes*, scored as structure recovery.
    proposes_graph: bool = False
    #: True for references that are not competitors (the oracle, the central
    #: agent).  Printed separately so a table cannot imply a ranking.
    reference_only: bool = False
    note: str = ""


def run_condition(instance: Instance, condition: Condition,
                  seed: int = 0, max_rounds: int = 50,
                  max_messages: Optional[int] = None) -> RunMetrics:
    """Execute one condition on one instance and score it."""
    agents = dict(condition.team(instance, seed))
    channels = (frozenset(condition.channels(instance, seed))
                if condition.channels is not None else None)
    config = RunConfig(max_rounds=max_rounds, max_messages=max_messages,
                       channels=channels)
    started = time.perf_counter()
    trace = run(instance, agents, config)
    elapsed = time.perf_counter() - started
    return evaluate_run(
        instance, trace, condition=condition.name,
        predicted_graph=channels if condition.proposes_graph else None,
        elapsed_seconds=elapsed)


@dataclass
class SuiteResult:
    """Per-run metrics plus the conditions that produced them."""

    results: List[RunMetrics] = field(default_factory=list)
    conditions: Dict[str, Condition] = field(default_factory=dict)

    def for_condition(self, name: str) -> List[RunMetrics]:
        return [r for r in self.results if r.condition == name]

    def aggregates(self) -> List[Aggregate]:
        return [aggregate(self.for_condition(name))
                for name in self.conditions
                if self.for_condition(name)]

    def check_comparable(self) -> None:
        """Every non-reference condition must share one comparison context."""
        competitors = [c for c in self.conditions.values() if not c.reference_only]
        for other in competitors[1:]:
            require_comparable(competitors[0].track, other.track)

    def report(self) -> str:
        lines: List[str] = []
        competitors = [a for a in self.aggregates()
                       if not self.conditions[a.condition].reference_only]
        references = [a for a in self.aggregates()
                      if self.conditions[a.condition].reference_only]

        if competitors:
            lines.append("Conditions (success first, cost only among successes):")
            for agg in sorted(competitors, key=lambda a: (-a.success_rate,
                                                          a.messages_given_success or 0)):
                lines.append("  " + agg.describe())
        if references:
            lines.append("")
            lines.append("References (not competitors -- different information or "
                         "constructed from the answer):")
            for agg in references:
                lines.append("  " + agg.describe())
                note = self.conditions[agg.condition].note
                if note:
                    lines.append("      {}".format(note))

        spread = stability(self.results, grouped_by="condition",
                           measure="success_rate")
        lines.append("")
        lines.append("Stability: " + spread.describe())
        return "\n".join(lines)


def run_suite(instances: Sequence[Instance], conditions: Sequence[Condition],
              seed: int = 0, max_rounds: int = 50,
              max_messages: Optional[int] = None,
              check_comparable: bool = True) -> SuiteResult:
    """Run every condition on every instance."""
    suite = SuiteResult(conditions={c.name: c for c in conditions})
    if check_comparable:
        suite.check_comparable()
    for instance in instances:
        for condition in conditions:
            suite.results.append(run_condition(
                instance, condition, seed=seed, max_rounds=max_rounds,
                max_messages=max_messages))
    return suite


def standard_conditions(include_topologies: Sequence[str] = (
        "none", "full", "chain", "star", "random-budget-matched", "random-dag"),
) -> List[Condition]:
    """The baseline set, with the oracle marked as a reference."""
    conditions: List[Condition] = [
        Condition("oracle", oracle_team, reference_only=True,
                  note="constructed from the proof; an upper bound on "
                       "attainable efficiency, never a method"),
        Condition("broadcast", broadcast_team),
        Condition("silent", silent_team),
    ]
    for name in include_topologies:
        factory = TOPOLOGIES[name]
        conditions.append(Condition(
            name="topology:" + name,
            team=topology_team(factory),
            channels=factory,
            proposes_graph=True))
    return conditions
