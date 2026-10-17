"""The evaluation table.

Every dimension of the evaluation is here, and so are the four warnings attached to
it.  Those warnings are enforced by the types rather than left in a docstring,
because each of them describes a number that looks fine and means nothing:

*   **Cost is reported at matched success, or not at all.**  "A method that
    fails while sending nothing should not look efficient", so a bare mean
    message count is not offered; :class:`Aggregate` exposes
    ``messages_given_success`` and a success-cost frontier instead.
*   **Excess transmissions need a successful run and a positive denominator.**
    ``M - |T*|`` is defined only for a solved exact-track run, and the ratio
    only when ``|T*| > 0``.
*   **Edge comparison is a labelled set comparison.**  No isomorphism search:
    matching graphs up to relabelling would silently reassign specialties, so a
    permutation experiment must undo its own permutation first, which
    :func:`undo_permutation` does explicitly.
*   **Graph density is not message count.**  ``channels`` and ``messages`` are
    separate fields throughout and no derived score mixes them.

Structural scores never stand alone either.  Proximity to
a proof family must travel with executable sufficiency, so
:class:`StructureMetrics` carries ``sufficient`` and a distance that is
meaningless without it.
"""

from __future__ import annotations

import statistics
from dataclasses import dataclass, field
from typing import (Dict, FrozenSet, Iterable, List, Mapping, Optional,
                    Sequence, Set, Tuple)

from ..core.instance import Instance
from ..core.terms import Atom
from ..partition.ownership import AgentId
from ..runtime.trace import Trace
from ..topology.reachability import Channel, solves
from ..topology.requirements import RequirementFamily, TransmissionSet


# -- outcome and validity -----------------------------------------------


@dataclass(frozen=True)
class OutcomeMetrics:
    """Did the team solve the distributed task."""

    solved: bool
    answering_agent_holds_query: bool
    stop_reason: str

    def describe(self) -> str:
        return "solved={} ({})".format(self.solved, self.stop_reason)


@dataclass(frozen=True)
class ValidityMetrics:
    """Whether reported conclusions had locally available support.

    ``rejected`` must be reported alongside ``accepted``.  A
    runtime that silently filtered errors would exaggerate competence, and a
    validity rate computed only over accepted claims would do the same.
    """

    accepted_inferences: int
    rejected_claims: int
    missing_premise_rejections: int
    unowned_rule_rejections: int

    @property
    def claims(self) -> int:
        return self.accepted_inferences + self.rejected_claims

    @property
    def validity_rate(self) -> Optional[float]:
        """Accepted share of all inference claims; ``None`` when none were made."""
        return self.accepted_inferences / self.claims if self.claims else None


# -- communication and computation --------------------------------------


@dataclass(frozen=True)
class CommunicationMetrics:
    """Proposed topology and realised traffic, kept apart."""

    messages: int
    blocked: int
    realised_channels: int
    attempted_channels: int
    minimum_messages: Optional[int]
    solved: bool

    @property
    def excess_messages(self) -> Optional[int]:
        """``M - |T*|``, defined only for a solved run with a known minimum."""
        if not self.solved or self.minimum_messages is None:
            return None
        return self.messages - self.minimum_messages

    @property
    def excess_ratio(self) -> Optional[float]:
        """Ratio form, only for a positive denominator."""
        excess = self.excess_messages
        if excess is None or not self.minimum_messages:
            return None
        return self.messages / self.minimum_messages


@dataclass(frozen=True)
class ComputationMetrics:
    """Costs that must not be hidden in another resource."""

    model_calls: int
    inference_steps: int
    rounds: int
    elapsed_seconds: Optional[float] = None

    #: The symbolic scheduling reference: the longest path of the
    #: proof, in steps.  It is *not* observed runtime and must not be reported
    #: as latency; local reasoning depth, batching and API latency drive that.
    symbolic_critical_path: Optional[int] = None


# -- structure recovery --------------------------------------------------


@dataclass(frozen=True)
class StructureMetrics:
    """Recovery of a communication graph, against the appropriate reference.

    ``sufficient`` is not decoration.  A graph resembling the
    oracle but failing in deployment is insufficient; an admissible alternative
    proof deserves credit.  A high F1 with ``sufficient=False`` is a failure,
    and a perfect ``sufficient=True`` with poor F1 may be a legitimate
    alternative rather than an error.
    """

    predicted: FrozenSet[Channel]
    #: Against the unique reference graph, when the instance has one.
    precision: Optional[float]
    recall: Optional[float]
    f1: Optional[float]
    exact_recovery: Optional[bool]
    symmetric_difference: Optional[int]
    #: Against the family of minimal proofs.
    distance_to_nearest_family_member: Optional[int]
    unavoidable_channel_coverage: Optional[float]
    #: Does it actually work.
    sufficient: bool
    reference_complete: bool = True
    note: str = ""

    def describe(self) -> str:
        parts = ["sufficient={}".format(self.sufficient)]
        if self.f1 is not None:
            parts.append("F1={:.2f}".format(self.f1))
        if self.distance_to_nearest_family_member is not None:
            parts.append("family distance={}".format(
                self.distance_to_nearest_family_member))
        if not self.reference_complete:
            parts.append("(reference incomplete: {})".format(self.note))
        return ", ".join(parts)


def undo_permutation(edges: Iterable[Channel],
                     permutation: Mapping[AgentId, AgentId]) -> FrozenSet[Channel]:
    """Map predicted edges back through a known agent permutation.

    This is explicit on purpose.  Comparing graphs up to
    isomorphism instead would credit a method for finding "a" star without
    finding *whose* star it is, which is precisely the specialty assignment the
    benchmark is asking about.
    """
    inverse = {v: k for k, v in permutation.items()}
    if len(inverse) != len(permutation):
        raise ValueError("permutation is not injective; it cannot be undone")
    return frozenset((inverse.get(i, i), inverse.get(j, j)) for i, j in edges)


def score_graph(instance: Instance, predicted: Iterable[Channel],
                permutation: Optional[Mapping[AgentId, AgentId]] = None
                ) -> StructureMetrics:
    """Score a proposed communication graph against the instance's references."""
    edges = frozenset(predicted)
    if permutation:
        edges = undo_permutation(edges, permutation)

    family = instance.requirements()
    sufficient = solves(instance.theory, instance.ownership, edges,
                        instance.query, instance.protocol)

    precision = recall = f1 = None
    exact = None
    symmetric = None
    if len(family.requirements) == 1:
        reference = family.requirements[0].channels
        hits = len(edges & reference)
        precision = hits / len(edges) if edges else (1.0 if not reference else 0.0)
        recall = hits / len(reference) if reference else (1.0 if not edges else 0.0)
        f1 = (2 * precision * recall / (precision + recall)
              if (precision + recall) else 0.0)
        exact = edges == reference
        symmetric = len(edges ^ reference)

    distance = None
    if family.requirements:
        distance = min(len(edges ^ r.channels) for r in family.requirements)

    coverage = None
    unavoidable = family.unavoidable_channels
    if unavoidable:
        coverage = len(edges & unavoidable) / len(unavoidable)
    elif family.solvable:
        coverage = 1.0

    return StructureMetrics(
        predicted=edges,
        precision=precision, recall=recall, f1=f1,
        exact_recovery=exact, symmetric_difference=symmetric,
        distance_to_nearest_family_member=distance,
        unavoidable_channel_coverage=coverage,
        sufficient=sufficient,
        reference_complete=family.complete,
        note=family.note,
    )


# -- one run -------------------------------------------------------------


@dataclass(frozen=True)
class RunMetrics:
    """Every dimension of the evaluation table for a single run."""

    instance_id: str
    condition: str
    outcome: OutcomeMetrics
    validity: ValidityMetrics
    communication: CommunicationMetrics
    computation: ComputationMetrics
    structure: Optional[StructureMetrics] = None

    def describe(self) -> str:  # pragma: no cover - reporting aid
        lines = ["{} [{}] {}".format(self.instance_id, self.condition,
                                     self.outcome.describe())]
        lines.append("  messages={} blocked={} excess={} channels={}".format(
            self.communication.messages, self.communication.blocked,
            self.communication.excess_messages, self.communication.realised_channels))
        lines.append("  claims={} accepted={} rejected={}".format(
            self.validity.claims, self.validity.accepted_inferences,
            self.validity.rejected_claims))
        lines.append("  model calls={} rounds={}".format(
            self.computation.model_calls, self.computation.rounds))
        if self.structure is not None:
            lines.append("  structure: {}".format(self.structure.describe()))
        return "\n".join(lines)


def _critical_path(instance: Instance) -> Optional[int]:
    proof = instance.proofs().smallest()
    if proof is None:
        return None
    depth: Dict[Atom, int] = {a: 0 for a in proof.leaves}
    for step in proof.topological_order():
        depth[step.conclusion] = 1 + max((depth.get(p, 0) for p in step.premises),
                                         default=0)
    return depth.get(instance.query, 0)


def evaluate_run(instance: Instance, trace: Trace, condition: str = "default",
                 predicted_graph: Optional[Iterable[Channel]] = None,
                 elapsed_seconds: Optional[float] = None) -> RunMetrics:
    """Turn a trace into the reported numbers."""
    family = instance.requirements()

    missing = sum(1 for _c, v in trace.rejected if "premises not locally" in v.reason)
    unowned = sum(1 for _c, v in trace.rejected
                  if "owns no rule" in v.reason or "does not own rule" in v.reason)

    return RunMetrics(
        instance_id=instance.instance_id,
        condition=condition,
        outcome=OutcomeMetrics(
            solved=trace.solved,
            answering_agent_holds_query=instance.query in trace.holdings.get(
                instance.answering_agent, frozenset()),
            stop_reason=trace.stop_reason),
        validity=ValidityMetrics(
            accepted_inferences=trace.inference_count,
            rejected_claims=trace.rejection_count,
            missing_premise_rejections=missing,
            unowned_rule_rejections=unowned),
        communication=CommunicationMetrics(
            messages=trace.message_count,
            blocked=len(trace.blocked_messages),
            realised_channels=len(trace.realised_channels),
            attempted_channels=len(trace.attempted_channels),
            minimum_messages=family.min_messages,
            solved=trace.solved),
        computation=ComputationMetrics(
            model_calls=trace.llm_calls,
            inference_steps=trace.inference_count,
            rounds=trace.rounds,
            elapsed_seconds=elapsed_seconds,
            symbolic_critical_path=_critical_path(instance)),
        structure=(score_graph(instance, predicted_graph)
                   if predicted_graph is not None else None),
    )


# -- aggregation ---------------------------------------------------------


@dataclass(frozen=True)
class Aggregate:
    """Aggregated results for one condition.

    There is deliberately no ``mean_messages``.  Cost is reported at
    matched success, so the only message statistic offered is conditioned on
    solving, and :meth:`frontier` pairs it with the success rate.
    """

    condition: str
    runs: int
    successes: int
    messages_given_success: Optional[float]
    excess_given_success: Optional[float]
    model_calls_mean: float
    rejections_total: int
    sufficient_graphs: Optional[float] = None
    exact_recoveries: Optional[float] = None
    mean_f1: Optional[float] = None

    @property
    def success_rate(self) -> float:
        return self.successes / self.runs if self.runs else 0.0

    def frontier(self) -> Tuple[float, Optional[float]]:
        """``(success rate, mean messages among successes)``.

        Read as a pair, never separately: a silent method has no successes and
        therefore no cost to praise.
        """
        return (self.success_rate, self.messages_given_success)

    def describe(self) -> str:
        cost = ("{:.2f}".format(self.messages_given_success)
                if self.messages_given_success is not None else "n/a")
        excess = ("{:+.2f}".format(self.excess_given_success)
                  if self.excess_given_success is not None else "n/a")
        line = "{:<22} success {:>3}/{:<3} ({:.0%})  messages|success {:<6} excess {:<7}".format(
            self.condition, self.successes, self.runs, self.success_rate, cost, excess)
        if self.sufficient_graphs is not None:
            line += " sufficient {:.0%}".format(self.sufficient_graphs)
        if self.mean_f1 is not None:
            line += " F1 {:.2f}".format(self.mean_f1)
        return line


def aggregate(results: Sequence[RunMetrics], condition: Optional[str] = None
              ) -> Aggregate:
    """Aggregate runs of one condition, conditioning cost on success."""
    if not results:
        raise ValueError("cannot aggregate an empty result set")
    names = {r.condition for r in results}
    if condition is None and len(names) > 1:
        raise ValueError(
            "refusing to aggregate {} different conditions ({}) under one "
            "label; pass `condition=` to say what the pooled group is".format(
                len(names), sorted(names)))
    name = condition or results[0].condition
    solved = [r for r in results if r.outcome.solved]

    messages = [r.communication.messages for r in solved]
    excesses = [r.communication.excess_messages for r in solved
                if r.communication.excess_messages is not None]
    structures = [r.structure for r in results if r.structure is not None]
    f1s = [s.f1 for s in structures if s.f1 is not None]

    return Aggregate(
        condition=name,
        runs=len(results),
        successes=len(solved),
        messages_given_success=statistics.fmean(messages) if messages else None,
        excess_given_success=statistics.fmean(excesses) if excesses else None,
        model_calls_mean=statistics.fmean([r.computation.model_calls for r in results]),
        rejections_total=sum(r.validity.rejected_claims for r in results),
        sufficient_graphs=(statistics.fmean([1.0 if s.sufficient else 0.0
                                             for s in structures])
                           if structures else None),
        exact_recoveries=(statistics.fmean(
            [1.0 if s.exact_recovery else 0.0 for s in structures
             if s.exact_recovery is not None])
            if any(s.exact_recovery is not None for s in structures) else None),
        mean_f1=statistics.fmean(f1s) if f1s else None,
    )


@dataclass(frozen=True)
class Stability:
    """Variation of one measure across a grouping.

    The grouping matters for the statistics that follow:
    independent base theories are the statistical unit, while flavors of one
    theory are correlated observations, so grouping by flavor and grouping by
    theory answer different questions and must be labelled.
    """

    measure: str
    grouped_by: str
    values: Mapping[str, float]
    #: Groups that exist but have no value for this measure -- typically a
    #: condition that never succeeded, so it has no cost to report. They are
    #: named rather than dropped: a stability spread computed over the
    #: survivors alone would flatter exactly the conditions that failed most.
    undefined: Tuple[str, ...] = ()

    @property
    def spread(self) -> float:
        if len(self.values) < 2:
            return 0.0
        return max(self.values.values()) - min(self.values.values())

    @property
    def stdev(self) -> Optional[float]:
        if len(self.values) < 2:
            return None
        return statistics.stdev(list(self.values.values()))

    def describe(self) -> str:
        body = ", ".join("{}={:.2f}".format(k, v) for k, v in sorted(self.values.items()))
        text = "{} by {}: spread {:.2f} [{}]".format(
            self.measure, self.grouped_by, self.spread, body)
        if self.undefined:
            text += "; undefined for {} (no successful run to take a cost " \
                    "from)".format(", ".join(sorted(self.undefined)))
        return text


def stability(results: Sequence[RunMetrics], grouped_by: str = "condition",
              measure: str = "success_rate") -> Stability:
    """Group runs and report how far the measure moves across groups."""
    groups: Dict[str, List[RunMetrics]] = {}
    for r in results:
        key = r.condition if grouped_by == "condition" else r.instance_id
        groups.setdefault(key, []).append(r)

    values: Dict[str, float] = {}
    undefined: List[str] = []
    for key, rows in groups.items():
        agg = aggregate(rows, condition=key)
        if measure == "success_rate":
            values[key] = agg.success_rate
        elif measure == "messages_given_success":
            if agg.messages_given_success is None:
                undefined.append(key)
                continue
            values[key] = agg.messages_given_success
        else:
            raise ValueError("unknown measure {!r}".format(measure))
    return Stability(measure=measure, grouped_by=grouped_by, values=values,
                     undefined=tuple(undefined))
