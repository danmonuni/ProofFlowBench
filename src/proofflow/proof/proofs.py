"""Proof objects: a minimal set of steps, its leaves, and the items it needs.

A proof here is a *set* of ground derivation steps, not a sequence.  The
distinction matters: the support structure is determined up to
independent event ordering, and a unique proof still does not imply a unique
transcript.  Scheduling belongs to the runtime, not to the proof object.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.normal import DerivationStep, NormalTheory, SourceId, StepId
from ..core.terms import Atom
from .graph import ProofGraph
from .provenance import Annotation, WhyProvenance, annotate


@dataclass(frozen=True)
class Proof:
    """One derivation of ``query`` from initial facts."""

    query: Atom
    step_ids: FrozenSet[StepId]
    steps: Tuple[DerivationStep, ...]
    leaves: FrozenSet[Atom]
    sources: FrozenSet[SourceId]

    @property
    def size(self) -> int:
        return len(self.step_ids)

    def conclusions(self) -> FrozenSet[Atom]:
        return frozenset(s.conclusion for s in self.steps)

    def topological_order(self) -> Tuple[DerivationStep, ...]:
        """Order steps so every premise is produced before it is consumed.

        Raises when the step set is not well founded, which should never happen
        for a proof obtained from the provenance fixpoint but is worth checking
        before the runtime tries to execute one.
        """
        remaining = list(self.steps)
        available: Set[Atom] = set(self.leaves)
        ordered: List[DerivationStep] = []
        while remaining:
            ready = [s for s in remaining if s.premises <= available]
            if not ready:
                raise ValueError(
                    "proof of {} is not well founded; stuck with {} steps".format(
                        self.query, len(remaining)))
            ready.sort(key=lambda s: s.step_id)
            for s in ready:
                ordered.append(s)
                available.add(s.conclusion)
            remaining = [s for s in remaining if s not in ready]
        return tuple(ordered)

    def describe(self) -> str:  # pragma: no cover - reporting aid
        lines = ["proof of {} ({} steps)".format(self.query, self.size)]
        for a in sorted(self.leaves, key=str):
            lines.append("  leaf  {}".format(a))
        for s in self.topological_order():
            lines.append("  step  {}".format(s))
        return "\n".join(lines)


@dataclass(frozen=True)
class ProofSet:
    """The minimal proofs of a query, with an explicit completeness flag.

    ``complete`` false means enumeration hit a bound.  A sampled proof set is not complete ground truth, so anything
    derived from an incomplete set -- unavoidable channels in particular --
    must be reported as a bound.
    """

    query: Atom
    proofs: Tuple[Proof, ...]
    complete: bool = True
    note: str = ""

    def __len__(self) -> int:
        return len(self.proofs)

    def __iter__(self):
        return iter(self.proofs)

    @property
    def provable(self) -> bool:
        return bool(self.proofs)

    def smallest(self) -> Optional[Proof]:
        return min(self.proofs, key=lambda p: (p.size, sorted(p.step_ids))) if self.proofs else None


def _build_proof(query: Atom, step_ids: FrozenSet[StepId],
                 theory: NormalTheory) -> Proof:
    by_id = theory.steps_by_id()
    steps = tuple(by_id[i] for i in sorted(step_ids))
    produced = {s.conclusion for s in steps}
    leaves = set()
    for s in steps:
        for p in s.premises:
            if p not in produced:
                leaves.add(p)
    if query not in produced:
        leaves.add(query)
    sources = {s.source for s in steps}
    for leaf in leaves:
        src = theory.fact_source.get(leaf)
        if src is not None:
            sources.add(src)
    return Proof(
        query=query,
        step_ids=step_ids,
        steps=steps,
        leaves=frozenset(leaves),
        sources=frozenset(sources),
    )


def minimal_proofs(theory: NormalTheory, query: Atom,
                   cap: Optional[int] = 256,
                   slice_first: bool = True) -> ProofSet:
    """All inclusion-minimal proofs of ``query``, up to ``cap`` per atom."""
    working = theory
    if slice_first:
        working = ProofGraph(theory).slice(query).theory

    if query in working.facts and not any(s.conclusion == query for s in working.steps):
        return ProofSet(query, (_build_proof(query, frozenset(), working),), True,
                        "query is an initial fact")

    semiring = WhyProvenance(cap=cap)
    ann = annotate(working, semiring)
    sets = ann.get(query, frozenset())
    if not sets:
        return ProofSet(query, (), ann.complete,
                        ann.note or "query is not derivable from this theory")
    proofs = tuple(sorted(
        (_build_proof(query, s, working) for s in sets),
        key=lambda p: (p.size, sorted(p.step_ids))))
    return ProofSet(query, proofs, ann.complete, ann.note)
