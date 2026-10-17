"""The bipartite AND/OR proof graph and the query support slice.

The design constraint: a rule application consumes all of its
premises jointly, and several rules may derive the same atom.  A plain
atom-to-atom graph cannot tell "both specialists are required" from "either
specialist suffices", so the proof object keeps fact nodes and step nodes
separate and the agent-level view is derived from it, never the other way
round.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.normal import DerivationStep, NormalTheory, SourceId, StepId
from ..core.terms import Atom


@dataclass(frozen=True)
class UniqueProducerReport:
    """Whether the exact-track (unique-producer) condition holds on a slice."""

    holds: bool
    multi_producer: Tuple[Atom, ...] = ()
    fact_and_derived: Tuple[Atom, ...] = ()
    unproduced: Tuple[Atom, ...] = ()

    def explain(self) -> str:
        if self.holds:
            return "unique-producer condition holds on the query slice"
        parts = []
        if self.multi_producer:
            parts.append("atoms with several producing steps: {}".format(
                [str(a) for a in self.multi_producer]))
        if self.fact_and_derived:
            parts.append("atoms both asserted and derived: {}".format(
                [str(a) for a in self.fact_and_derived]))
        if self.unproduced:
            parts.append("atoms with no producer and no assertion: {}".format(
                [str(a) for a in self.unproduced]))
        return "; ".join(parts)


class ProofGraph:
    """An AND/OR view over a derivation record."""

    def __init__(self, theory: NormalTheory) -> None:
        self.theory = theory
        collected: Dict[Atom, List[DerivationStep]] = {}
        for step in theory.steps:
            collected.setdefault(step.conclusion, []).append(step)
        self._producers: Dict[Atom, Tuple[DerivationStep, ...]] = {
            a: tuple(v) for a, v in collected.items()}
        self._steps_by_id = theory.steps_by_id()

    # -- basic accessors ------------------------------------------------

    @property
    def facts(self) -> FrozenSet[Atom]:
        return self.theory.facts

    def producers(self, a: Atom) -> Tuple[DerivationStep, ...]:
        return self._producers.get(a, ())

    def step(self, step_id: StepId) -> DerivationStep:
        return self._steps_by_id[step_id]

    def derivable(self) -> FrozenSet[Atom]:
        return frozenset(self.theory.facts) | frozenset(self._producers)

    def holds(self, a: Atom) -> bool:
        return a in self.theory.facts or a in self._producers

    # -- the backward slice ---------------------------------------------

    def relevant(self, query: Atom) -> Tuple[FrozenSet[Atom], Tuple[DerivationStep, ...]]:
        """Backward reachability from ``query``: the atoms and steps that could
        take part in some derivation of it.

        This is a superset of any single proof.  It is cycle-tolerant, since
        recursive programs can reach an atom through itself; minimality is
        settled later, by the provenance fixpoint.
        """
        seen_atoms: Set[Atom] = set()
        seen_steps: List[DerivationStep] = []
        seen_step_ids: Set[StepId] = set()
        frontier = [query]
        while frontier:
            a = frontier.pop()
            if a in seen_atoms:
                continue
            seen_atoms.add(a)
            for step in self.producers(a):
                if step.step_id in seen_step_ids:
                    continue
                seen_step_ids.add(step.step_id)
                seen_steps.append(step)
                frontier.extend(step.premises)
        seen_steps.sort(key=lambda s: (s.stratum, s.step_id))
        return frozenset(seen_atoms), tuple(seen_steps)

    def slice(self, query: Atom) -> "ProofGraph":
        """A proof graph restricted to what the query can depend on."""
        atoms, steps = self.relevant(query)
        facts = frozenset(a for a in self.theory.facts if a in atoms)
        used_sources = {s.source for s in steps} | {
            self.theory.fact_source[a] for a in facts}
        return ProofGraph(NormalTheory(
            facts=facts,
            steps=steps,
            sources={k: v for k, v in self.theory.sources.items() if k in used_sources},
            fact_source={a: self.theory.fact_source[a] for a in facts},
            logic=self.theory.logic,
            notes=self.theory.notes + ("sliced to the support of {}".format(query),),
        ))

    # -- exact-track conditions -----------------------------------------

    def unique_producer_report(self, query: Atom) -> UniqueProducerReport:
        """Check the unique-producer condition on the query's support slice."""
        atoms, steps = self.relevant(query)
        by_conclusion: Dict[Atom, int] = {}
        for s in steps:
            by_conclusion[s.conclusion] = by_conclusion.get(s.conclusion, 0) + 1
        multi = tuple(sorted((a for a, n in by_conclusion.items() if n > 1), key=str))
        both = tuple(sorted((a for a in by_conclusion if a in self.theory.facts), key=str))
        missing = tuple(sorted(
            (a for a in atoms if a not in by_conclusion and a not in self.theory.facts),
            key=str))
        return UniqueProducerReport(
            holds=not (multi or both or missing),
            multi_producer=multi,
            fact_and_derived=both,
            unproduced=missing,
        )

    def describe(self, query: Optional[Atom] = None) -> str:  # pragma: no cover
        graph = self.slice(query) if query is not None else self
        return graph.theory.describe()
