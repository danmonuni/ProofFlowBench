"""The common normal form: ground AND/OR derivation rules.

Every logic backend compiles a source theory into a :class:`NormalTheory`.
That object is a *derivation record*: the initial facts, plus every ground rule
instance that actually fired during the backend's own reasoning, each labelled
with the source knowledge item that licensed it.

This is the single interface the rest of the system programs against.  Proof
extraction, provenance, ownership projection and topology derivation are
written once, against the normal form, and therefore work for any backend that
can report its firings.

Two identifier spaces matter and must not be conflated:

``SourceId``
    A knowledge item an agent can *own*: an initial fact, a Horn rule, a
    Datalog clause, a description-logic axiom.  Ownership is assigned here.

``StepId``
    One ground application of a source item.  A single owned Datalog clause can
    produce many steps; every one of them is performed by the clause's owner.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, Iterator, Mapping, Optional, Sequence, Tuple

from .terms import Atom

SourceId = str
StepId = str

#: Owner sentinel for knowledge available to every agent at no communication
#: cost (for example the reflexivity initialisation of a DL completion, or
#: axioms a track declares public).  Never a real agent.
PUBLIC = "__public__"


@dataclass(frozen=True)
class SourceItem:
    """An ownable unit of knowledge, as the source logic describes it.

    ``kind`` is backend-defined (``"fact"``, ``"rule"``, ``"axiom"``, ...).
    ``display`` carries a human-readable form for prompts and explanations;
    ``payload`` keeps the backend's own object for round-tripping.

    ``parent`` names the item this one was derived from when a backend
    normalises its input.  One description-logic axiom can become several
    normalised clauses, and all of them must belong to whichever agent owns the
    original axiom; ownership therefore resolves through ``parent`` rather than
    assigning owners to machine-generated identifiers.
    """

    source_id: SourceId
    kind: str
    display: str
    payload: object = None
    parent: Optional[SourceId] = None

    def __str__(self) -> str:
        return "{}[{}]".format(self.source_id, self.display)


@dataclass(frozen=True)
class DerivationStep:
    """One ground rule application: ``premises`` (AND) entail ``conclusion``.

    ``source`` names the owned item that licenses the step.  An agent can
    perform the step only if it owns that item *and* holds every premise.
    """

    step_id: StepId
    premises: FrozenSet[Atom]
    conclusion: Atom
    source: SourceId
    stratum: int = 0
    well_founded: bool = True

    def __str__(self) -> str:
        body = " & ".join(sorted(str(p) for p in self.premises)) or "true"
        return "{}: {} -> {}  [{}]".format(self.step_id, body, self.conclusion, self.source)


@dataclass(frozen=True)
class NormalTheory:
    """Initial facts plus the ground derivation steps a backend reported.

    ``facts`` are the leaves of every proof.  ``steps`` are the internal nodes.
    ``sources`` describes each ownable item, including one entry per initial
    fact so that facts and rules are assigned owners through the same mechanism.
    """

    facts: FrozenSet[Atom]
    steps: Tuple[DerivationStep, ...]
    sources: Mapping[SourceId, SourceItem]
    fact_source: Mapping[Atom, SourceId]
    logic: str = "unknown"
    notes: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        missing = [a for a in self.facts if a not in self.fact_source]
        if missing:
            raise ValueError("facts without a source item: {}".format(missing[:3]))
        for step in self.steps:
            if step.source not in self.sources:
                raise ValueError("step {} names unknown source {}".format(step.step_id, step.source))
        seen = set()
        for step in self.steps:
            if step.step_id in seen:
                raise ValueError("duplicate step id {}".format(step.step_id))
            seen.add(step.step_id)

    # -- derived views -------------------------------------------------

    @property
    def derived(self) -> FrozenSet[Atom]:
        return frozenset(s.conclusion for s in self.steps)

    @property
    def atoms(self) -> FrozenSet[Atom]:
        out = set(self.facts)
        for s in self.steps:
            out.add(s.conclusion)
            out.update(s.premises)
        return frozenset(out)

    def steps_by_id(self) -> Dict[StepId, DerivationStep]:
        return {s.step_id: s for s in self.steps}

    def producers(self, well_founded_only: bool = True) -> Dict[Atom, Tuple[DerivationStep, ...]]:
        """Map each derived atom to the steps concluding it (its OR branches)."""
        out: Dict[Atom, list] = {}
        for s in self.steps:
            if well_founded_only and not s.well_founded:
                continue
            out.setdefault(s.conclusion, []).append(s)
        return {a: tuple(v) for a, v in out.items()}

    def source_of_step(self, step: DerivationStep) -> SourceItem:
        return self.sources[step.source]

    def root_source(self, source_id: SourceId) -> SourceId:
        """Follow ``parent`` links to the item a user would assign an owner to."""
        seen = {source_id}
        current = source_id
        while True:
            item = self.sources.get(current)
            if item is None or item.parent is None:
                return current
            current = item.parent
            if current in seen:
                raise ValueError("cycle in source parent links at {}".format(current))
            seen.add(current)

    def ownable_sources(self) -> Tuple[SourceId, ...]:
        """The items an ownership assignment should cover: the roots."""
        roots = {self.root_source(sid) for sid in self.sources}
        return tuple(sorted(roots))

    def filter_steps(self, keep: Iterable[StepId]) -> "NormalTheory":
        keep = set(keep)
        return NormalTheory(
            facts=self.facts,
            steps=tuple(s for s in self.steps if s.step_id in keep),
            sources=self.sources,
            fact_source=self.fact_source,
            logic=self.logic,
            notes=self.notes,
        )

    def describe(self) -> str:  # pragma: no cover - reporting aid
        lines = ["NormalTheory(logic={}, facts={}, steps={})".format(
            self.logic, len(self.facts), len(self.steps))]
        for a in sorted(self.facts, key=str):
            lines.append("  fact  {}  [{}]".format(a, self.fact_source[a]))
        for s in self.steps:
            lines.append("  step  {}".format(s))
        return "\n".join(lines)


class CompilationError(Exception):
    """A source theory violates the declared restrictions of its logic."""
