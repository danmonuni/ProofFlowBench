"""Semiring provenance over the derivation record.

Products of annotations express joint dependence and
sums to express alternative derivations.  That is the Green-Karvounarakis-
Tannen construction, and it is the right machinery here for a reason beyond
elegance: the *same* fixpoint gives derivability, the set of minimal proofs,
minimum-cost proofs and lineage, so those four answers cannot drift apart.

The fixpoint is computed least-to-greatest from the zero annotation.  For a
recursive program this is what excludes circular support without any special
cycle handling: a derivation that goes through an atom to prove that atom is
annotated by a strict superset of a non-circular one and is absorbed by the
minimality rule.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import (Callable, Dict, FrozenSet, Generic, Iterable, Mapping,
                    Optional, Set, Tuple, TypeVar)

from ..core.normal import DerivationStep, NormalTheory, SourceId, StepId
from ..core.terms import Atom

K = TypeVar("K")


class Semiring(abc.ABC, Generic[K]):
    """A commutative semiring with the annotation of a single step."""

    name = "semiring"

    @property
    @abc.abstractmethod
    def zero(self) -> K:
        """Annotation of an atom with no derivation."""

    @property
    @abc.abstractmethod
    def one(self) -> K:
        """Neutral element for ``times``; annotation of an empty premise set."""

    @abc.abstractmethod
    def plus(self, a: K, b: K) -> K:
        """Combine alternative derivations (OR)."""

    @abc.abstractmethod
    def times(self, a: K, b: K) -> K:
        """Combine jointly required premises (AND)."""

    def step_annotation(self, step: DerivationStep) -> K:
        """Annotation contributed by performing ``step`` itself."""
        return self.one

    def fact_annotation(self, atom: Atom, source: SourceId) -> K:
        """Annotation of an initial fact."""
        return self.one


class BooleanSemiring(Semiring[bool]):
    """Plain derivability."""

    name = "boolean"

    @property
    def zero(self) -> bool:
        return False

    @property
    def one(self) -> bool:
        return True

    def plus(self, a: bool, b: bool) -> bool:
        return a or b

    def times(self, a: bool, b: bool) -> bool:
        return a and b


class LineageSemiring(Semiring[Optional[FrozenSet[SourceId]]]):
    """Union of every owned item that takes part in *some* derivation.

    Coarse on purpose: it answers "which specialties are involved at all",
    not "which combinations suffice".  Do not read a minimal coalition off it.

    ``zero`` is ``None`` (unreachable), distinct from ``one``, the empty
    lineage of a reachable empty premise set, so ``zero`` annihilates:
    ``times(zero, x) == zero``.
    """

    name = "lineage"

    @property
    def zero(self) -> Optional[FrozenSet[SourceId]]:
        return None

    @property
    def one(self) -> FrozenSet[SourceId]:
        return frozenset()

    def plus(self, a, b):
        if a is None:
            return b
        if b is None:
            return a
        return a | b

    def times(self, a, b):
        if a is None or b is None:
            return None
        return a | b

    def step_annotation(self, step: DerivationStep) -> FrozenSet[SourceId]:
        return frozenset({step.source})

    def fact_annotation(self, atom: Atom, source: SourceId) -> FrozenSet[SourceId]:
        return frozenset({source})


Antichain = FrozenSet[FrozenSet[str]]


def _minimise(sets: Iterable[FrozenSet[str]], cap: Optional[int] = None) -> Antichain:
    """Keep only the inclusion-minimal members."""
    ordered = sorted(set(sets), key=lambda s: (len(s), sorted(s)))
    kept: list = []
    for s in ordered:
        if any(k <= s for k in kept):
            continue
        kept.append(s)
        if cap is not None and len(kept) >= cap:
            break
    return frozenset(kept)


class WhyProvenance(Semiring[Antichain]):
    """Antichain of inclusion-minimal sets of step ids: the minimal proofs.

    ``cap`` bounds each annotation.  When it bites, the result is a subset of
    the minimal proofs and :func:`annotate` reports incompleteness rather than
    presenting a truncated set as complete ground truth.
    """

    name = "why"

    def __init__(self, cap: Optional[int] = 256) -> None:
        self.cap = cap
        self.truncated = False

    @property
    def zero(self) -> Antichain:
        return frozenset()

    @property
    def one(self) -> Antichain:
        return frozenset({frozenset()})

    def _cap(self, sets: Iterable[FrozenSet[str]]) -> Antichain:
        out = _minimise(sets, self.cap)
        if self.cap is not None and len(out) >= self.cap:
            self.truncated = True
        return out

    def plus(self, a: Antichain, b: Antichain) -> Antichain:
        if not a:
            return b
        if not b:
            return a
        return self._cap(set(a) | set(b))

    def times(self, a: Antichain, b: Antichain) -> Antichain:
        if not a or not b:
            return self.zero
        return self._cap(x | y for x in a for y in b)

    def step_annotation(self, step: DerivationStep) -> Antichain:
        return frozenset({frozenset({step.step_id})})


class TropicalSemiring(Semiring[float]):
    """Minimum cost of a derivation *tree*, under a per-step cost function.

    A step shared by several branches is paid once per use, so this is not
    the cost of executing a shared proof DAG (``P->S, S->A, S->B, A&B->Q``
    costs 5 here, 4 as distinct steps); see :func:`dag_cost`.
    """

    name = "tropical"

    def __init__(self, cost: Optional[Callable[[DerivationStep], float]] = None) -> None:
        self.cost = cost or (lambda step: 1.0)

    @property
    def zero(self) -> float:
        return float("inf")

    @property
    def one(self) -> float:
        return 0.0

    def plus(self, a: float, b: float) -> float:
        return min(a, b)

    def times(self, a: float, b: float) -> float:
        return a + b

    def step_annotation(self, step: DerivationStep) -> float:
        return self.cost(step)


@dataclass(frozen=True)
class Annotation(Generic[K]):
    """Per-atom annotations plus the bookkeeping a caller must not ignore."""

    values: Mapping[Atom, K]
    semiring: str
    iterations: int
    complete: bool = True
    note: str = ""

    def get(self, a: Atom, default: Optional[K] = None) -> Optional[K]:
        return self.values.get(a, default)


def annotate(theory: NormalTheory, semiring: Semiring[K],
             max_iterations: int = 1000) -> Annotation:
    """Least fixpoint of the annotation equations over the derivation record."""
    values: Dict[Atom, K] = {}
    for a in theory.facts:
        values[a] = semiring.fact_annotation(a, theory.fact_source[a])

    producers: Dict[Atom, list] = {}
    for step in theory.steps:
        producers.setdefault(step.conclusion, []).append(step)

    iterations = 0
    changed = True
    while changed and iterations < max_iterations:
        changed = False
        iterations += 1
        for conclusion, steps in producers.items():
            acc = values.get(conclusion, semiring.zero)
            base = semiring.fact_annotation(
                conclusion, theory.fact_source[conclusion]
            ) if conclusion in theory.facts else semiring.zero
            acc = semiring.plus(acc, base)
            for step in steps:
                term = semiring.step_annotation(step)
                for p in sorted(step.premises, key=str):
                    pv = values.get(p, semiring.zero)
                    if pv == semiring.zero:
                        term = semiring.zero
                        break
                    term = semiring.times(term, pv)
                if term != semiring.zero:
                    acc = semiring.plus(acc, term)
            if acc != values.get(conclusion, semiring.zero):
                values[conclusion] = acc
                changed = True

    complete = iterations < max_iterations
    note = ""
    if not complete:
        note = "fixpoint not reached within {} iterations".format(max_iterations)
    if isinstance(semiring, WhyProvenance) and semiring.truncated:
        complete = False
        note = (note + "; " if note else "") + (
            "annotation capped at {} proofs per atom; the proof set is a "
            "subset, not complete ground truth".format(semiring.cap))
    return Annotation(values=values, semiring=semiring.name, iterations=iterations,
                      complete=complete, note=note)


def dag_cost(theory: NormalTheory, query: Atom,
             cost: Optional[Callable[[DerivationStep], float]] = None,
             cap: Optional[int] = 256) -> Tuple[float, bool]:
    """Minimum total cost of *distinct* steps over the minimal proofs of ``query``.

    Returns ``(cost, complete)``; ``inf`` when unprovable. With nonnegative
    costs a cheapest support is inclusion-minimal, so minimising over the
    minimal proofs is exact when the enumeration is complete; ``complete``
    false means it is an upper bound.
    """
    cost = cost or (lambda step: 1.0)
    ann = annotate(theory, WhyProvenance(cap))
    by_id = theory.steps_by_id()
    supports = ann.get(query) or frozenset()
    best = min((sum(cost(by_id[i]) for i in support) for support in supports), default=float("inf"))
    return best, ann.complete
