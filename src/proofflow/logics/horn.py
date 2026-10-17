"""Positive, nonrecursive, ground Horn theories -- the exact track.

This is the restricted Horn fragment: finite, positive, ground, no
function symbols, no contraposition, no default negation, and an atom ranking
that puts every premise strictly before its conclusion.  Those restrictions are
what make the minimal-communication proposition provable, so the
backend refuses a theory that violates them instead of silently widening the
fragment.

Evaluation reuses the Datalog fixpoint; only the validation differs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..core.backend import CompileOptions, LogicBackend, register
from ..core.normal import CompilationError, NormalTheory, SourceId
from ..core.terms import Atom
from .datalog import Clause, DatalogProgram, evaluate


@dataclass(frozen=True)
class HornFact:
    fact_id: SourceId
    atom: Atom


@dataclass(frozen=True)
class HornRule:
    """``p1 & ... & pm -> c`` with distinct ground premises."""

    rule_id: SourceId
    premises: Tuple[Atom, ...]
    conclusion: Atom

    def __post_init__(self) -> None:
        if not self.premises:
            raise CompilationError(
                "rule {} has no premises; assert it as a fact instead".format(self.rule_id))
        if len(set(self.premises)) != len(self.premises):
            raise CompilationError(
                "rule {} repeats a premise; the fragment requires distinct "
                "premises".format(self.rule_id))

    def __str__(self) -> str:
        return "{} -> {}".format(" & ".join(str(p) for p in self.premises), self.conclusion)


@dataclass(frozen=True)
class HornTheory:
    facts: Tuple[HornFact, ...]
    rules: Tuple[HornRule, ...]
    name: str = "theory"

    def to_program(self) -> DatalogProgram:
        clauses: List[Clause] = [Clause(f.fact_id, f.atom) for f in self.facts]
        clauses.extend(Clause(r.rule_id, r.conclusion, tuple(r.premises)) for r in self.rules)
        return DatalogProgram(tuple(clauses), name=self.name)

    def __str__(self) -> str:
        lines = [str(f.atom) + "." for f in self.facts]
        lines.extend(str(r) + "." for r in self.rules)
        return "\n".join(lines)


def atom_ranking(theory: HornTheory) -> Dict[Atom, int]:
    """Return a rank with ``rank(premise) < rank(conclusion)`` for every rule.

    Raises :class:`CompilationError` when no such ranking exists, which is
    exactly the nonrecursiveness condition of the fragment. The check covers
    *every* rule of the ground program, including rules that never fire
    (dormant ones whose premises are unreachable), so the implemented
    restriction (an acyclic full ground program) is stronger than acyclicity
    of the fired derivation record or of the query slice.
    """
    successors: Dict[Atom, List[Atom]] = {}
    indegree: Dict[Atom, int] = {}
    nodes: Set[Atom] = set()
    for r in theory.rules:
        nodes.add(r.conclusion)
        nodes.update(r.premises)
    for f in theory.facts:
        nodes.add(f.atom)
    for n in nodes:
        indegree.setdefault(n, 0)
        successors.setdefault(n, [])
    for r in theory.rules:
        for p in r.premises:
            successors[p].append(r.conclusion)
            indegree[r.conclusion] += 1

    rank: Dict[Atom, int] = {}
    frontier = sorted((n for n in nodes if indegree[n] == 0), key=str)
    level = 0
    while frontier:
        nxt: List[Atom] = []
        for n in frontier:
            rank[n] = level
        for n in frontier:
            for m in successors[n]:
                indegree[m] -= 1
                if indegree[m] == 0:
                    nxt.append(m)
        frontier = sorted(nxt, key=str)
        level += 1
    if len(rank) != len(nodes):
        cyclic = sorted((str(n) for n in nodes if n not in rank))
        raise CompilationError(
            "theory is recursive; no atom ranking exists. Atoms on a cycle: "
            "{}".format(cyclic[:6]))
    return rank


def validate(theory: HornTheory) -> Dict[Atom, int]:
    """Check every restriction of the exact fragment.  Returns the ranking."""
    seen: Set[SourceId] = set()
    for item_id in [f.fact_id for f in theory.facts] + [r.rule_id for r in theory.rules]:
        if item_id in seen:
            raise CompilationError("duplicate source id {!r}".format(item_id))
        seen.add(item_id)

    asserted: Dict[Atom, SourceId] = {}
    for f in theory.facts:
        if not f.atom.is_ground:
            raise CompilationError("fact {} is not ground".format(f.fact_id))
        if f.atom in asserted:
            raise CompilationError(
                "atom {} asserted twice, by {} and {}".format(
                    f.atom, asserted[f.atom], f.fact_id))
        asserted[f.atom] = f.fact_id

    for r in theory.rules:
        for a in tuple(r.premises) + (r.conclusion,):
            if not a.is_ground:
                raise CompilationError(
                    "rule {} contains the non-ground atom {}".format(r.rule_id, a))
    return atom_ranking(theory)


class HornBackend(LogicBackend):
    """The exact track: the guarantees below are what the minimality result assumes."""

    name = "horn"
    guarantees = (
        "ground",
        "positive",
        "nonrecursive",
        "distinct-premises",
        "acyclic-derivation-record",
        "finite-forward-closure",
    )

    def compile(self, source: HornTheory,
                options: Optional[CompileOptions] = None) -> NormalTheory:
        validate(source)
        theory = evaluate(source.to_program(), options)
        return NormalTheory(
            facts=theory.facts,
            steps=theory.steps,
            sources=theory.sources,
            fact_source=theory.fact_source,
            logic="horn",
            notes=theory.notes + ("validated against the Horn fragment",),
        )

    def render_source(self, source: HornTheory) -> str:
        return str(source)


HORN = register(HornBackend())
