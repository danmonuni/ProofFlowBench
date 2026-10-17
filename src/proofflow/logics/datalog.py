"""Function-free Horn logic with variables (Datalog), and its evaluator.

This module carries the one real reasoning engine in the project.  The Horn
backend is this engine under stricter validation, and the description-logic
backend compiles its completion calculus into clauses evaluated here.  Writing
the fixpoint once means every logic gets the same derivation record, and the
proof, ownership and topology layers never learn which logic they came from.

Evaluation is a deterministic semi-naive fixpoint that records *every* ground
clause instance that fires, including instances whose conclusion was already
derived.  Those redundant firings are the OR alternatives of the proof family and
discarding them would silently collapse the space of admissible proofs.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, Iterator, List, Optional, Sequence, Tuple

from ..core.backend import CompileOptions, LogicBackend, register
from ..core.normal import (
    CompilationError,
    DerivationStep,
    NormalTheory,
    SourceId,
    SourceItem,
)
from ..core.terms import Atom, Const, Substitution, Term, Var


@dataclass(frozen=True)
class Clause:
    """``head :- body``.  An empty body makes it an initial fact."""

    clause_id: SourceId
    head: Atom
    body: Tuple[Atom, ...] = ()

    def __post_init__(self) -> None:
        if not self.clause_id:
            raise ValueError("clause needs an id")
        body_vars = set()
        for b in self.body:
            body_vars.update(b.variables)
        unsafe = [v for v in self.head.variables if v not in body_vars]
        if unsafe:
            raise CompilationError(
                "unsafe clause {}: head variables {} do not occur in the body".format(
                    self.clause_id, [str(v) for v in unsafe]))

    @property
    def is_fact(self) -> bool:
        return not self.body

    def __str__(self) -> str:
        if self.is_fact:
            return str(self.head)
        return "{} :- {}".format(self.head, ", ".join(str(b) for b in self.body))


@dataclass(frozen=True)
class DatalogProgram:
    """A set of clauses.  Facts are clauses with an empty body."""

    clauses: Tuple[Clause, ...]
    name: str = "program"

    def __post_init__(self) -> None:
        seen = set()
        for c in self.clauses:
            if c.clause_id in seen:
                raise CompilationError("duplicate clause id {!r}".format(c.clause_id))
            seen.add(c.clause_id)

    @property
    def facts(self) -> Tuple[Clause, ...]:
        return tuple(c for c in self.clauses if c.is_fact)

    @property
    def rules(self) -> Tuple[Clause, ...]:
        return tuple(c for c in self.clauses if not c.is_fact)

    def __str__(self) -> str:
        return "\n".join(str(c) + "." for c in self.clauses)


def _binding_signature(clause: Clause, theta: Substitution) -> str:
    """Stable identity for one ground instance of a clause.

    Built from the clause's variables in a fixed order so the same firing gets
    the same step id across runs and across machines.
    """
    names = sorted({v.name for b in clause.body for v in b.variables} |
                   {v.name for v in clause.head.variables})
    if not names:
        return "()"
    lookup = {v.name: c.name for v, c in theta.items()}
    return "(" + ",".join("{}={}".format(n, lookup.get(n, "?")) for n in names) + ")"


class _FactIndex:
    """Ground facts indexed by predicate, in deterministic insertion order."""

    def __init__(self) -> None:
        self._by_pred: Dict[str, List[Atom]] = {}
        self._all: Dict[Atom, int] = {}

    def add(self, a: Atom, stratum: int) -> bool:
        if a in self._all:
            return False
        self._all[a] = stratum
        self._by_pred.setdefault(a.predicate, []).append(a)
        return True

    def __contains__(self, a: Atom) -> bool:
        return a in self._all

    def stratum(self, a: Atom) -> int:
        return self._all[a]

    def candidates(self, pattern: Atom) -> List[Atom]:
        return list(self._by_pred.get(pattern.predicate, ()))

    def atoms(self) -> Tuple[Atom, ...]:
        return tuple(self._all)

    def __len__(self) -> int:
        return len(self._all)


def _join(body: Sequence[Atom], index: _FactIndex, theta: Substitution,
          i: int = 0) -> Iterator[Tuple[Substitution, Tuple[Atom, ...]]]:
    """Enumerate matches of ``body`` against the index, in a fixed order."""
    if i == len(body):
        yield theta, ()
        return
    pattern = body[i].substitute(theta)
    for candidate in index.candidates(pattern):
        extended = pattern.match(candidate, theta)
        if extended is None:
            continue
        for rest_theta, rest in _join(body, index, extended, i + 1):
            yield rest_theta, (candidate,) + rest


def evaluate(program: DatalogProgram,
             options: Optional[CompileOptions] = None) -> NormalTheory:
    """Run the fixpoint and return the derivation record."""
    options = options or CompileOptions()

    sources: Dict[SourceId, SourceItem] = {}
    fact_source: Dict[Atom, SourceId] = {}
    index = _FactIndex()

    for c in program.facts:
        if not c.head.is_ground:
            raise CompilationError(
                "fact {} is not ground; Datalog facts must be ground".format(c.clause_id))
        sources[c.clause_id] = SourceItem(c.clause_id, "fact", str(c.head), c)
        if c.head in fact_source:
            raise CompilationError(
                "atom {} asserted by both {} and {}; initial facts must have a "
                "single source".format(c.head, fact_source[c.head], c.clause_id))
        fact_source[c.head] = c.clause_id
        index.add(c.head, 0)

    rules = program.rules
    for c in rules:
        sources[c.clause_id] = SourceItem(c.clause_id, "rule", str(c), c)

    steps: Dict[str, DerivationStep] = {}
    stratum = 0
    changed = True
    while changed:
        changed = False
        stratum += 1
        pending: List[Tuple[Atom, DerivationStep]] = []
        for clause in rules:
            for theta, matched in _join(clause.body, index, {}):
                conclusion = clause.head.substitute(theta)
                if not conclusion.is_ground:
                    raise CompilationError(
                        "clause {} produced a non-ground conclusion {}".format(
                            clause.clause_id, conclusion))
                step_id = "{}{}".format(clause.clause_id, _binding_signature(clause, theta))
                if step_id in steps:
                    continue
                premises = frozenset(matched)
                known = conclusion in index
                if known and not options.keep_redundant:
                    continue
                premise_stratum = max((index.stratum(p) for p in premises), default=-1)
                step = DerivationStep(
                    step_id=step_id,
                    premises=premises,
                    conclusion=conclusion,
                    source=clause.clause_id,
                    stratum=stratum,
                    well_founded=(conclusion not in premises),
                )
                steps[step_id] = step
                if len(steps) > options.max_steps:
                    raise CompilationError(
                        "derivation record exceeded max_steps={}".format(options.max_steps))
                if not known:
                    pending.append((conclusion, step))
                changed = True
        for conclusion, _step in pending:
            index.add(conclusion, stratum)
        if not pending:
            # Only redundant firings this round; the fact set is at fixpoint.
            break

    ordered = tuple(sorted(steps.values(), key=lambda s: (s.stratum, s.step_id)))
    return NormalTheory(
        facts=frozenset(fact_source),
        steps=ordered,
        sources=sources,
        fact_source=fact_source,
        logic="datalog",
        notes=("fixpoint reached at stratum {}".format(stratum),),
    )


class DatalogBackend(LogicBackend):
    """Function-free Horn clauses with variables; recursion permitted."""

    name = "datalog"
    guarantees = (
        "ground-conclusions",
        "complete-fixpoint",
        "records-redundant-firings",
    )

    def compile(self, source: DatalogProgram,
                options: Optional[CompileOptions] = None) -> NormalTheory:
        return evaluate(source, options)

    def render_source(self, source: DatalogProgram) -> str:
        return str(source)


DATALOG = register(DatalogBackend())
