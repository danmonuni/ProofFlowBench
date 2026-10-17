"""The EL description logic, compiled to its completion calculus.

Specialties are expressed as local concept axioms, with the
worked example ``Surveyed and Calibrated imply Ready`` where different agents
establish the two conjuncts.  This backend supports exactly that, and does so
without a second reasoning engine: EL classification is a fixpoint of four
completion rules, each of which is a Horn clause over the completion relations,
so the rules are emitted as Datalog clauses and evaluated by the shared engine.

The pay-off is that justification extraction is not a separate capability the
reasoner may or may not offer.  Every completion step is a recorded derivation
step naming the axiom that licensed it, so provenance, ownership projection and
interventions work here exactly as they do for Horn.

Two properties of the encoding are load-bearing and easy to get wrong:

*   An ABox is reduced to the TBox in the standard way, by treating each
    individual ``a`` as a concept name ``I_a``.  ``C(a)`` becomes ``I_a <= C``
    and ``r(a, b)`` becomes ``I_a <= exists r.I_b``.  Instance checking then
    reads off the completion set of ``I_a``.
*   Normalisation invents concept names and splits axioms.  Every generated
    clause keeps a ``parent`` link to the axiom the modeller wrote, so an agent
    owning that axiom owns all of its normalised consequences and nothing else.

Scope: EL with conjunction, existential restriction and top.  There is no
bottom, no disjointness and therefore no inconsistency to handle; the open
world semantics means a non-derivable atom is *unknown*, not false.  Section
5.2 already warns that "not derivable" is not classical negation, and that
warning is sharper here than in the Horn fragment.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.backend import CompileOptions, LogicBackend, register
from ..core.normal import CompilationError, NormalTheory, SourceId, SourceItem
from ..core.terms import Atom, Const, Var, atom, var
from .datalog import Clause, DatalogProgram, evaluate

TOP = "__top__"

_X = var("X")
_Y = var("Y")


# -- concept language ---------------------------------------------------


class Concept(abc.ABC):
    """An EL concept expression."""

    @abc.abstractmethod
    def render(self) -> str:
        ...

    def __str__(self) -> str:
        return self.render()


@dataclass(frozen=True)
class Top(Concept):
    def render(self) -> str:
        return "Top"


@dataclass(frozen=True)
class Name(Concept):
    name: str

    def render(self) -> str:
        return self.name


@dataclass(frozen=True)
class And(Concept):
    conjuncts: Tuple[Concept, ...]

    def __post_init__(self) -> None:
        if len(self.conjuncts) < 2:
            raise ValueError("And needs at least two conjuncts")

    def render(self) -> str:
        return "(" + " and ".join(c.render() for c in self.conjuncts) + ")"


@dataclass(frozen=True)
class Exists(Concept):
    role: str
    filler: Concept

    def render(self) -> str:
        return "exists {}.{}".format(self.role, self.filler.render())


def conj(*concepts: Concept) -> Concept:
    flat: List[Concept] = []
    for c in concepts:
        if isinstance(c, And):
            flat.extend(c.conjuncts)
        elif isinstance(c, Top):
            continue
        else:
            flat.append(c)
    if not flat:
        return Top()
    if len(flat) == 1:
        return flat[0]
    return And(tuple(flat))


# -- source axioms ------------------------------------------------------


@dataclass(frozen=True)
class Subsumption:
    """``lhs <= rhs``.  A TBox axiom: an agent's reusable capability."""

    axiom_id: SourceId
    lhs: Concept
    rhs: Concept

    def render(self) -> str:
        return "{} <= {}".format(self.lhs.render(), self.rhs.render())


@dataclass(frozen=True)
class ConceptAssertion:
    """``concept(individual)``.  An ABox fact: an observation."""

    axiom_id: SourceId
    individual: str
    concept: Concept

    def render(self) -> str:
        return "{}({})".format(self.concept.render(), self.individual)


@dataclass(frozen=True)
class RoleAssertion:
    """``role(subject, object)``."""

    axiom_id: SourceId
    role: str
    subject: str
    object: str

    def render(self) -> str:
        return "{}({}, {})".format(self.role, self.subject, self.object)


ELAxiom = object  # Subsumption | ConceptAssertion | RoleAssertion


@dataclass(frozen=True)
class ELOntology:
    tbox: Tuple[Subsumption, ...] = ()
    abox: Tuple[object, ...] = ()
    name: str = "ontology"

    def __post_init__(self) -> None:
        seen: Set[SourceId] = set()
        for a in tuple(self.tbox) + tuple(self.abox):
            aid = getattr(a, "axiom_id")
            if aid in seen:
                raise CompilationError("duplicate axiom id {!r}".format(aid))
            seen.add(aid)

    def render(self) -> str:
        lines = [a.render() for a in self.tbox]
        lines.extend(a.render() for a in self.abox)
        return "\n".join(lines)


def individual_concept(individual: str) -> str:
    """The concept name standing for an individual in the ABox reduction."""
    return "I_{}".format(individual)


def instance_query(concept: str, individual: str) -> Atom:
    """The normal-form atom asking whether ``concept(individual)`` holds."""
    return atom("sub", individual_concept(individual), concept)


def subsumption_query(sub: str, sup: str) -> Atom:
    """The normal-form atom asking whether ``sub <= sup`` holds."""
    return atom("sub", sub, sup)


# -- normalisation ------------------------------------------------------


@dataclass(frozen=True)
class NormalAxiom:
    """One of the four EL normal forms.

    ``kind`` is ``"simple"`` (A <= B), ``"conj"`` (A1 and A2 <= B),
    ``"exists_rhs"`` (A <= exists r.B) or ``"exists_lhs"`` (exists r.A <= B).
    """

    axiom_id: SourceId
    parent: SourceId
    kind: str
    lhs: Tuple[str, ...]
    rhs: str
    role: Optional[str] = None

    def render(self) -> str:
        if self.kind == "simple":
            return "{} <= {}".format(self.lhs[0], self.rhs)
        if self.kind == "conj":
            return "{} and {} <= {}".format(self.lhs[0], self.lhs[1], self.rhs)
        if self.kind == "exists_rhs":
            return "{} <= exists {}.{}".format(self.lhs[0], self.role, self.rhs)
        return "exists {}.{} <= {}".format(self.role, self.lhs[0], self.rhs)


class _Normaliser:
    """Structural transformation into EL normal form.

    The five rules are those of Baader, Brandt and Lutz.  Fresh names are
    deterministic in the axiom id and a counter so that recompiling the same
    ontology reproduces identical identifiers, which run replay depends on.
    """

    def __init__(self) -> None:
        self.out: List[NormalAxiom] = []
        self._counters: Dict[SourceId, int] = {}
        self._names: Dict[SourceId, int] = {}

    def fresh_name(self, parent: SourceId) -> str:
        n = self._names.get(parent, 0)
        self._names[parent] = n + 1
        return "N_{}_{}".format(parent, n)

    def emit(self, parent: SourceId, kind: str, lhs: Sequence[str], rhs: str,
             role: Optional[str] = None) -> None:
        n = self._counters.get(parent, 0)
        self._counters[parent] = n + 1
        self.out.append(NormalAxiom(
            axiom_id="{}#{}".format(parent, n),
            parent=parent,
            kind=kind,
            lhs=tuple(lhs),
            rhs=rhs,
            role=role,
        ))

    def _name_of(self, c: Concept) -> Optional[str]:
        if isinstance(c, Name):
            return c.name
        if isinstance(c, Top):
            return TOP
        return None

    def _as_name(self, parent: SourceId, c: Concept) -> str:
        """Return a concept name entailed by ``c``, introducing one if needed."""
        simple = self._name_of(c)
        if simple is not None:
            return simple
        fresh = self.fresh_name(parent)
        self.push(parent, c, Name(fresh))
        return fresh

    def push(self, parent: SourceId, lhs: Concept, rhs: Concept) -> None:
        # Right-hand side first: conjunction splits for any left-hand side.
        if isinstance(rhs, Top):
            return
        if isinstance(rhs, And):
            for d in rhs.conjuncts:
                self.push(parent, lhs, d)
            return

        if isinstance(rhs, Exists):
            filler = self._name_of(rhs.filler)
            if filler is None:
                fresh = self.fresh_name(parent)
                self.push(parent, Name(fresh), rhs.filler)
                filler = fresh
            lhs_name = self._name_of(lhs)
            if lhs_name is None:
                lhs_name = self._as_name(parent, lhs)
            self.emit(parent, "exists_rhs", (lhs_name,), filler, rhs.role)
            return

        rhs_name = self._name_of(rhs)
        assert rhs_name is not None  # Name or Top, and Top returned above

        if isinstance(lhs, Exists):
            filler = self._name_of(lhs.filler)
            if filler is None:
                filler = self._as_name(parent, lhs.filler)
            self.emit(parent, "exists_lhs", (filler,), rhs_name, lhs.role)
            return

        if isinstance(lhs, And):
            names = [self._name_of(c) or self._as_name(parent, c) for c in lhs.conjuncts]
            while len(names) > 2:
                fresh = self.fresh_name(parent)
                self.emit(parent, "conj", (names[0], names[1]), fresh)
                names = [fresh] + names[2:]
            self.emit(parent, "conj", (names[0], names[1]), rhs_name)
            return

        lhs_name = self._name_of(lhs)
        assert lhs_name is not None
        self.emit(parent, "simple", (lhs_name,), rhs_name)


def normalise(ontology: ELOntology) -> Tuple[Tuple[NormalAxiom, ...], Dict[SourceId, str]]:
    """Normalise TBox and ABox.  Returns the axioms and a display map."""
    n = _Normaliser()
    display: Dict[SourceId, str] = {}

    for ax in ontology.tbox:
        display[ax.axiom_id] = ax.render()
        n.push(ax.axiom_id, ax.lhs, ax.rhs)

    for ax in ontology.abox:
        display[ax.axiom_id] = ax.render()
        if isinstance(ax, ConceptAssertion):
            n.push(ax.axiom_id, Name(individual_concept(ax.individual)), ax.concept)
        elif isinstance(ax, RoleAssertion):
            n.push(ax.axiom_id,
                   Name(individual_concept(ax.subject)),
                   Exists(ax.role, Name(individual_concept(ax.object))))
        else:
            raise CompilationError("unsupported ABox axiom {!r}".format(ax))
    return tuple(n.out), display


# -- completion as clauses ---------------------------------------------


def completion_clauses(axioms: Sequence[NormalAxiom]) -> List[Clause]:
    """Emit one Datalog clause per normalised axiom.

    ``sub(X, B)`` means ``B`` is in the completion set of ``X``; ``rel(r, X, Y)``
    means the pair ``(X, Y)`` is in the completion relation for role ``r``.
    Each clause is identified by its axiom, so a derivation step records which
    axiom -- and therefore which agent's capability -- licensed it.
    """
    clauses: List[Clause] = []
    for ax in axioms:
        if ax.kind == "simple":
            # CR1
            clauses.append(Clause(
                ax.axiom_id, atom("sub", _X, ax.rhs), (atom("sub", _X, ax.lhs[0]),)))
        elif ax.kind == "conj":
            # CR2
            clauses.append(Clause(
                ax.axiom_id, atom("sub", _X, ax.rhs),
                (atom("sub", _X, ax.lhs[0]), atom("sub", _X, ax.lhs[1]))))
        elif ax.kind == "exists_rhs":
            # CR3
            clauses.append(Clause(
                ax.axiom_id, atom("rel", ax.role, _X, ax.rhs),
                (atom("sub", _X, ax.lhs[0]),)))
        elif ax.kind == "exists_lhs":
            # CR4
            clauses.append(Clause(
                ax.axiom_id, atom("sub", _X, ax.rhs),
                (atom("rel", ax.role, _X, _Y), atom("sub", _Y, ax.lhs[0]))))
        else:  # pragma: no cover - guarded by NormalAxiom construction
            raise CompilationError("unknown normal form {!r}".format(ax.kind))
    return clauses


def concept_names(axioms: Sequence[NormalAxiom], ontology: ELOntology) -> Tuple[str, ...]:
    names: Set[str] = set()
    for ax in axioms:
        names.update(ax.lhs)
        names.add(ax.rhs)
    for ax in ontology.abox:
        if isinstance(ax, ConceptAssertion):
            names.add(individual_concept(ax.individual))
        elif isinstance(ax, RoleAssertion):
            names.add(individual_concept(ax.subject))
            names.add(individual_concept(ax.object))
    names.discard(TOP)
    return tuple(sorted(names))


class ELBackend(LogicBackend):
    """EL classification and instance checking through completion.

    The derivation record is over the completion relations, not over the
    modeller's syntax.  Use :func:`instance_query` and :func:`subsumption_query`
    to build queries rather than constructing ``sub`` atoms by hand.
    """

    name = "el"
    guarantees = (
        "ground-conclusions",
        "complete-fixpoint",
        "records-redundant-firings",
        "open-world",
        "justifications-per-axiom",
    )

    def compile(self, source: ELOntology,
                options: Optional[CompileOptions] = None) -> NormalTheory:
        axioms, display = normalise(source)
        clauses = completion_clauses(axioms)

        # Calculus initialisation: every concept name is in its own completion
        # set and in that of Top.  These are properties of the calculus, not
        # anybody's knowledge, so they carry the public source marker.
        init: List[Clause] = []
        for cn in concept_names(axioms, source):
            init.append(Clause("__init_self_{}".format(cn), atom("sub", cn, cn)))
            init.append(Clause("__init_top_{}".format(cn), atom("sub", cn, TOP)))

        program = DatalogProgram(tuple(init + clauses), name=source.name)
        theory = evaluate(program, options)

        sources: Dict[SourceId, SourceItem] = {}
        for sid, item in theory.sources.items():
            if sid.startswith("__init_"):
                sources[sid] = SourceItem(sid, "calculus", item.display, item.payload)
                continue
            parent = sid.split("#", 1)[0]
            by_id = {a.axiom_id: a for a in axioms}
            nax = by_id.get(sid)
            sources[sid] = SourceItem(
                source_id=sid,
                kind="axiom",
                display=nax.render() if nax is not None else item.display,
                payload=nax,
                parent=parent,
            )
        for parent, text in display.items():
            kind = "assertion" if any(
                getattr(a, "axiom_id", None) == parent for a in source.abox) else "axiom"
            sources[parent] = SourceItem(parent, kind, text, None)

        return NormalTheory(
            facts=theory.facts,
            steps=theory.steps,
            sources=sources,
            fact_source=theory.fact_source,
            logic="el",
            notes=theory.notes + (
                "EL completion; open world, so a non-derived atom is unknown, "
                "not false",),
        )

    def render_source(self, source: ELOntology) -> str:
        return source.render()


EL = register(ELBackend())
