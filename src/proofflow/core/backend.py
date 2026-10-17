"""The logic-backend interface.

A backend owns one source syntax and one reasoning procedure.  Its single
obligation to the rest of the system is to report, for a given source theory,
the ground derivation steps that fired -- a :class:`NormalTheory`.

That obligation is deliberately stronger than entailment checking.  A reasoner
that answers "yes, entailed" without exposing the steps cannot support
provenance, ownership projection or interventions, so backends are required to
expose the derivation record: proof extraction is evaluated separately from
entailment.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass
from typing import Any, Dict, Generic, Iterable, Optional, Tuple, Type, TypeVar

from .normal import NormalTheory
from .terms import Atom

S = TypeVar("S")


@dataclass(frozen=True)
class CompileOptions:
    """Knobs a backend may honour when building the derivation record.

    ``goal``
        A query atom, when the caller wants the backend to stop as soon as the
        goal is settled.  Backends may ignore it; the proof layer slices anyway.
    ``max_steps``
        Safety bound on the derivation record.  Exceeding it raises.
    ``keep_redundant``
        Keep step instances whose conclusion was already derived.  These are
        genuine OR alternatives and are needed for alternative-proof analysis,
        so the default is to keep them.
    ``keep_non_well_founded``
        Keep firings that depend on atoms derived at the same or a later
        stratum.  They are recorded but excluded from proofs by default.
    """

    goal: Optional[Atom] = None
    max_steps: int = 200_000
    keep_redundant: bool = True
    keep_non_well_founded: bool = False


class LogicBackend(abc.ABC, Generic[S]):
    """Compiles a source theory of one logic into the common normal form."""

    #: Short registry name, e.g. ``"horn"``, ``"datalog"``, ``"el"``.
    name: str = "abstract"

    #: What the backend guarantees about its output, for track bookkeeping.
    #: Callers should not assume a guarantee that is not declared here.
    guarantees: Tuple[str, ...] = ()

    @abc.abstractmethod
    def compile(self, source: S, options: Optional[CompileOptions] = None) -> NormalTheory:
        """Return the derivation record for ``source``."""

    def entails(self, source: S, query: Atom) -> bool:
        """Default entailment: compile and look for the atom."""
        theory = self.compile(source, CompileOptions(goal=query))
        return query in theory.facts or query in theory.derived

    def render_source(self, source: S) -> str:  # pragma: no cover - reporting aid
        return repr(source)


_REGISTRY: Dict[str, LogicBackend] = {}


def register(backend: LogicBackend) -> LogicBackend:
    """Register a backend instance under its ``name``."""
    if backend.name in _REGISTRY:
        raise ValueError("backend {!r} already registered".format(backend.name))
    _REGISTRY[backend.name] = backend
    return backend


def get_backend(name: str) -> LogicBackend:
    try:
        return _REGISTRY[name]
    except KeyError:
        raise KeyError("no logic backend named {!r}; have {}".format(
            name, sorted(_REGISTRY)))


def available() -> Tuple[str, ...]:
    return tuple(sorted(_REGISTRY))
