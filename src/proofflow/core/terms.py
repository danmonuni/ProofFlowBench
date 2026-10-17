"""Terms and atoms.

The whole system is built on ground atoms.  Variables exist only inside source
rules of logics that have them (Datalog); the normal form produced by every
backend is ground.  Keeping that boundary sharp is what lets the proof,
partition and topology layers stay logic-agnostic.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Iterator, Optional, Tuple, Union


@dataclass(frozen=True, order=True)
class Const:
    """A ground individual."""

    name: str

    def __str__(self) -> str:
        return self.name


@dataclass(frozen=True, order=True)
class Var:
    """A first-order variable.  Never appears in a ground atom."""

    name: str

    def __str__(self) -> str:
        return "?" + self.name


Term = Union[Const, Var]
Substitution = Dict[Var, Const]


@dataclass(frozen=True)
class Atom:
    """A relational atom.  Ground when every term is a :class:`Const`."""

    predicate: str
    terms: Tuple[Term, ...] = ()

    def __post_init__(self) -> None:
        if not self.predicate:
            raise ValueError("atom predicate must be non-empty")

    @property
    def arity(self) -> int:
        return len(self.terms)

    @property
    def is_ground(self) -> bool:
        return all(isinstance(t, Const) for t in self.terms)

    @property
    def variables(self) -> Tuple[Var, ...]:
        return tuple(t for t in self.terms if isinstance(t, Var))

    def substitute(self, theta: Substitution) -> "Atom":
        if not self.terms:
            return self
        return Atom(
            self.predicate,
            tuple(theta.get(t, t) if isinstance(t, Var) else t for t in self.terms),
        )

    def match(self, ground: "Atom", theta: Substitution) -> Optional[Substitution]:
        """One-way matching of ``self`` (pattern) against a ground atom.

        Returns an extended substitution, or ``None`` if the pattern does not
        match under ``theta``.  The input substitution is not mutated.
        """
        if self.predicate != ground.predicate or self.arity != ground.arity:
            return None
        out = dict(theta)
        for pattern, value in zip(self.terms, ground.terms):
            if isinstance(pattern, Var):
                bound = out.get(pattern)
                if bound is None:
                    if not isinstance(value, Const):
                        return None
                    out[pattern] = value
                elif bound != value:
                    return None
            elif pattern != value:
                return None
        return out

    def __str__(self) -> str:
        if not self.terms:
            return self.predicate
        return "{}({})".format(self.predicate, ", ".join(str(t) for t in self.terms))

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "Atom({})".format(self)


def atom(predicate: str, *terms: Union[Term, str]) -> Atom:
    """Convenience constructor.  Bare strings become constants."""
    return Atom(predicate, tuple(Const(t) if isinstance(t, str) else t for t in terms))


def var(name: str) -> Var:
    return Var(name)


def constants(atoms: Iterable[Atom]) -> Iterator[Const]:
    for a in atoms:
        for t in a.terms:
            if isinstance(t, Const):
                yield t
