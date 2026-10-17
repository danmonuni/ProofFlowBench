"""Renaming: the bijective part of presentation.

Three interventions are routinely bundled together
and then cannot be told apart: renaming, linguistic rendering, and role
framing.  This module is the first of the three and nothing else.  A renaming
is a bijection on predicate and constant names, so it is exactly invertible and
carries no linguistic or narrative content.

Bijectivity is enforced at construction.  A non-injective lexicon would make
``parse(render(I))`` lossy and quietly break the invariance contract that the
whole flavor layer is supposed to guarantee.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, Mapping, Optional, Sequence, Tuple

from ..core.terms import Atom, Const, Term, Var
from ..logics.horn import HornFact, HornRule, HornTheory


class RenamingError(Exception):
    pass


@dataclass(frozen=True)
class Renaming:
    """A bijection on predicate names and on constant names."""

    predicates: Mapping[str, str] = field(default_factory=dict)
    constants: Mapping[str, str] = field(default_factory=dict)
    name: str = "renaming"

    def __post_init__(self) -> None:
        for label, mapping in (("predicate", self.predicates), ("constant", self.constants)):
            values = list(mapping.values())
            if len(set(values)) != len(values):
                duplicates = sorted({v for v in values if values.count(v) > 1})
                raise RenamingError(
                    "{} renaming is not injective; {} are reused".format(label, duplicates))

    # -- application -----------------------------------------------------

    def predicate(self, p: str) -> str:
        return self.predicates.get(p, p)

    def constant(self, c: str) -> str:
        return self.constants.get(c, c)

    def term(self, t: Term) -> Term:
        return Const(self.constant(t.name)) if isinstance(t, Const) else t

    def atom(self, a: Atom) -> Atom:
        return Atom(self.predicate(a.predicate), tuple(self.term(t) for t in a.terms))

    def theory(self, theory: HornTheory) -> HornTheory:
        """Rename a theory, leaving every source identifier untouched.

        Source ids are the ownership keys.  Renaming them as well would make a
        renamed instance incomparable with its original, which would defeat the
        paired-ablation design.
        """
        return HornTheory(
            facts=tuple(HornFact(f.fact_id, self.atom(f.atom)) for f in theory.facts),
            rules=tuple(HornRule(r.rule_id,
                                 tuple(self.atom(p) for p in r.premises),
                                 self.atom(r.conclusion)) for r in theory.rules),
            name=theory.name,
        )

    def inverse(self) -> "Renaming":
        return Renaming(
            predicates={v: k for k, v in self.predicates.items()},
            constants={v: k for k, v in self.constants.items()},
            name="inverse-of-" + self.name,
        )


IDENTITY = Renaming(name="identity")


_ONSETS = ("b", "d", "f", "g", "k", "l", "m", "n", "p", "r", "s", "t", "v", "z",
           "br", "dr", "fl", "gl", "kr", "pl", "sn", "tr", "vr", "zl")
_NUCLEI = ("a", "e", "i", "o", "u", "ae", "ei", "ou")
_CODAS = ("", "l", "m", "n", "r", "s", "th", "sk", "nt", "rk")


def nonce_word(rng: random.Random, syllables: int = 2) -> str:
    out = []
    for _ in range(syllables):
        out.append(rng.choice(_ONSETS) + rng.choice(_NUCLEI) + rng.choice(_CODAS))
    return "".join(out)


def nonce_renaming(predicates: Iterable[str], constants: Iterable[str] = (),
                   seed: int = 0, name: str = "nonce",
                   reserved: Iterable[str] = ()) -> Renaming:
    """Map every symbol to a fresh pronounceable nonce word.

    Pronounceable rather than random strings on purpose: synthetic novelty does not remove tokenisation effects, and unreadable
    symbol soup would add a tokenisation confound to the grounding manipulation
    that is actually under study.

    ``reserved`` is the set of words the target grammar uses itself; pass
    ``grammar.reserved_words()`` so a nonce symbol cannot collide with one.
    """
    rng = random.Random(seed)
    used: set = set(w.lower() for w in reserved)

    def fresh(syllables: int) -> str:
        """Draw an unused word, avoiding anything the grammar reserves.

        A one-syllable draw can land on a short function word -- ``to`` is
        reachable and the passive grammar reserves it -- so the reserved set is
        seeded into ``used`` and the draw simply repeats.
        """
        for _ in range(10_000):
            w = nonce_word(rng, syllables)
            if w not in used:
                used.add(w)
                return w
        raise RenamingError("exhausted the nonce vocabulary")  # pragma: no cover

    return Renaming(
        predicates={p: fresh(2) for p in sorted(set(predicates))},
        constants={c: fresh(1) for c in sorted(set(constants))},
        name=name,
    )


def lexicon_renaming(predicates: Sequence[str], vocabulary: Sequence[str],
                     constants: Sequence[str] = (),
                     entity_vocabulary: Sequence[str] = (),
                     name: str = "lexicon",
                     renderer: Optional[object] = None) -> Renaming:
    """Map symbols onto a supplied word list, in order.

    Used for familiar-domain and counterfactual-domain flavors: the same
    theory, the same structure, a vocabulary the model has seen before.

    Passing ``renderer`` checks the vocabulary against that renderer's grammar
    immediately, which is where a multi-word or reserved term should be caught.
    """
    predicates = sorted(set(predicates))
    constants = sorted(set(constants))
    if len(vocabulary) < len(predicates):
        raise RenamingError(
            "vocabulary has {} words for {} predicates".format(
                len(vocabulary), len(predicates)))
    if constants and len(entity_vocabulary) < len(constants):
        raise RenamingError(
            "entity vocabulary has {} words for {} constants".format(
                len(entity_vocabulary), len(constants)))
    if renderer is not None:
        for word in tuple(vocabulary[:len(predicates)]):
            renderer.check_symbol(word, "predicate")
        for word in tuple(entity_vocabulary[:len(constants)]):
            renderer.check_symbol(word, "constant")
    return Renaming(
        predicates=dict(zip(predicates, vocabulary)),
        constants=dict(zip(constants, entity_vocabulary)),
        name=name,
    )


def theory_symbols(theory: HornTheory) -> Tuple[Tuple[str, ...], Tuple[str, ...]]:
    """The predicate and constant names appearing in a theory."""
    predicates: set = set()
    constants: set = set()
    atoms = [f.atom for f in theory.facts]
    for r in theory.rules:
        atoms.extend(r.premises)
        atoms.append(r.conclusion)
    for a in atoms:
        predicates.add(a.predicate)
        for t in a.terms:
            if isinstance(t, Const):
                constants.add(t.name)
    return tuple(sorted(predicates)), tuple(sorted(constants))
