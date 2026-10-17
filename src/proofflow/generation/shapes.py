"""Abstract proof shapes: the construction target, before any theory exists.

Two things are easy to merge and expensive to
un-merge: the structure a generator *aims* for, and the support that is
actually derivable from the theory it produced.  This module only builds the
first.  The second is re-derived in :mod:`proofflow.generation.build`, and it,
not the shape, is the label authority.

A shape is a set of abstract rules over abstract atom names.  It carries no
ownership, no vocabulary and no language.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple


@dataclass(frozen=True)
class ShapeRule:
    premises: Tuple[str, ...]
    conclusion: str

    def __str__(self) -> str:
        return "{} -> {}".format(" & ".join(self.premises), self.conclusion)


@dataclass(frozen=True)
class ProofShape:
    """An abstract AND/OR-free proof skeleton with a single goal."""

    name: str
    rules: Tuple[ShapeRule, ...]
    goal: str

    @property
    def atoms(self) -> Tuple[str, ...]:
        out: Set[str] = {self.goal}
        for r in self.rules:
            out.add(r.conclusion)
            out.update(r.premises)
        return tuple(sorted(out))

    @property
    def leaves(self) -> Tuple[str, ...]:
        produced = {r.conclusion for r in self.rules}
        return tuple(sorted(a for a in self.atoms if a not in produced))

    @property
    def depth(self) -> int:
        """Longest path from a leaf to the goal, in rule applications."""
        memo: Dict[str, int] = {}
        by_conclusion: Dict[str, List[ShapeRule]] = {}
        for r in self.rules:
            by_conclusion.setdefault(r.conclusion, []).append(r)

        def d(a: str, path: Tuple[str, ...] = ()) -> int:
            if a in memo:
                return memo[a]
            if a in path:
                raise ValueError("shape {} is cyclic at {}".format(self.name, a))
            best = 0
            for r in by_conclusion.get(a, ()):
                best = max(best, 1 + max((d(p, path + (a,)) for p in r.premises), default=0))
            memo[a] = best
            return best

        return d(self.goal)

    @property
    def max_arity(self) -> int:
        return max((len(r.premises) for r in self.rules), default=0)

    def crossing_candidates(self) -> int:
        """Premise-consumption pairs that ownership could make cross agents."""
        return sum(len(r.premises) for r in self.rules)

    def validate(self) -> None:
        """Every atom is produced at most once and the shape is acyclic."""
        seen: Set[str] = set()
        for r in self.rules:
            if r.conclusion in seen:
                raise ValueError(
                    "shape {}: atom {} is produced by two rules; the exact "
                    "track needs a unique producer".format(self.name, r.conclusion))
            seen.add(r.conclusion)
            if len(set(r.premises)) != len(r.premises):
                raise ValueError("shape {}: rule {} repeats a premise".format(self.name, r))
        self.depth  # raises when cyclic
        if self.goal not in seen and self.rules:
            raise ValueError("shape {}: goal {} is not produced".format(self.name, self.goal))


def _name(prefix: str, i: int) -> str:
    return "{}{}".format(prefix, i)


def chain(length: int, name: str = "chain") -> ProofShape:
    """``a0 -> a1 -> ... -> a_length``.  One producer, one consumer, no AND."""
    if length < 1:
        raise ValueError("chain length must be at least 1")
    rules = tuple(ShapeRule((_name("a", i),), _name("a", i + 1)) for i in range(length))
    return ProofShape(name, rules, _name("a", length))


def conjunction(arity: int, name: str = "conjunction") -> ProofShape:
    """``b1 & ... & b_arity -> goal``, each branch from its own leaf.

    The confluence primitive: every branch is necessary and none can substitute
    for another, which is the distinction a plain agent graph cannot express.
    """
    if arity < 2:
        raise ValueError("conjunction arity must be at least 2")
    rules = [ShapeRule((_name("leaf", i),), _name("b", i)) for i in range(arity)]
    rules.append(ShapeRule(tuple(_name("b", i) for i in range(arity)), "goal"))
    return ProofShape(name, tuple(rules), "goal")


def fork(branches: int, depth: int, name: str = "fork") -> ProofShape:
    """Independent chains of ``depth`` steps reconverging at the goal."""
    if branches < 2 or depth < 1:
        raise ValueError("fork needs at least two branches of depth at least 1")
    rules: List[ShapeRule] = []
    tips: List[str] = []
    for b in range(branches):
        prev = "leaf{}_0".format(b)
        for d in range(depth):
            nxt = "m{}_{}".format(b, d + 1)
            rules.append(ShapeRule((prev,), nxt))
            prev = nxt
        tips.append(prev)
    rules.append(ShapeRule(tuple(tips), "goal"))
    return ProofShape(name, tuple(rules), "goal")


def shared_dag(branches: int, depth: int, name: str = "shared") -> ProofShape:
    """Branches that reconverge *and* share an intermediate result.

    Sharing is what makes the agent projection interesting: one produced fact
    is consumed by several rules, so a single transmission can serve several
    needs at one recipient while needing separate transmissions at others.
    """
    if branches < 2 or depth < 1:
        raise ValueError("shared_dag needs at least two branches of depth at least 1")
    rules: List[ShapeRule] = [ShapeRule(("seed",), "shared")]
    tips: List[str] = []
    for b in range(branches):
        prev = "shared"
        for d in range(depth):
            nxt = "s{}_{}".format(b, d + 1)
            premises = (prev, "leaf{}".format(b)) if d == 0 else (prev,)
            rules.append(ShapeRule(premises, nxt))
            prev = nxt
        tips.append(prev)
    rules.append(ShapeRule(tuple(tips), "goal"))
    return ProofShape(name, tuple(rules), "goal")


def local_only(depth: int = 2, name: str = "local") -> ProofShape:
    """A chain intended to sit entirely inside one agent: the ``T* = {}`` case."""
    return chain(depth, name=name)


def random_shape(rng: random.Random, depth: int = 3, width: int = 3,
                 max_arity: int = 2, sharing: float = 0.3,
                 name: str = "random", taper: bool = True) -> ProofShape:
    """A layered DAG with controlled depth, width, arity and reuse.

    ``sharing`` is the probability that a premise is drawn from an already-used
    atom rather than a fresh one, which is the knob for sharing of
    intermediate facts.  Every atom still has exactly one producer, so the
    exact-track guarantee survives; alternative proofs are added deliberately
    elsewhere, never as a side effect of generation.

    With ``taper`` (the original behaviour, kept so PFB-v1 reproduces) layer
    ``d`` has ``width - (d - 1)`` atoms, so a deep request collapses into a
    short proof after pruning. ``taper=False`` keeps every inner layer at
    ``width`` atoms and is what :data:`SCALED_CATALOGUE` uses.
    """
    if depth < 1 or width < 1 or max_arity < 1:
        raise ValueError("depth, width and max_arity must be positive")
    layers: List[List[str]] = [["l0_{}".format(i) for i in range(width)]]
    rules: List[ShapeRule] = []
    used: Set[str] = set(layers[0])

    for d in range(1, depth + 1):
        layer: List[str] = []
        if d == depth:
            size = 1
        else:
            size = max(1, width - (d - 1)) if taper else width
        for i in range(size):
            arity = rng.randint(1, max_arity)
            pool = [a for a in layers[d - 1]]
            # Sorted: set order depends on PYTHONHASHSEED and broke seed reproducibility.
            extra = [a for a in sorted(used) if a not in pool]
            premises: List[str] = []
            while len(premises) < arity:
                if extra and rng.random() < sharing:
                    cand = rng.choice(extra)
                else:
                    cand = rng.choice(pool) if pool else rng.choice(sorted(used))
                if cand not in premises:
                    premises.append(cand)
                if len(premises) >= len(pool) + len(extra):
                    break
            conclusion = "l{}_{}".format(d, i)
            rules.append(ShapeRule(tuple(premises), conclusion))
            layer.append(conclusion)
            used.add(conclusion)
        layers.append(layer)

    goal = layers[-1][0]
    shape = ProofShape(name, tuple(rules), goal)
    return prune_to_goal(shape)


def prune_to_goal(shape: ProofShape) -> ProofShape:
    """Drop rules the goal does not depend on."""
    by_conclusion: Dict[str, ShapeRule] = {r.conclusion: r for r in shape.rules}
    keep: List[ShapeRule] = []
    seen: Set[str] = set()
    frontier = [shape.goal]
    while frontier:
        a = frontier.pop()
        if a in seen:
            continue
        seen.add(a)
        r = by_conclusion.get(a)
        if r is None:
            continue
        keep.append(r)
        frontier.extend(r.premises)
    keep.sort(key=lambda r: (r.conclusion, r.premises))
    return ProofShape(shape.name, tuple(keep), shape.goal)


CATALOGUE = {
    "chain": lambda rng: chain(3),
    "conjunction": lambda rng: conjunction(2),
    "conjunction3": lambda rng: conjunction(3),
    "fork": lambda rng: fork(2, 2),
    "shared": lambda rng: shared_dag(2, 2),
    "local": lambda rng: local_only(2),
    "random": lambda rng: random_shape(rng),
}


@dataclass(frozen=True)
class Join:
    """One relational step of a :class:`RelationalShape`.

    The rule concluding ``conclusion`` uses ``premise`` not of the case but of
    an object the case is related to: the axiom is ``exists rel.premise [and
    ...] <= conclusion``, and ``rel(case, obj)`` is a case fact. With
    ``inclusion`` the case fact is a more specific relation ``sub(case, obj)``
    and the holder of the relation also owns the role inclusion ``sub <= rel``.
    """

    conclusion: str
    premise: str
    obj: str
    inclusion: bool = False


@dataclass(frozen=True)
class RelationalShape(ProofShape):
    """A proof shape in which some facts are about related objects.

    ``joins`` say which rules cross from an object to the case. Every atom of
    the sub-proof below a join's premise is about that join's object; all other
    atoms are about the case. The relation itself is a leaf that the team
    generator places at an agent other than the one that derives the object's
    property and the one that joins them: the distributed existential.
    """

    joins: Tuple[Join, ...] = ()

    def subject(self) -> Dict[str, str]:
        """Atom -> the individual it is about (``case`` or a join's object)."""
        producers = {r.conclusion: r for r in self.rules}
        out: Dict[str, str] = {}

        def mark(a: str, who: str) -> None:
            if a in out:
                if out[a] != who:
                    raise ValueError("shape {}: atom {} is about two individuals".format(self.name, a))
                return
            out[a] = who
            if a in producers:
                for p in producers[a].premises:
                    mark(p, who)
        for j in self.joins:
            mark(j.premise, j.obj)
        for a in self.atoms:
            out.setdefault(a, 'case')
        return out

    def validate(self) -> None:
        super().validate()
        by = {r.conclusion: r for r in self.rules}
        for j in self.joins:
            if j.conclusion not in by or j.premise not in by[j.conclusion].premises:
                raise ValueError("shape {}: join {} is not a rule premise".format(self.name, j))
        subject = self.subject()
        for r in self.rules:
            joined = {j.premise for j in self.joins if j.conclusion == r.conclusion}
            if any(subject[p] != subject[r.conclusion] for p in r.premises if p not in joined):
                raise ValueError("shape {}: rule {} mixes individuals".format(self.name, r))


def relational(objects: int, object_depth: Sequence[int], case_branches: int, tail: int,
               inclusions: Sequence[bool] = (), name: str = "relational") -> RelationalShape:
    """Facts about related objects, joined into a decision about the case.

    For each of ``objects`` objects a chain of ``object_depth[k]`` steps derives
    a property of the object (``o{k}_0 -> ... -> o{k}_d``), and a join rule
    ``exists rel_k.o{k}_d <= j{k}`` lifts it to the case. ``case_branches``
    chains of one step derive properties of the case from its own facts; one
    conjunction of every ``j`` and every case branch, then ``tail`` more steps,
    reach the goal. This is the recall example of the paper (a part is cracked,
    the unit has that part, so the unit is at risk) at random sizes.
    """
    if objects < 1 or len(object_depth) != objects or min(object_depth) < 1 or case_branches < 1 or tail < 0:
        raise ValueError("relational shape needs objects >= 1 with depth >= 1 and a case branch")
    rules: List[ShapeRule] = []
    joins: List[Join] = []
    tips: List[str] = []
    for k in range(objects):
        prev = "o{}_0".format(k)
        for d in range(object_depth[k]):
            nxt = "o{}_{}".format(k, d + 1)
            rules.append(ShapeRule((prev,), nxt))
            prev = nxt
        rules.append(ShapeRule((prev,), "j{}".format(k)))
        joins.append(Join("j{}".format(k), prev, "x{}".format(k), bool(inclusions[k]) if k < len(inclusions) else False))
        tips.append("j{}".format(k))
    for b in range(case_branches):
        rules.append(ShapeRule(("leaf{}".format(b),), "t{}".format(b)))
        tips.append("t{}".format(b))
    rules.append(ShapeRule(tuple(tips), "g0"))
    for t in range(tail):
        rules.append(ShapeRule(("g{}".format(t),), "g{}".format(t + 1)))
    shape = RelationalShape(name, tuple(rules), "g{}".format(tail), tuple(joins))
    shape.validate()
    return shape


def _relational(rng: random.Random) -> RelationalShape:
    objects = rng.choice((1, 1, 2))
    return relational(objects, [rng.randint(1, 3) for _ in range(objects)], rng.randint(1, 3),
                      rng.randint(0, 3), [rng.random() < 0.5 for _ in range(objects)])


#: Size-varying catalogue for the large certified dataset (v2). The seeded
#: generator draws the size first, then the structure, so the same motif
#: covers a range of team sizes instead of one. CATALOGUE above stays fixed:
#: the frozen PFB-v1 sample and every experiment on it are built from it.
SCALED_CATALOGUE = {
    "chain": lambda rng: chain(rng.randint(2, 10)),
    "conjunction": lambda rng: conjunction(rng.randint(2, 6)),
    "fork": lambda rng: fork(rng.randint(2, 4), rng.randint(1, 4)),
    "shared": lambda rng: shared_dag(rng.randint(2, 4), rng.randint(1, 3)),
    "random": lambda rng: random_shape(rng, depth=rng.randint(3, 7), width=rng.randint(3, 6),
                                       max_arity=rng.randint(2, 3), taper=False),
    # Relation and object property at different agents.
    "relational": _relational,
}
