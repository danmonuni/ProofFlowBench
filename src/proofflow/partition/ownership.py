"""Ownership: partitioning a theory across agents.

Ownership is assigned to *source items*, never to atoms directly.  An agent
starts with its owned facts, holds its owned rules, and can perform a
derivation step only when it owns the licensing item and holds every premise.
Receiving a conclusion does not transfer the rule
that produced it, so a rule is an operational capability, not a payload.

Ownership resolves through ``SourceItem.parent``, so a backend that normalises
its input still has exactly one owner per axiom the modeller wrote.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import (Dict, FrozenSet, Iterable, List, Mapping, Optional,
                    Sequence, Set, Tuple)

from ..core.normal import PUBLIC, DerivationStep, NormalTheory, SourceId, SourceItem
from ..core.terms import Atom

AgentId = str

#: Source kinds that are calculus bookkeeping rather than anybody's knowledge.
#: They are public by default: available to every agent, transmitted by nobody.
CALCULUS_KINDS = ("calculus",)


class OwnershipError(Exception):
    pass


@dataclass(frozen=True)
class Ownership:
    """A total assignment of ownable source items to agents."""

    agents: Tuple[AgentId, ...]
    owner: Mapping[SourceId, AgentId]
    answering_agent: AgentId

    def __post_init__(self) -> None:
        if not self.agents:
            raise OwnershipError("an instance needs at least one agent")
        if len(set(self.agents)) != len(self.agents):
            raise OwnershipError("duplicate agent identifiers")
        if self.answering_agent not in self.agents:
            raise OwnershipError(
                "answering agent {!r} is not among the agents".format(self.answering_agent))
        for sid, a in self.owner.items():
            if a != PUBLIC and a not in self.agents:
                raise OwnershipError(
                    "source {!r} assigned to unknown agent {!r}".format(sid, a))

    # -- resolution ------------------------------------------------------

    def of_source(self, theory: NormalTheory, source_id: SourceId) -> AgentId:
        root = theory.root_source(source_id)
        try:
            return self.owner[root]
        except KeyError:
            raise OwnershipError(
                "no owner assigned for source {!r} (root of {!r})".format(root, source_id))

    def of_step(self, theory: NormalTheory, step: DerivationStep) -> AgentId:
        return self.of_source(theory, step.source)

    def of_fact(self, theory: NormalTheory, a: Atom) -> AgentId:
        return self.of_source(theory, theory.fact_source[a])

    def items_of(self, theory: NormalTheory, agent: AgentId) -> Tuple[SourceId, ...]:
        return tuple(sorted(sid for sid in theory.ownable_sources()
                            if self.owner.get(sid) == agent))

    def facts_of(self, theory: NormalTheory, agent: AgentId) -> FrozenSet[Atom]:
        """Facts the agent starts with, including public ones."""
        out = set()
        for a in theory.facts:
            holder = self.of_fact(theory, a)
            if holder == agent or holder == PUBLIC:
                out.add(a)
        return frozenset(out)

    def steps_of(self, theory: NormalTheory, agent: AgentId) -> Tuple[DerivationStep, ...]:
        """Steps the agent is licensed to perform, including public ones."""
        return tuple(s for s in theory.steps
                     if self.of_step(theory, s) in (agent, PUBLIC))

    def describe(self, theory: NormalTheory) -> str:  # pragma: no cover
        lines = ["ownership over {} agents, answering agent {}".format(
            len(self.agents), self.answering_agent)]
        for agent in self.agents:
            items = self.items_of(theory, agent)
            lines.append("  {}: {}".format(agent, ", ".join(items) or "(nothing)"))
        public = tuple(sorted(sid for sid in theory.ownable_sources()
                              if self.owner.get(sid) == PUBLIC))
        if public:
            lines.append("  public: {} item(s)".format(len(public)))
        return "\n".join(lines)


def public_defaults(theory: NormalTheory) -> Dict[SourceId, AgentId]:
    """Source items that are public unless a caller says otherwise."""
    out: Dict[SourceId, AgentId] = {}
    for sid in theory.ownable_sources():
        item = theory.sources.get(sid)
        if item is not None and item.kind in CALCULUS_KINDS:
            out[sid] = PUBLIC
    return out


def assign(theory: NormalTheory, agents: Sequence[AgentId],
           answering_agent: Optional[AgentId] = None,
           explicit: Optional[Mapping[SourceId, AgentId]] = None,
           rng: Optional[random.Random] = None,
           seed: Optional[int] = None) -> Ownership:
    """Assign every ownable item, honouring ``explicit`` and public defaults.

    Anything not pinned by ``explicit`` and not a calculus item is distributed
    round-robin over a shuffled item order, which keeps assignments reproducible
    from a seed while avoiding the systematic correlation between proof depth
    and agent index that sequential assignment would create.
    """
    if rng is None:
        rng = random.Random(seed)
    agents = tuple(agents)
    owner: Dict[SourceId, AgentId] = dict(public_defaults(theory))
    if explicit:
        owner.update(explicit)

    free = [sid for sid in theory.ownable_sources() if sid not in owner]
    rng.shuffle(free)
    for i, sid in enumerate(free):
        owner[sid] = agents[i % len(agents)]

    return Ownership(
        agents=agents,
        owner=owner,
        answering_agent=answering_agent or agents[-1],
    )


def producer_owner(theory: NormalTheory, ownership: Ownership,
                   a: Atom, within: Optional[Iterable[DerivationStep]] = None
                   ) -> Optional[AgentId]:
    """Who supplies ``a``: the owner of its producing step, or of its assertion.

    ``within`` restricts attention to the steps of one proof, which is what the
    topology projection needs.  Returns ``None`` when nothing in scope produces
    the atom.
    """
    if within is not None:
        for s in within:
            if s.conclusion == a:
                return ownership.of_step(theory, s)
    if a in theory.fact_source:
        return ownership.of_fact(theory, a)
    return None
