"""What a team can derive under a given set of channels.

This is the declarative counterpart of the runtime: a fixpoint over
``(agent, atom)`` pairs saying which agent can come to hold which fact when the
permitted channels are exactly ``channels``.  Every claim the topology layer
makes about necessity or sufficiency is checked against this function rather
than asserted; that is what auditing the labels means.

It is deliberately schedule-free.  The runtime has a declared scheduler and
an initial opportunity for every agent; under a fair schedule and reliable
channels the round-based runtime reaches this same fixpoint, so the difference
between them is a bug in one of the two, and the test suite checks that.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, FrozenSet, Iterable, Mapping, Optional, Sequence, Set, Tuple

from ..core.normal import PUBLIC, DerivationStep, NormalTheory
from ..core.terms import Atom
from ..partition.ownership import AgentId, Ownership
from .protocol import Protocol

Channel = Tuple[AgentId, AgentId]
#: One specific fact moving between two specific agents.  Withholding at this
#: granularity is what "withhold one message" means, as opposed
#: to blocking a channel: several transmissions can share a channel, so cutting
#: the channel is a strictly coarser intervention.
Wire = Tuple[AgentId, AgentId, Atom]


@dataclass(frozen=True)
class ReachabilityResult:
    holdings: Mapping[AgentId, FrozenSet[Atom]]
    rounds: int

    def holds(self, agent: AgentId, a: Atom) -> bool:
        return a in self.holdings.get(agent, frozenset())

    def solves(self, query: Atom, answering_agent: AgentId) -> bool:
        return self.holds(answering_agent, query)


def reachable(theory: NormalTheory, ownership: Ownership,
              channels: Iterable[Channel],
              protocol: Protocol = Protocol(),
              max_rounds: int = 10_000,
              withhold: Optional[Iterable[Wire]] = None) -> ReachabilityResult:
    """Fixpoint of local derivation plus permitted transmission.

    ``withhold`` blocks individual ``(sender, recipient, atom)`` transmissions
    while leaving their channel open, so the effect of one message can be
    separated from the effect of channel access.
    """
    channel_set: Set[Channel] = set(channels)
    blocked: Set[Wire] = set(withhold or ())
    agents = ownership.agents

    holdings: Dict[AgentId, Set[Atom]] = {a: set() for a in agents}
    # Owned and public initial facts.
    for a in agents:
        holdings[a].update(ownership.facts_of(theory, a))

    # Steps each agent is licensed to perform.
    licensed: Dict[AgentId, Tuple[DerivationStep, ...]] = {
        a: ownership.steps_of(theory, a) for a in agents}

    # Under the no-relay protocol, only an agent licensed to produce an atom
    # may send it.  Public producers count for every agent, since a public item
    # is held by all of them.
    producers: Dict[Atom, Set[AgentId]] = {}
    for a in agents:
        for s in licensed[a]:
            producers.setdefault(s.conclusion, set()).add(a)
        for f in ownership.facts_of(theory, a):
            producers.setdefault(f, set()).add(a)

    rounds = 0
    changed = True
    while changed and rounds < max_rounds:
        changed = False
        rounds += 1
        for a in agents:
            local = holdings[a]
            for s in licensed[a]:
                if s.conclusion not in local and s.premises <= local:
                    local.add(s.conclusion)
                    changed = True
        for sender, recipient in sorted(channel_set):
            if sender not in holdings or recipient not in holdings:
                continue
            for atom_ in tuple(holdings[sender]):
                if atom_ in holdings[recipient]:
                    continue
                if not protocol.relays and sender not in producers.get(atom_, ()):
                    continue
                if (sender, recipient, atom_) in blocked:
                    continue
                holdings[recipient].add(atom_)
                changed = True

    return ReachabilityResult(
        holdings={a: frozenset(v) for a, v in holdings.items()},
        rounds=rounds,
    )


def solves(theory: NormalTheory, ownership: Ownership, channels: Iterable[Channel],
           query: Atom, protocol: Protocol = Protocol(),
           withhold: Optional[Iterable[Wire]] = None) -> bool:
    """Whether the answering agent ends up holding the query."""
    return reachable(theory, ownership, channels, protocol, withhold=withhold).solves(
        query, ownership.answering_agent)
