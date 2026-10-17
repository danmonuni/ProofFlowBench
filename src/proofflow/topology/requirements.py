"""Communication requirements projected from proofs.

For a proof and an ownership, the
required transmissions are exactly the premises a consuming agent cannot
produce itself, plus final delivery of the answer when the query's producer is
not the answering agent.

Three objects are kept apart throughout, because conflating them
is the error the whole design is meant to avoid:

``TransmissionSet.transmissions``
    ``T*``: which fact must move from whom to whom.
``TransmissionSet.channels``
    ``E*``: the projection onto agent pairs.  Several transmissions can share a
    channel, so ``|E*|`` is not a message count.
``RequirementFamily``
    The requirement sets of *all* minimal proofs.  With alternative proofs
    there is no single ``E*``, and the intersection and union answer different
    questions.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (Dict, FrozenSet, Iterable, List, Mapping, Optional,
                    Sequence, Set, Tuple)

from ..core.normal import PUBLIC, NormalTheory
from ..core.terms import Atom
from ..partition.ownership import AgentId, Ownership, producer_owner
from ..proof.proofs import Proof, ProofSet
from .protocol import Protocol
from .reachability import Channel


@dataclass(frozen=True)
class Transmission:
    """One certified fact moving from its producer to a consumer."""

    sender: AgentId
    recipient: AgentId
    atom: Atom

    @property
    def channel(self) -> Channel:
        return (self.sender, self.recipient)

    def __str__(self) -> str:
        return "{} -> {} : {}".format(self.sender, self.recipient, self.atom)


@dataclass(frozen=True)
class TransmissionSet:
    """``T*`` and its channel projection ``E*`` for one proof."""

    query: Atom
    transmissions: FrozenSet[Transmission]
    answering_agent: AgentId
    proof_step_ids: FrozenSet[str] = frozenset()

    @property
    def channels(self) -> FrozenSet[Channel]:
        return frozenset(t.channel for t in self.transmissions)

    @property
    def message_count(self) -> int:
        """Minimum fact transmissions under point-to-point unit cost."""
        return len(self.transmissions)

    @property
    def participating_agents(self) -> FrozenSet[AgentId]:
        out: Set[AgentId] = {self.answering_agent}
        for t in self.transmissions:
            out.add(t.sender)
            out.add(t.recipient)
        return frozenset(out)

    def agent_graph_is_acyclic(self, agents: Sequence[AgentId]) -> bool:
        """Whether ``(A, E*)`` is acyclic -- the static-DAG track condition.

        An acyclic proof-event graph does not imply this;
        it has to be checked after ownership assignment, which is what this
        method is for.
        """
        edges = self.channels
        adjacency: Dict[AgentId, List[AgentId]] = {a: [] for a in agents}
        for i, j in edges:
            if i == j:
                return False
            adjacency.setdefault(i, []).append(j)
            adjacency.setdefault(j, [])
        colour: Dict[AgentId, int] = {a: 0 for a in adjacency}

        def visit(n: AgentId) -> bool:
            colour[n] = 1
            for m in adjacency[n]:
                if colour[m] == 1:
                    return False
                if colour[m] == 0 and not visit(m):
                    return False
            colour[n] = 2
            return True

        return all(colour[n] != 0 or visit(n) for n in sorted(adjacency))

    def describe(self) -> str:  # pragma: no cover - reporting aid
        lines = ["{} transmission(s) over {} channel(s) for {}".format(
            len(self.transmissions), len(self.channels), self.query)]
        for t in sorted(self.transmissions, key=str):
            lines.append("  " + str(t))
        return "\n".join(lines)


def project_proof(theory: NormalTheory, proof: Proof, ownership: Ownership,
                  protocol: Protocol = Protocol()) -> TransmissionSet:
    """Build ``T*`` for one proof.

    Under the no-relay protocol this is exact.  With relays permitted the
    result is still a sufficient transmission set, but no longer the unique
    minimal one, and the protocol's own ``caveats`` say so.
    """
    transmissions: Set[Transmission] = set()

    for step in proof.steps:
        consumer = ownership.of_step(theory, step)
        if consumer == PUBLIC:
            # A public step is performed by whoever holds the premises; it
            # imposes no transmission of its own.
            continue
        for premise in sorted(step.premises, key=str):
            supplier = producer_owner(theory, ownership, premise, within=proof.steps)
            if supplier is None or supplier == PUBLIC or supplier == consumer:
                continue
            transmissions.add(Transmission(supplier, consumer, premise))

    if protocol.deliver_query:
        answerer = ownership.answering_agent
        supplier = producer_owner(theory, ownership, proof.query, within=proof.steps)
        if supplier is not None and supplier != PUBLIC and supplier != answerer:
            transmissions.add(Transmission(supplier, answerer, proof.query))

    return TransmissionSet(
        query=proof.query,
        transmissions=frozenset(transmissions),
        answering_agent=ownership.answering_agent,
        proof_step_ids=proof.step_ids,
    )


@dataclass(frozen=True)
class RequirementFamily:
    """Requirement sets across all minimal proofs of one query.

    ``complete`` false means the proof enumeration hit a bound.  Every
    aggregate below is then a bound rather than an answer: in particular
    ``unavoidable_channels`` may be too large, since an unseen proof could
    avoid one of them.
    """

    query: Atom
    requirements: Tuple[TransmissionSet, ...]
    complete: bool = True
    note: str = ""

    @property
    def solvable(self) -> bool:
        return bool(self.requirements)

    @property
    def unavoidable_channels(self) -> FrozenSet[Channel]:
        """Channels present in every minimal solution.

        An empty intersection does not mean no communication is required;
        it means no single channel is required by all proofs.
        """
        if not self.requirements:
            return frozenset()
        out = set(self.requirements[0].channels)
        for r in self.requirements[1:]:
            out &= r.channels
        return frozenset(out)

    @property
    def possible_channels(self) -> FrozenSet[Channel]:
        """Channels used by at least one minimal solution."""
        out: Set[Channel] = set()
        for r in self.requirements:
            out |= r.channels
        return frozenset(out)

    def minimal_channel_graphs(self) -> Tuple[FrozenSet[Channel], ...]:
        """The inclusion-minimal sufficient channel sets.

        Distinct proofs can give comparable channel sets, so the family is
        reduced to an antichain here.  These are not the same as the
        cost-minimising graphs: that is a different set, selected by
        :meth:`cheapest`, and the two must not be confused.
        """
        graphs = {r.channels for r in self.requirements}
        kept: List[FrozenSet[Channel]] = []
        for g in sorted(graphs, key=lambda s: (len(s), sorted(s))):
            if any(k <= g for k in kept):
                continue
            kept.append(g)
        return tuple(kept)

    def cheapest(self, per_message: float = 1.0,
                 per_channel: float = 0.0) -> Optional[TransmissionSet]:
        """The requirement set minimising a declared additive cost."""
        if not self.requirements:
            return None
        return min(self.requirements,
                   key=lambda r: (per_message * r.message_count
                                  + per_channel * len(r.channels),
                                  sorted(str(t) for t in r.transmissions)))

    @property
    def min_messages(self) -> Optional[int]:
        if not self.requirements:
            return None
        return min(r.message_count for r in self.requirements)

    def exact(self) -> TransmissionSet:
        """The single requirement set, when the instance has exactly one.

        Raises otherwise, including when the enumeration is incomplete: one
        seen requirement set is then not evidence of uniqueness.  Callers that
        want ``T*`` as *the* ground truth have to establish uniqueness first;
        a second proof can appear quietly after a theory edit.
        """
        if not self.complete:
            raise ValueError(
                "proof enumeration is incomplete ({}); there is no certified "
                "unique T*".format(self.note or "bound reached"))
        if len(self.requirements) != 1:
            raise ValueError(
                "instance has {} minimal proofs; there is no unique T*. Use "
                "unavoidable_channels, minimal_channel_graphs or cheapest "
                "instead".format(len(self.requirements)))
        return self.requirements[0]

    def describe(self) -> str:  # pragma: no cover - reporting aid
        head = "{} minimal solution(s) for {}{}".format(
            len(self.requirements), self.query,
            "" if self.complete else " (INCOMPLETE: {})".format(self.note))
        lines = [head]
        for r in self.requirements:
            lines.append("  --")
            lines.extend("  " + line for line in r.describe().splitlines())
        return "\n".join(lines)


def requirements(theory: NormalTheory, proofs: ProofSet, ownership: Ownership,
                 protocol: Protocol = Protocol()) -> RequirementFamily:
    """Project every minimal proof into its communication requirements."""
    sets = tuple(project_proof(theory, p, ownership, protocol) for p in proofs)
    # Distinct proofs can project to identical transmission sets; keep one each.
    seen: Dict[FrozenSet[Transmission], TransmissionSet] = {}
    for s in sets:
        seen.setdefault(s.transmissions, s)
    ordered = tuple(sorted(seen.values(),
                           key=lambda s: (s.message_count, len(s.channels),
                                          sorted(str(t) for t in s.transmissions))))
    return RequirementFamily(
        query=proofs.query,
        requirements=ordered,
        complete=proofs.complete,
        note=proofs.note,
    )
