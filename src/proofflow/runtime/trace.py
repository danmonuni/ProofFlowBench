"""Claims, messages and the run trace.

The minimal claim is ``(claim_id, agent_id, atom, rule_id,
premise_refs, time)``.  Evidence references are structured, not prose: they
establish that support was locally available, which is a different thing from
establishing what the model computed internally, and the trace should not blur
the two.

Everything is recorded, including rejected claims and blocked messages.  A
runtime that silently dropped invalid output would make every downstream
competence number an overestimate.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Tuple

from ..core.normal import SourceId, StepId
from ..core.terms import Atom
from ..partition.ownership import AgentId


@dataclass(frozen=True)
class Claim:
    """An agent asserting that it holds an atom, with its stated support.

    Time convention: ``round`` is the round of the event that produced the
    claim. A ``received`` claim carries the *sending* round ``r`` (it is
    recorded when the message is applied at the end of round ``r``), while its
    :class:`Message` has ``delivered_round == r + 1``; the recipient can first
    act on it in round ``r + 1``. An ``inferred`` claim of round ``r`` is usable
    by its owner within round ``r`` (local chaining) and sendable in ``r``;
    ``initial`` claims have round 0. See :func:`available_round`.
    """

    claim_id: str
    agent: AgentId
    atom: Atom
    round: int
    rule_id: Optional[SourceId] = None
    premise_refs: Tuple[Atom, ...] = ()
    kind: str = "inferred"  # "initial" | "inferred" | "received"
    #: For an inferred claim, whether ``premise_refs`` equals the instantiated
    #: body of an owned rule that accepts it (``None``: not checked).
    premises_match: Optional[bool] = None

    def __str__(self) -> str:
        if self.kind == "inferred":
            return "{}: {} claims {} by {} from [{}]".format(
                self.claim_id, self.agent, self.atom, self.rule_id,
                ", ".join(str(p) for p in self.premise_refs))
        return "{}: {} {} {}".format(self.claim_id, self.agent, self.kind, self.atom)


def available_round(claim: Claim) -> int:
    """First round in which the claimant can act on the claimed atom."""
    if claim.kind == "received":
        return claim.round + 1
    return max(claim.round, 1)


@dataclass(frozen=True)
class Verdict:
    """A verifier decision.

    For an accepted inference, ``support`` is the verifier-selected premise
    set of an accepting owned rule instance (``rule`` its source), and
    ``premises_match`` says whether the submitted premises equal that body
    exactly. Acceptance under the default contract checks the conclusion,
    not the submitted proof reference.
    """

    accepted: bool
    reason: str = ""
    premises_match: Optional[bool] = None
    support: Optional[Tuple[Atom, ...]] = None
    rule: Optional[SourceId] = None

    def __bool__(self) -> bool:
        return self.accepted


@dataclass(frozen=True)
class Message:
    """One point-to-point transmission of one certified fact."""

    message_id: str
    sender: AgentId
    recipient: AgentId
    atom: Atom
    sent_round: int
    delivered_round: Optional[int] = None
    blocked: Optional[str] = None

    @property
    def delivered(self) -> bool:
        return self.blocked is None

    def __str__(self) -> str:
        tag = "" if self.delivered else " [BLOCKED: {}]".format(self.blocked)
        return "{}: {} -> {} : {} (r{}){}".format(
            self.message_id, self.sender, self.recipient, self.atom,
            self.sent_round, tag)


@dataclass
class Trace:
    """The full record of a run."""

    instance_id: str
    claims: List[Claim] = field(default_factory=list)
    rejected: List[Tuple[Claim, Verdict]] = field(default_factory=list)
    messages: List[Message] = field(default_factory=list)
    rounds: int = 0
    solved: bool = False
    stop_reason: str = ""
    holdings: Dict[AgentId, FrozenSet[Atom]] = field(default_factory=dict)
    llm_calls: int = 0

    # -- counts the evaluation table needs -------------------------------

    @property
    def delivered_messages(self) -> Tuple[Message, ...]:
        return tuple(m for m in self.messages if m.delivered)

    @property
    def blocked_messages(self) -> Tuple[Message, ...]:
        return tuple(m for m in self.messages if not m.delivered)

    @property
    def message_count(self) -> int:
        """Delivered fact transmissions, point to point."""
        return len(self.delivered_messages)

    @property
    def realised_channels(self) -> FrozenSet[Tuple[AgentId, AgentId]]:
        return frozenset((m.sender, m.recipient) for m in self.delivered_messages)

    @property
    def attempted_channels(self) -> FrozenSet[Tuple[AgentId, AgentId]]:
        return frozenset((m.sender, m.recipient) for m in self.messages)

    @property
    def inference_count(self) -> int:
        return sum(1 for c in self.claims if c.kind == "inferred")

    @property
    def rejection_count(self) -> int:
        return len(self.rejected)

    def transmissions(self) -> FrozenSet[Tuple[AgentId, AgentId, Atom]]:
        return frozenset((m.sender, m.recipient, m.atom) for m in self.delivered_messages)

    def describe(self) -> str:  # pragma: no cover - reporting aid
        lines = ["trace for {}: solved={} rounds={} messages={} rejected={}".format(
            self.instance_id, self.solved, self.rounds, self.message_count,
            self.rejection_count)]
        lines.append("  stop: {}".format(self.stop_reason))
        for m in self.messages:
            lines.append("  " + str(m))
        for c, v in self.rejected:
            lines.append("  REJECTED {} -- {}".format(c, v.reason))
        return "\n".join(lines)
