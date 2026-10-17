"""Agent policies.

An agent sees only its :class:`~proofflow.core.instance.AgentView` and what has
been delivered to it.  The engine never hands an agent the reference graph, the
oracle schedule or another agent's theory, and the context object below is the
enforcement point for that.

Three reference policies ship here.  The oracle is the attainability baseline
and is *not* a competitor: it is constructed from the proof and
therefore knows the answer.  Broadcast and silent are the two ends of the
communication axis.  LLM agents live in the flavor layer, because they need a
renderer and a parser; they implement the same protocol.
"""

from __future__ import annotations

import abc
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.instance import AgentView
from ..core.normal import PUBLIC, DerivationStep, NormalTheory, SourceId
from ..core.terms import Atom
from ..partition.ownership import AgentId, Ownership
from ..topology.requirements import Transmission, TransmissionSet


@dataclass(frozen=True)
class Inference:
    """A derivation an agent wants to claim."""

    atom: Atom
    rule_id: Optional[SourceId]
    premises: Tuple[Atom, ...]


@dataclass(frozen=True)
class Send:
    recipient: AgentId
    atom: Atom


@dataclass(frozen=True)
class AgentContext:
    """What an agent may consult when it acts."""

    view: AgentView
    round: int
    held: FrozenSet[Atom]
    inbox: Tuple[Tuple[AgentId, Atom], ...]
    messages_remaining: Optional[int] = None

    @property
    def agent(self) -> AgentId:
        return self.view.agent


@dataclass(frozen=True)
class AgentAction:
    inferences: Tuple[Inference, ...] = ()
    sends: Tuple[Send, ...] = ()
    halt: bool = False


class Agent(abc.ABC):
    """A policy mapping a local context to claims and messages."""

    name = "agent"

    @abc.abstractmethod
    def act(self, ctx: AgentContext) -> AgentAction:
        ...

    @property
    def model_calls(self) -> int:
        """Model invocations this agent has made.

        Computation is its own evaluation dimension so that
        cost cannot be hidden in another resource: a policy that thinks harder
        per round should not look cheap because it sent fewer messages.
        Symbolic policies genuinely make none.
        """
        return 0


class SymbolicAgent(Agent):
    """Sound and complete local forward chaining, with a pluggable send policy.

    The agent is given its licensed steps directly.  That is legitimate: a rule
    is an operational capability the agent possesses, so knowing one's own
    rules is not privileged information.  What it is never given is which
    premises the *proof* needs or who holds them.
    """

    name = "symbolic"

    def __init__(self, steps: Sequence[DerivationStep],
                 send_policy: Optional["SendPolicy"] = None) -> None:
        self.steps = tuple(steps)
        self.send_policy = send_policy or SendNothing()

    def act(self, ctx: AgentContext) -> AgentAction:
        held = set(ctx.held)
        inferences: List[Inference] = []
        changed = True
        while changed:
            changed = False
            for step in self.steps:
                if step.conclusion in held or not step.premises <= held:
                    continue
                held.add(step.conclusion)
                inferences.append(Inference(
                    atom=step.conclusion,
                    rule_id=step.source,
                    premises=tuple(sorted(step.premises, key=str)),
                ))
                changed = True
        sends = self.send_policy.sends(ctx, frozenset(held))
        return AgentAction(tuple(inferences), tuple(sends))


class SendPolicy(abc.ABC):
    """Decides what an agent transmits, given what it now holds."""

    name = "policy"

    @abc.abstractmethod
    def sends(self, ctx: AgentContext, held: FrozenSet[Atom]) -> Sequence[Send]:
        ...


class SendNothing(SendPolicy):
    name = "silent"

    def sends(self, ctx: AgentContext, held: FrozenSet[Atom]) -> Sequence[Send]:
        return ()


class SendEverything(SendPolicy):
    """Broadcast every newly held atom to every peer.

    The fully connected baseline.  Point-to-point costing means
    this is expensive by construction, which is the point of including it.
    """

    name = "broadcast"

    def __init__(self) -> None:
        self._sent: Dict[Tuple[AgentId, AgentId, Atom], bool] = {}

    def sends(self, ctx: AgentContext, held: FrozenSet[Atom]) -> Sequence[Send]:
        out: List[Send] = []
        for a in sorted(held, key=str):
            for peer in ctx.view.peers:
                key = (ctx.agent, peer, a)
                if key in self._sent:
                    continue
                self._sent[key] = True
                out.append(Send(peer, a))
        return out


class OraclePolicy(SendPolicy):
    """Send exactly the transmissions of a chosen requirement set.

    Attains ``|T*|`` messages when the instance is solvable, which is the
    symbolic optimum.  Reaching it requires the proof, so this
    is an upper bound on attainable efficiency, never a method.
    """

    name = "oracle"

    def __init__(self, requirement: TransmissionSet) -> None:
        self.requirement = requirement
        self._sent: Set[Tuple[AgentId, AgentId, Atom]] = set()

    def sends(self, ctx: AgentContext, held: FrozenSet[Atom]) -> Sequence[Send]:
        out: List[Send] = []
        for t in sorted(self.requirement.transmissions, key=str):
            if t.sender != ctx.agent or t.atom not in held:
                continue
            key = (t.sender, t.recipient, t.atom)
            if key in self._sent:
                continue
            self._sent.add(key)
            out.append(Send(t.recipient, t.atom))
        return out


class FixedChannelPolicy(SendPolicy):
    """Send everything held along a fixed set of channels.

    The realistic shape of a *proposed topology*: a method proposes channels,
    and the run shows what traffic they actually carry.  Proposed topology
    and realised traffic are separate measures, and having a
    policy that separates them is how the trace can report both.
    """

    name = "fixed-channels"

    def __init__(self, channels: Iterable[Tuple[AgentId, AgentId]]) -> None:
        self.channels = frozenset(channels)
        self._sent: Set[Tuple[AgentId, AgentId, Atom]] = set()

    def sends(self, ctx: AgentContext, held: FrozenSet[Atom]) -> Sequence[Send]:
        out: List[Send] = []
        recipients = sorted(j for (i, j) in self.channels if i == ctx.agent)
        for a in sorted(held, key=str):
            for r in recipients:
                key = (ctx.agent, r, a)
                if key in self._sent:
                    continue
                self._sent.add(key)
                out.append(Send(r, a))
        return out
