"""The execution engine: the rounds protocol and the scheduled protocol.

:func:`run` is the *rounds* protocol: every agent acts in every round.
:func:`run_turns` is the *scheduled* protocol: agents act one at a time in the
order of a turn list, each turn naming the agents its holder may send to.
Both share one loop (verifier, delivery, success check). For rounds,
the semantics are fixed and each clause is load-bearing:

*   Every agent gets an initial inference opportunity regardless of indegree.
    Starting only indegree-zero agents would stop a fully connected baseline
    from starting at all, confounding topology with scheduling.
*   Messages produced in a round are delivered after every agent has acted, so
    iteration order does not privilege whoever runs first.
*   The run stops at verified success, budget exhaustion, or quiescence.
*   The evaluator must not solve the task by unioning what everyone said.
    Success means the answering agent holds the query with locally available
    support, which is checked per agent, never globally.

Checked execution records invalid claims and refuses them as premises;
unchecked execution admits parseable claims and leaves the audit to analysis.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import (Callable, Dict, FrozenSet, Iterable, List, Mapping,
                    Optional, Sequence, Set, Tuple)

from ..core.instance import Instance
from ..core.normal import PUBLIC, DerivationStep, NormalTheory
from ..core.terms import Atom
from ..partition.ownership import AgentId, Ownership
from ..topology.protocol import Protocol
from .agents import Agent, AgentAction, AgentContext, Inference, Send, SymbolicAgent
from .trace import Claim, Message, Trace, Verdict


@dataclass(frozen=True)
class RunConfig:
    """Budgets and interventions for one run."""

    max_rounds: int = 50
    max_messages: Optional[int] = None
    #: Channels the runtime permits.  ``None`` means every ordered pair.
    channels: Optional[FrozenSet[Tuple[AgentId, AgentId]]] = None
    #: Transmissions to withhold: the withhold-one-message intervention.
    withhold: FrozenSet[Tuple[AgentId, AgentId, Atom]] = frozenset()
    #: Replace a withheld message with a well-typed substitute instead of
    #: dropping it, to separate evidence availability from message presence.
    substitute: Mapping[Tuple[AgentId, AgentId, Atom], Atom] = field(default_factory=dict)
    with_directory: bool = False
    #: Consecutive rounds without progress tolerated before stopping. Zero
    #: suits deterministic agents, for which one quiet round is a fixpoint;
    #: stochastic (LLM) agents can recover from a malformed reply on a retry.
    patience: int = 0
    #: Verify submitted proof references, not only conclusions (see
    #: :class:`Verifier`). Off by default: saved runs used conclusion checking.
    proof_carrying: bool = False


class Verifier:
    """Checks a claim against ownership and the claimant's local state.

    Two contracts. *Conclusion checking* (default) accepts an inference when
    some owned rule instance concluding it (restricted to the named rule, if
    one is given) has every premise locally available; the submitted
    ``premises`` are not required to be that body. The verdict still reports
    the verifier-selected ``support`` and whether the submitted premises match
    it exactly (``premises_match``), so provenance accuracy can be scored
    separately. *Proof-carrying* checking (``proof_carrying=True``) also
    requires a rule handle and premises equal to the instantiated body of an
    accepting owned rule, and rejects anything else.
    """

    def __init__(self, theory: NormalTheory, ownership: Ownership,
                 licensed_steps: Optional[Sequence[DerivationStep]] = None,
                 proof_carrying: bool = False) -> None:
        self.theory = theory
        self.ownership = ownership
        self.proof_carrying = proof_carrying
        self._licensed: Dict[AgentId, Dict[Atom, Tuple[DerivationStep, ...]]] = {}
        for agent in ownership.agents:
            by_conclusion: Dict[Atom, List[DerivationStep]] = {}
            for s in (theory.steps if licensed_steps is None else licensed_steps):
                if ownership.of_step(theory, s) not in (agent, PUBLIC):
                    continue
                by_conclusion.setdefault(s.conclusion, []).append(s)
            self._licensed[agent] = {k: tuple(v) for k, v in by_conclusion.items()}

    def check_inference(self, agent: AgentId, inf: Inference,
                        held: FrozenSet[Atom]) -> Verdict:
        candidates = self._licensed.get(agent, {}).get(inf.atom, ())
        if not candidates:
            return Verdict(False, "agent {} owns no rule concluding {}".format(
                agent, inf.atom))
        if inf.rule_id is not None:
            named = [s for s in candidates if s.source == inf.rule_id
                     or self.theory.root_source(s.source) == inf.rule_id]
            if not named:
                return Verdict(False, "agent {} does not own rule {}".format(
                    agent, inf.rule_id))
            candidates = tuple(named)
        accepting = [s for s in candidates if not s.premises - held]
        if accepting:
            submitted = frozenset(inf.premises)
            exact = [s for s in accepting if s.premises == submitted]
            step = exact[0] if exact else accepting[0]
            if self.proof_carrying and inf.rule_id is None:
                return Verdict(False, "proof-carrying claims must name the rule for {}".format(
                    inf.atom), premises_match=bool(exact))
            if self.proof_carrying and not exact:
                return Verdict(False, "submitted premises are not the body of an owned rule "
                               "for {}".format(inf.atom), premises_match=False)
            return Verdict(True, premises_match=bool(exact),
                           support=tuple(sorted(step.premises, key=str)), rule=step.source)
        shortfall = min((len(s.premises - held) for s in candidates), default=0)
        return Verdict(False, "premises not locally available ({} missing) for {}".format(
            shortfall, inf.atom))

    def check_send(self, agent: AgentId, send: Send, held: FrozenSet[Atom],
                   protocol: Protocol,
                   locally_derived: Optional[FrozenSet[Atom]] = None) -> Verdict:
        if send.atom not in held:
            return Verdict(False, "{} does not hold {}".format(agent, send.atom))
        if protocol.relays:
            return Verdict(True)
        produces = (send.atom in locally_derived if locally_derived is not None
                    else send.atom in self._licensed.get(agent, {}))
        owns_fact = send.atom in self.ownership.facts_of(self.theory, agent)
        if produces or owns_fact:
            return Verdict(True)
        return Verdict(False,
                       "{} holds {} but did not produce it; relaying is "
                       "disabled under this protocol".format(agent, send.atom))


def run(instance: Instance,
        agents: Mapping[AgentId, Agent],
        config: Optional[RunConfig] = None) -> Trace:
    """Execute one episode under the *rounds* protocol and return its trace.

    Every agent acts in every round, until success, the round budget, or
    ``patience + 1`` consecutive rounds without progress."""
    config = config or RunConfig()
    ownership = instance.ownership
    permitted = config.channels
    if permitted is None:
        permitted = frozenset((i, j) for i in ownership.agents
                              for j in ownership.agents if i != j)
    if config.max_rounds < 1:
        raise ValueError("run budgets must be nonnegative, with at least one round")
    plan = ((r, tuple(ownership.agents), permitted, {a: r for a in ownership.agents})
            for r in range(1, config.max_rounds + 1))
    return _execute(instance, agents, config, permitted, plan, rounds=True)


Turn = Tuple[AgentId, Tuple[AgentId, ...]]


def run_turns(instance: Instance,
              agents: Mapping[AgentId, Agent],
              turns: Sequence[Turn],
              config: Optional[RunConfig] = None) -> Trace:
    """Execute one episode under the *scheduled* protocol.

    ``turns`` is an ordered list of ``(agent, recipients)``: at step ``t`` only
    that agent acts, and it may send only to the listed recipients. A fact sent
    at step ``t`` is held by its recipient from then on and is usable at the
    recipient's next turn; the run ends after the last turn (or at success).
    The trace's ``round`` fields are step indices, so a fact delivered after an
    agent's last turn is visible to the diagnosis as such. An agent that keeps
    a ``recipients`` attribute (an LLM agent) is told the recipients of each
    turn, and is shown its own turn number."""
    config = config or RunConfig()
    ownership = instance.ownership
    turns = [(a, tuple(r)) for a, r in turns]
    for a, recipients in turns:
        if a not in ownership.agents or any(b not in ownership.agents or b == a for b in recipients):
            raise ValueError("a turn must name a known agent and other known agents as recipients")
    permitted = frozenset((a, b) for a, r in turns for b in r)

    def plan():
        visits: Dict[AgentId, int] = {}
        for t, (a, recipients) in enumerate(turns, 1):
            visits[a] = visits.get(a, 0) + 1
            yield t, (a,), frozenset((a, b) for b in recipients), {a: visits[a]}
    return _execute(instance, agents, config, permitted, plan(), rounds=False)


def _execute(instance: Instance, agents: Mapping[AgentId, Agent], config: RunConfig,
             permitted: FrozenSet[Tuple[AgentId, AgentId]], plan, rounds: bool) -> Trace:
    """The shared loop: each step of ``plan`` is ``(step, acting agents,
    channels open at this step, turn number shown to each acting agent)``."""
    missing = [a for a in instance.ownership.agents if a not in agents]
    if missing:
        raise KeyError(
            "no policy supplied for agent(s) {}; every agent needs one, because "
            "the runtime gives an initial inference opportunity to all of "
            "them regardless of indegree".format(missing))
    theory = instance.theory
    ownership = instance.ownership
    protocol = instance.protocol
    verifier = Verifier(theory, ownership, instance.licensed_steps,
                        proof_carrying=config.proof_carrying)
    if config.max_messages is not None and config.max_messages < 0:
        raise ValueError("run budgets must be nonnegative, with at least one round")
    if any(i not in ownership.agents or j not in ownership.agents or i == j
           for i, j in permitted):
        raise ValueError("channels must connect two distinct known agents")

    trace = Trace(instance_id=instance.instance_id)
    held: Dict[AgentId, Set[Atom]] = {
        a: set(ownership.facts_of(theory, a)) for a in ownership.agents}
    locally_derived: Dict[AgentId, Set[Atom]] = {a: set() for a in ownership.agents}
    inbox: Dict[AgentId, List[Tuple[AgentId, Atom]]] = {a: [] for a in ownership.agents}

    counter = 0
    for a in ownership.agents:
        for atom_ in sorted(held[a], key=str):
            counter += 1
            trace.claims.append(Claim(
                claim_id="c{}".format(counter), agent=a, atom=atom_, round=0,
                kind="initial"))

    views = {a: instance.public_view(a, budget=config.max_messages,
                                     with_directory=config.with_directory)
             for a in ownership.agents}

    message_no = 0
    quiet = 0
    finished = False
    for round_no, acting, open_now, shown in plan:
        trace.rounds = round_no
        actions: Dict[AgentId, AgentAction] = {}
        for a in acting:
            if not rounds and hasattr(agents[a], "recipients"):
                agents[a].recipients = tuple(sorted(j for i, j in open_now if i == a))
            ctx = AgentContext(
                view=views[a],
                round=shown[a],
                held=frozenset(held[a]),
                inbox=tuple(inbox[a]),
                messages_remaining=(None if config.max_messages is None
                                    else config.max_messages - trace.message_count),
            )
            actions[a] = agents[a].act(ctx)
            inbox[a] = []

        # Claims are applied after every agent has acted, so an agent cannot
        # consume a conclusion another agent reached in the same round.
        new_state: Dict[AgentId, Set[Atom]] = {a: set(held[a]) for a in ownership.agents}
        for a in acting:
            for inf in actions[a].inferences:
                counter += 1
                verdict = verifier.check_inference(a, inf, frozenset(new_state[a]))
                claim = Claim(
                    claim_id="c{}".format(counter), agent=a, atom=inf.atom,
                    round=round_no, rule_id=inf.rule_id,
                    premise_refs=inf.premises, kind="inferred",
                    premises_match=verdict.premises_match)
                if verdict.accepted or not protocol.checked:
                    new_state[a].add(inf.atom)
                    if verdict.accepted:
                        locally_derived[a].add(inf.atom)
                    trace.claims.append(claim)
                    if not verdict.accepted:
                        trace.rejected.append((claim, verdict))
                else:
                    trace.rejected.append((claim, verdict))

        pending: List[Message] = []
        for a in acting:
            for send in actions[a].sends:
                message_no += 1
                blocked: Optional[str] = None
                if send.recipient not in held:
                    blocked = "unknown recipient"
                elif (a, send.recipient) not in open_now:
                    blocked = "channel not permitted"
                elif (a, send.recipient, send.atom) in config.withhold:
                    blocked = "withheld by intervention"
                elif (config.max_messages is not None
                      and trace.message_count + len(
                          [m for m in pending if m.delivered]) >= config.max_messages):
                    blocked = "message budget exhausted"
                else:
                    verdict = verifier.check_send(a, send, frozenset(new_state[a]), protocol,
                                                   frozenset(locally_derived[a]))
                    if not verdict.accepted and protocol.checked:
                        blocked = verdict.reason
                payload = config.substitute.get((a, send.recipient, send.atom), send.atom)
                pending.append(Message(
                    message_id="m{}".format(message_no), sender=a,
                    recipient=send.recipient, atom=payload, sent_round=round_no,
                    delivered_round=None if blocked else round_no + 1,
                    blocked=blocked))

        for m in pending:
            trace.messages.append(m)
            if not m.delivered:
                continue
            inbox[m.recipient].append((m.sender, m.atom))
            if m.atom not in new_state[m.recipient]:
                new_state[m.recipient].add(m.atom)
                counter += 1
                trace.claims.append(Claim(
                    claim_id="c{}".format(counter), agent=m.recipient, atom=m.atom,
                    round=round_no, kind="received", premise_refs=(m.atom,)))

        progressed = any(new_state[a] != held[a] for a in ownership.agents)
        held = new_state

        if instance.query in held[ownership.answering_agent]:
            trace.solved = True
            trace.stop_reason = "answering agent holds the query"
            finished = True
            break
        if any(actions[a].halt for a in acting):
            trace.stop_reason = "an agent halted"
            finished = True
            break
        quiet = 0 if progressed else quiet + 1
        if rounds and quiet > config.patience:
            trace.stop_reason = "quiescence: no new facts and no pending messages"
            finished = True
            break
    if not finished:
        trace.stop_reason = "round budget exhausted" if rounds else "schedule complete"

    trace.holdings = {a: frozenset(v) for a, v in held.items()}
    trace.llm_calls = sum(agents[a].model_calls for a in ownership.agents)
    return trace


def symbolic_agents(instance: Instance,
                    policy_factory: Callable[[AgentId], object]) -> Dict[AgentId, Agent]:
    """Build a sound-and-complete symbolic agent per agent, with given policies."""
    out: Dict[AgentId, Agent] = {}
    for a in instance.agents:
        out[a] = SymbolicAgent(
            instance.local_steps(a),
            policy_factory(a),  # type: ignore[arg-type]
        )
    return out
