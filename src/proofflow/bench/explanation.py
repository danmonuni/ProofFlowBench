"""Replay-audited evidence support in a trace, not hidden model causality.

The diagnostic uses local rule specifications and certified events. It is a
privileged upper bound for Task 1, not an unsupervised explanation competitor.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import FrozenSet, Tuple

from ..core.instance import Instance
from ..runtime.agents import Inference, Send
from ..runtime.engine import Verifier
from ..runtime.trace import Trace
from ..topology.reachability import Channel


@dataclass(frozen=True)
class TraceExplanation:
    solved: bool
    message_ids: Tuple[str, ...]
    inference_ids: Tuple[str, ...]
    channels: FrozenSet[Channel]
    event_edges: Tuple[Tuple[str, str], ...]
    note: str = 'one replay-validated proof; evidence availability, not internal causality'

    def to_document(self) -> dict:
        return {'solved': self.solved, 'message_ids': list(self.message_ids),
                'inference_ids': list(self.inference_ids), 'channels': sorted(map(list, self.channels)),
                'event_edges': list(map(list, self.event_edges)), 'note': self.note,
                'access': 'private-theories-and-certified-trace'}


def explain_trace(instance: Instance, trace: Trace) -> TraceExplanation:
    if trace.instance_id != instance.instance_id:
        raise ValueError('trace belongs to another instance')
    verifier = Verifier(instance.theory, instance.ownership, instance.licensed_steps)
    held = {a: {} for a in instance.agents}
    derived = {a: set() for a in instance.agents}
    parents = {}
    kinds = {}
    channels = {}
    for a in instance.agents:
        for fact in instance.ownership.facts_of(instance.theory, a):
            eid = 'initial:{}:{}'.format(a, fact)
            held[a][fact] = eid
            parents[eid] = ()
    ids = [c.claim_id for c in trace.claims] + [m.message_id for m in trace.messages]
    if len(set(ids)) != len(ids):
        raise ValueError('duplicate event identifiers')
    if any(c.round < 0 or c.round > trace.rounds for c in trace.claims):
        raise ValueError('claim outside trace rounds')
    for round_no in range(1, trace.rounds + 1):
        for claim in trace.claims:
            if claim.round != round_no or claim.kind != 'inferred':
                continue
            if claim.agent not in held:
                raise ValueError('unknown claimant')
            inf = Inference(claim.atom, claim.rule_id, claim.premise_refs)
            if not verifier.check_inference(claim.agent, inf, frozenset(held[claim.agent])).accepted:
                raise ValueError('trace contains an unsupported accepted inference')
            candidates = [s for s in instance.local_steps(claim.agent)
                          if s.conclusion == claim.atom and s.premises <= held[claim.agent].keys()
                          and (claim.rule_id is None or claim.rule_id in (
                              s.source, instance.theory.root_source(s.source)))]
            step = min(candidates, key=lambda s: (len(s.premises), s.step_id))
            parents[claim.claim_id] = tuple(held[claim.agent][p] for p in sorted(step.premises, key=str))
            kinds[claim.claim_id] = 'inference'
            derived[claim.agent].add(claim.atom)
            held[claim.agent].setdefault(claim.atom, claim.claim_id)
        # All sends are checked against the pre-delivery state of this round.
        deliveries = []
        for msg in trace.messages:
            if msg.sent_round != round_no or not msg.delivered:
                continue
            if msg.sender not in held or msg.recipient not in held:
                raise ValueError('unknown sender/recipient')
            if msg.delivered_round != round_no + 1:
                raise ValueError('message violates synchronous delivery semantics')
            if not verifier.check_send(msg.sender, Send(msg.recipient, msg.atom),
                                       frozenset(held[msg.sender]), instance.protocol,
                                       frozenset(derived[msg.sender])).accepted:
                raise ValueError('trace contains an unsupported delivered message')
            parents[msg.message_id] = (held[msg.sender][msg.atom],)
            kinds[msg.message_id] = 'message'
            channels[msg.message_id] = (msg.sender, msg.recipient)
            deliveries.append(msg)
        for msg in deliveries:
            held[msg.recipient].setdefault(msg.atom, msg.message_id)
    for msg in trace.delivered_messages:
        if msg.sent_round < 1 or msg.sent_round > trace.rounds:
            raise ValueError('message outside trace rounds')
    root = held[instance.answering_agent].get(instance.query)
    if trace.solved != (root is not None):
        raise ValueError('reported success disagrees with replayed evidence')
    support = set()
    todo = [root] if root else []
    while todo:
        eid = todo.pop()
        if eid in support:
            continue
        support.add(eid)
        todo.extend(parents[eid])
    messages = tuple(sorted(e for e in support if kinds.get(e) == 'message'))
    return TraceExplanation(root is not None, messages,
                            tuple(sorted(e for e in support if kinds.get(e) == 'inference')),
                            frozenset(channels[e] for e in messages),
                            tuple(sorted((p, e) for e in support for p in parents[e])))
