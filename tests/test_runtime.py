"""Round semantics, claim verification, and message interventions."""

from __future__ import annotations

import pytest

from proofflow.core.instance import Instance
from proofflow.core.terms import atom
from proofflow.logics.horn import HORN, HornFact, HornRule, HornTheory
from proofflow.partition.ownership import Ownership
from proofflow.runtime.agents import (Agent, AgentAction, Inference, OraclePolicy,
                                      Send, SendEverything, SendNothing,
                                      FixedChannelPolicy)
from proofflow.runtime.engine import RunConfig, run, symbolic_agents
from proofflow.topology.protocol import Protocol
from proofflow.topology.reachability import reachable


def test_oracle_policy_attains_the_minimum(confluence):
    requirement = confluence.requirements().exact()
    trace = run(confluence, symbolic_agents(confluence, lambda a: OraclePolicy(requirement)))
    assert trace.solved
    assert trace.message_count == requirement.message_count == 3
    assert trace.realised_channels == requirement.channels
    assert trace.rejection_count == 0


def test_silent_team_fails(confluence):
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendNothing()))
    assert not trace.solved
    assert trace.message_count == 0
    assert "quiescence" in trace.stop_reason


def test_broadcast_solves_but_pays(confluence):
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendEverything()))
    assert trace.solved
    assert trace.message_count > confluence.requirements().exact().message_count


def test_relaying_is_blocked_under_the_exact_protocol(confluence):
    """Broadcast tries to forward facts it did not produce; those are refused."""
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendEverything()))
    reasons = {m.blocked for m in trace.blocked_messages}
    assert any("relaying is disabled" in (r or "") for r in reasons)


def test_relays_permitted_changes_the_track(confluence):
    relaxed = Instance(confluence.theory, confluence.ownership, confluence.query,
                       protocol=Protocol(relays=True))
    assert relaxed.protocol.track == "relaxed:relays"
    assert any("no longer unique" in c for c in relaxed.protocol.caveats())
    trace = run(relaxed, symbolic_agents(relaxed, lambda a: SendEverything()))
    assert trace.solved


def test_engine_agrees_with_the_reachability_fixpoint(confluence):
    """Two independent models of the same semantics must not disagree."""
    channels = confluence.requirements().exact().channels
    trace = run(confluence, symbolic_agents(confluence, lambda a: FixedChannelPolicy(channels)),
                RunConfig(channels=frozenset(channels)))
    fixpoint = reachable(confluence.theory, confluence.ownership, channels)
    for agent in confluence.agents:
        assert trace.holdings[agent] == fixpoint.holdings[agent]


def test_withholding_a_required_message_breaks_the_run(confluence):
    requirement = confluence.requirements().exact()
    trace = run(confluence,
                symbolic_agents(confluence, lambda a: OraclePolicy(requirement)),
                RunConfig(withhold=frozenset({("C", "D", atom("w"))})))
    assert not trace.solved
    assert any(m.blocked == "withheld by intervention" for m in trace.messages)


def test_blocking_a_channel_breaks_the_run(confluence):
    requirement = confluence.requirements().exact()
    permitted = frozenset(requirement.channels - {("A", "C")})
    trace = run(confluence,
                symbolic_agents(confluence, lambda a: OraclePolicy(requirement)),
                RunConfig(channels=permitted))
    assert not trace.solved
    assert any(m.blocked == "channel not permitted" for m in trace.messages)


def test_substitution_delivers_a_message_without_its_evidence(confluence):
    """Separates prompt length from evidence content."""
    requirement = confluence.requirements().exact()
    trace = run(confluence,
                symbolic_agents(confluence, lambda a: OraclePolicy(requirement)),
                RunConfig(substitute={("C", "D", atom("w")): atom("irrelevant")}))
    assert not trace.solved
    assert trace.message_count == 3
    assert atom("irrelevant") in trace.holdings["D"]


def test_message_budget_is_enforced(confluence):
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendEverything()),
                RunConfig(max_messages=2))
    assert trace.message_count <= 2
    assert any(m.blocked == "message budget exhausted" for m in trace.messages)


class _Liar(Agent):
    """Claims the query without owning any rule that concludes it."""

    def act(self, ctx):
        return AgentAction(inferences=(Inference(atom("q"), None, ()),))


def test_checked_execution_refuses_unsupported_claims(confluence):
    agents = symbolic_agents(confluence, lambda a: SendNothing())
    agents["D"] = _Liar()
    trace = run(confluence, agents)
    assert not trace.solved
    assert trace.rejection_count > 0
    assert atom("q") not in trace.holdings["D"]


def test_unchecked_execution_admits_them_but_records_it(confluence):
    unchecked = Instance(confluence.theory, confluence.ownership, confluence.query,
                         protocol=Protocol(checked=False))
    agents = symbolic_agents(unchecked, lambda a: SendNothing())
    agents["D"] = _Liar()
    trace = run(unchecked, agents)
    assert trace.solved
    assert trace.rejection_count > 0, "an admitted invalid claim must still be recorded"


def test_all_agents_get_an_initial_opportunity(confluence):
    """Indegree-zero scheduling would stop a connected baseline from starting."""
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendNothing()))
    assert atom("u") in trace.holdings["A"]
    assert atom("v") in trace.holdings["B"]


def test_trace_separates_attempted_from_realised_channels(confluence):
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendEverything()),
                RunConfig(channels=frozenset({("A", "C"), ("B", "C"), ("C", "D")})))
    assert trace.realised_channels <= trace.attempted_channels
    assert len(trace.attempted_channels) > len(trace.realised_channels)
