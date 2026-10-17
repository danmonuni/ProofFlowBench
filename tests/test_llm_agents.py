"""LLM agents, driven by scripted clients so every test runs offline.

The point of these tests is not that a model can solve the task -- that is an
experiment, not a unit test.  It is that the *adapter* is honest: the flavor
round trip is exact, a malformed reply is counted rather than dropped, and an
unsupported claim is refused by the same verifier that judges a symbolic agent.
"""

from __future__ import annotations

from typing import Dict, List

import pytest

from proofflow.core.instance import Instance
from proofflow.core.terms import atom
from proofflow.flavor.flavor import Flavor, standard_flavors
from proofflow.flavor.framing import RoleFraming
from proofflow.flavor.generative import LLMClient
from proofflow.flavor.language import SymbolicParser, SymbolicRenderer
from proofflow.flavor.renaming import IDENTITY
from proofflow.runtime.engine import RunConfig, run
from proofflow.runtime.llm import (JsonActionFormat, LineActionFormat, LLMAgent,
                                   llm_agents, parser_coverage)


class PerAgentClient(LLMClient):
    """Dispatches on the "You are X." opening line of the prompt."""

    name = "per-agent"

    def __init__(self, scripts: Dict[str, List[str]], default: str = "") -> None:
        self.scripts = {k: list(v) for k, v in scripts.items()}
        self.default = default
        self.prompts: List[str] = []

    def complete(self, prompt: str, system: str = "", max_tokens: int = 2048) -> str:
        self.prompts.append(prompt)
        agent = prompt.splitlines()[0].removeprefix("You are ").rstrip(".")
        queue = self.scripts.get(agent)
        if queue:
            return queue.pop(0)
        return self.default


SYMBOLIC = Flavor("symbolic", IDENTITY, SymbolicRenderer(), SymbolicParser(),
                  RoleFraming("none"))


def _confluence_script() -> Dict[str, List[str]]:
    """A team that solves the confluence instance with exactly three messages."""
    return {
        "A": ["DERIVE u BY R1 FROM p\nSEND u TO C"],
        "B": ["DERIVE v BY R1 FROM r\nSEND v TO C"],
        "C": ["", "DERIVE w BY R1 FROM u; v\nSEND w TO D"],
        "D": ["", "", "DERIVE q BY R1 FROM s; w"],
    }


def test_llm_team_can_solve_the_instance(confluence):
    client = PerAgentClient(_confluence_script())
    agents = llm_agents(confluence, SYMBOLIC, client, LineActionFormat(),
                        model="scripted", with_directory=False)
    trace = run(confluence, agents)
    assert trace.solved
    assert trace.message_count == 3
    assert trace.realised_channels == confluence.requirements().exact().channels
    assert trace.llm_calls == sum(a.log.calls for a in agents.values())
    assert trace.llm_calls > 0


def test_model_calls_are_counted_as_their_own_cost(confluence):
    client = PerAgentClient(_confluence_script())
    agents = llm_agents(confluence, SYMBOLIC, client, LineActionFormat(),
                        with_directory=False)
    trace = run(confluence, agents)
    assert trace.llm_calls == 4 * trace.rounds


def test_unparseable_replies_stay_in_the_denominator(confluence):
    client = PerAgentClient({"A": ["I think u probably follows from p."]},
                            default="")
    agents = llm_agents(confluence, SYMBOLIC, client, LineActionFormat(),
                        with_directory=False)
    run(confluence, agents, RunConfig(max_rounds=1))
    log = agents["A"].log
    assert log.calls == 1
    assert log.parsed_clean == 0
    assert log.parser_coverage == 0.0
    assert log.unparsed
    assert parser_coverage(agents) < 1.0


def test_parser_coverage_is_none_before_any_call(confluence):
    agent = LLMAgent(confluence, "A", SYMBOLIC, PerAgentClient({}),
                     with_directory=False)
    assert agent.log.parser_coverage is None


def test_unsupported_claim_is_refused_by_the_same_verifier(confluence):
    """D claims the answer with no support; checked execution refuses it."""
    client = PerAgentClient({"D": ["DERIVE q"]}, default="")
    agents = llm_agents(confluence, SYMBOLIC, client, LineActionFormat(),
                        with_directory=False)
    trace = run(confluence, agents, RunConfig(max_rounds=1))
    assert not trace.solved
    assert trace.rejection_count >= 1
    assert atom("q") not in trace.holdings["D"]


def test_relaying_a_fact_the_agent_did_not_produce_is_blocked(confluence):
    client = PerAgentClient({
        "A": ["DERIVE u BY R1 FROM p\nSEND u TO C"],
        "C": ["", "SEND u TO D"],
    }, default="")
    agents = llm_agents(confluence, SYMBOLIC, client, LineActionFormat(),
                        with_directory=False)
    trace = run(confluence, agents, RunConfig(max_rounds=3))
    assert any("relaying is disabled" in (m.blocked or "") for m in trace.messages)


# -- the flavor round trip ----------------------------------------------


def test_agent_speaks_the_flavor_and_the_engine_sees_base_atoms(confluence):
    """A reply in domain language must arrive as the base atom ``u``."""
    domain = [f for f in standard_flavors(confluence.source, seed=0)
              if f.name == "domain"][0]
    surface_u = domain.clause(atom("u"))
    surface_p = domain.clause(atom("p"))
    client = PerAgentClient({
        "A": ["DERIVE {} BY R1 FROM {}\nSEND {} TO C".format(
            surface_u, surface_p, surface_u)]}, default="")
    agents = llm_agents(confluence, domain, client, LineActionFormat(),
                        with_directory=False)
    trace = run(confluence, agents, RunConfig(max_rounds=1))
    assert agents["A"].log.parser_coverage == 1.0
    assert atom("u") in trace.holdings["A"]
    delivered = [m for m in trace.messages if m.delivered]
    assert delivered and delivered[0].atom == atom("u")


def test_prompt_contains_only_flavor_vocabulary(confluence):
    domain = [f for f in standard_flavors(confluence.source, seed=0)
              if f.name == "domain"][0]
    client = PerAgentClient({}, default="")
    agents = llm_agents(confluence, domain, client, LineActionFormat(),
                        with_directory=False)
    run(confluence, agents, RunConfig(max_rounds=1))
    for prompt in client.prompts:
        body = prompt.split("Reply with")[0]
        for base_symbol in (" u ", " v ", " w ", " q "):
            assert base_symbol not in body


def test_prompt_never_reveals_the_oracle(confluence):
    client = PerAgentClient({}, default="")
    agents = llm_agents(confluence, SYMBOLIC, client, LineActionFormat(),
                        with_directory=False)
    run(confluence, agents, RunConfig(max_rounds=2))
    requirement = confluence.requirements().exact()
    for prompt in client.prompts:
        for sender, recipient in requirement.channels:
            assert "{} -> {}".format(sender, recipient) not in prompt
        assert str(requirement.message_count) not in prompt.split("turn")[0]


# -- rule labels --------------------------------------------------------


def test_rule_labels_are_local_and_order_free(confluence):
    """Labels come from rendered text, so they cannot encode proof depth."""
    client = PerAgentClient({}, default="")
    agents = llm_agents(confluence, SYMBOLIC, client, LineActionFormat(),
                        with_directory=False)
    for agent in confluence.agents:
        labels = sorted(agents[agent].codec.rule_text)
        assert labels == ["R{}".format(i + 1) for i in range(len(labels))]
    # Every agent here owns one rule, so each uses R1 regardless of its stage.
    assert all(list(agents[a].codec.rule_text) == ["R1"]
               for a in ("A", "B", "C", "D"))


def test_unknown_rule_label_is_not_invented(confluence):
    client = PerAgentClient({"A": ["DERIVE u BY R9 FROM p"]}, default="")
    agents = llm_agents(confluence, SYMBOLIC, client, LineActionFormat(),
                        with_directory=False)
    trace = run(confluence, agents, RunConfig(max_rounds=1))
    # R9 resolves to nothing, so the claim is judged on its premises alone and
    # still succeeds here -- the label is a reference, not a licence.
    assert atom("u") in trace.holdings["A"]


# -- both response formats ----------------------------------------------


def test_json_format_parses_an_action(confluence):
    client = PerAgentClient({
        "A": ['Here you go:\n{"derive": [{"statement": "u", "rule": "R1", '
              '"from": ["p"]}], "send": [{"statement": "u", "to": "C"}]}']},
        default='{"derive": [], "send": []}')
    agents = llm_agents(confluence, SYMBOLIC, client, JsonActionFormat(),
                        with_directory=False)
    trace = run(confluence, agents, RunConfig(max_rounds=1))
    assert agents["A"].log.parser_coverage == 1.0
    assert atom("u") in trace.holdings["A"]
    assert trace.message_count == 1


def test_json_format_records_malformed_json(confluence):
    client = PerAgentClient({"A": ["{not json at all}"]},
                            default='{"derive": [], "send": []}')
    agents = llm_agents(confluence, SYMBOLIC, client, JsonActionFormat(),
                        with_directory=False)
    run(confluence, agents, RunConfig(max_rounds=1))
    assert agents["A"].log.parser_coverage == 0.0
    assert any("did not parse" in u for u in agents["A"].log.unparsed)


def test_json_format_records_a_missing_object(confluence):
    client = PerAgentClient({"A": ["I would rather explain in words."]},
                            default='{"derive": [], "send": []}')
    agents = llm_agents(confluence, SYMBOLIC, client, JsonActionFormat(),
                        with_directory=False)
    run(confluence, agents, RunConfig(max_rounds=1))
    assert any("no JSON object" in u for u in agents["A"].log.unparsed)


@pytest.mark.parametrize("response_format", [LineActionFormat(), JsonActionFormat()])
def test_both_formats_declare_their_instructions(confluence, response_format):
    client = PerAgentClient({}, default="")
    agent = LLMAgent(confluence, "C", SYMBOLIC, client, response_format,
                     with_directory=False)
    from proofflow.runtime.agents import AgentContext
    ctx = AgentContext(view=confluence.public_view("C"), round=1,
                       held=frozenset(), inbox=())
    prompt = agent.build_prompt(ctx)
    assert "A, B, D" in prompt
    assert "R1" in prompt


def test_halt_is_honoured(confluence):
    client = PerAgentClient({"A": ["HALT"]}, default="")
    agents = llm_agents(confluence, SYMBOLIC, client, LineActionFormat(),
                        with_directory=False)
    trace = run(confluence, agents)
    assert trace.stop_reason == "an agent halted"
