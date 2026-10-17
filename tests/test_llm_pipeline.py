"""The LLM pipeline on certified families, tested offline."""
import json
import random

import pytest

from proofflow.bench.family import FamilySession, llm_team_factory, split_episodes
from proofflow.flavor.flavor import flavor_by_name
from proofflow.flavor.generative import CachingClient, LLMClient, ScriptedClient
from proofflow.generation.el_catalogue import recall, sanctions
from proofflow.generation.families import certify, family_from_shape
from proofflow.generation.shapes import CATALOGUE
from proofflow.runtime.agents import AgentContext
from proofflow.runtime.llm import JsonActionFormat, LLMAgent
from proofflow.runtime.simulated import PromptSolverClient


@pytest.fixture(scope='module')
def family():
    return certify(recall())


def solver_session(family, flavor, capabilities='schema', omission=0.0, test=None):
    clients = []

    def team(instance, channels):
        presentation = flavor_by_name(instance.source, flavor)

        def client(agent):
            c = PromptSolverClient(presentation, omission=omission, seed=len(clients))
            clients.append(c)
            return c
        return llm_team_factory(family.spec.team, client, 'prompt-solver', flavor=flavor,
                                capabilities=capabilities)(instance, channels)
    split = split_episodes(family.episodes(), seed=0)
    if test:
        split = type(split)({**split.groups, 'test': split.groups['test'][:test]}, split.mode, split.seed)
    return FamilySession(family, split, team_factory=team, policy_name='llm'), clients


@pytest.mark.parametrize('flavor', ['symbolic', 'english', 'nonce', 'domain', 'counterfactual'])
@pytest.mark.parametrize('capabilities', ['ground', 'schema'])
def test_prompt_alone_suffices_in_every_flavor(family, flavor, capabilities):
    session, clients = solver_session(family, flavor, capabilities, test=4)
    session.freeze(family.certificate.channels, 'certified')
    result = session.evaluate()
    assert result['summary']['success_rate'] == 1
    assert all(log['parser_coverage'] == 1 for run in result['runs']
               for log in run['llm_logs'].values() if log['parser_coverage'] is not None)
    assert not any(c.unreadable for c in clients)
    assert all(run['trace']['rejection_count'] == 0 for run in result['runs'])


def test_schema_capabilities_list_each_axiom_once():
    family = certify(sanctions())
    instance = family.compile(family.spec.episode(0))
    flavor = flavor_by_name(instance.source, 'english')
    ground = LLMAgent(instance, 'Risk', flavor, ScriptedClient([]))
    schema = LLMAgent(instance, 'Risk', flavor, ScriptedClient([]), capabilities='schema')
    assert len(schema.codec.rule_text) == 1 < len(ground.codec.rule_text)
    assert 'If X is relatedTo of Y' in schema.codec.rule_text['R1']
    with pytest.raises(ValueError):
        LLMAgent(instance, 'Risk', flavor, ScriptedClient([]), capabilities='both')


def test_omission_makes_the_solver_fail_sometimes(family):
    session, _ = solver_session(family, 'symbolic', omission=0.5, test=6)
    session.freeze(family.certificate.channels, 'certified')
    assert session.evaluate()['summary']['success_rate'] < 1


def test_one_flavor_is_built_without_the_others():
    big = family_from_shape(CATALOGUE['fork'](random.Random(0)), 0, optional_facts=2, alternatives=2)
    instance = certify(big).compile(big.episode(0))
    assert flavor_by_name(instance.source, 'symbolic').name == 'symbolic'
    with pytest.raises(ValueError, match='unknown flavor'):
        flavor_by_name(instance.source, 'klingon')


class UsageClient(LLMClient):
    """Replies with nothing, reporting fixed usage; optionally a fallback model."""

    def __init__(self, served='m-1'):
        self.served = served

    def complete(self, prompt, system='', max_tokens=2048):
        self.last_usage = {'input_tokens': 100, 'output_tokens': 10, 'stop_reason': 'end_turn',
                           'requested_model': 'm-1', 'served_model': self.served}
        return json.dumps({'derive': [], 'send': []})


def test_token_usage_is_summed_and_fallbacks_are_flagged(family):
    served = iter(['m-1', 'other-model'] * 50)
    factory = llm_team_factory(family.spec.team, lambda a: UsageClient(next(served)), 'm-1')
    split = split_episodes(family.episodes(), seed=0)
    split = type(split)({**split.groups, 'test': split.groups['test'][:1]}, split.mode, split.seed)
    session = FamilySession(family, split, team_factory=factory, policy_name='llm', max_rounds=2)
    session.freeze(family.certificate.channels, 'certified')
    run = session.evaluate()['runs'][0]
    usage, calls = run['token_usage'], run['trace']['llm_calls']
    assert calls >= 4 and usage['calls'] == calls and usage['input_tokens'] == 100 * calls
    # Clients alternate between the requested and a fallback model per agent.
    assert 0 < usage['served_by_other_model'] < calls


def test_skip_idle_avoids_repeat_calls(family):
    instance = family.compile(family.spec.episode(0))
    client = UsageClient()
    agent = LLMAgent(instance, 'Analyst', flavor_by_name(instance.source, 'symbolic'), client,
                     response_format=JsonActionFormat(), skip_idle=True)
    ctx = AgentContext(view=instance.public_view('Analyst'), round=1, held=frozenset(), inbox=())
    for r in range(1, 4):
        agent.act(AgentContext(view=ctx.view, round=r, held=frozenset(), inbox=()))
    assert (agent.log.calls, agent.log.skipped_idle) == (1, 2)


def test_cache_keeps_usage_and_marks_replays(tmp_path):
    cache = CachingClient(UsageClient(), str(tmp_path / 'cache.json'))
    cache.complete('p')
    assert cache.last_usage['input_tokens'] == 100 and 'from_cache' not in cache.last_usage
    replay = CachingClient(UsageClient(), str(tmp_path / 'cache.json'))
    replay.complete('p')
    assert replay.hits == 1 and replay.last_usage['from_cache']


def test_openai_compatible_request_shape_and_thinking_strip():
    from proofflow.flavor.generative import OpenAICompatibleClient, strip_thinking
    client = OpenAICompatibleClient(reasoning_effort='none', seed=3)
    body = client.request('hi', 'sys', 100)
    assert body['model'] == 'qwen3.5:9b' and body['reasoning_effort'] == 'none' and body['seed'] == 3
    assert body['messages'][0] == {'role': 'system', 'content': 'sys'} and 'temperature' not in body
    assert 'reasoning_effort' not in OpenAICompatibleClient().request('hi', '', 10)
    assert strip_thinking('<think>a\nb</think> {"x": 1}') == '{"x": 1}'


def test_agents_are_told_only_their_outgoing_channels(family):
    instance = family.compile(family.spec.episode(0))
    channels = family.certificate.channels
    factory = llm_team_factory(family.spec.team, lambda a: ScriptedClient([]), 'm')
    team = factory(instance, channels)
    ctx = lambda a: AgentContext(view=instance.public_view(a), round=1, held=frozenset(), inbox=())
    assert 'You can send messages only to: Analyst.' in team['Lab'].build_prompt(ctx('Lab'))
    assert 'only to: nobody.' in team['Compliance'].build_prompt(ctx('Compliance'))
    hidden = llm_team_factory(family.spec.team, lambda a: ScriptedClient([]), 'm', tell_channels=False)
    assert 'You can send messages only to' not in hidden(instance, channels)['Lab'].build_prompt(ctx('Lab'))


def test_patience_lets_a_slow_team_recover(family):
    from proofflow.runtime.engine import RunConfig, run
    instance = family.compile(family.spec.episode(0))
    oracle_like = PromptSolverClient(flavor_by_name(instance.source, 'symbolic'))
    calls = {'n': 0}

    class Late(LLMClient):
        """Silent for the first three replies, then a competent solver."""
        def __init__(self, inner):
            self.inner = inner
        def complete(self, prompt, system='', max_tokens=2048):
            calls['n'] += 1
            return '{"derive": [], "send": []}' if calls['n'] <= 3 else self.inner.complete(prompt, system, max_tokens)

    def team():
        flavor = flavor_by_name(instance.source, 'symbolic')
        return {a: LLMAgent(instance, a, flavor, Late(PromptSolverClient(flavor)) if a == 'Lab'
                            else PromptSolverClient(flavor), response_format=JsonActionFormat(),
                            capabilities='schema', recipients=sorted(j for i, j in family.certificate.channels if i == a))
                for a in instance.agents}
    edges = family.certificate.channels
    calls['n'] = 0
    assert not run(instance, team(), RunConfig(channels=edges)).solved
    calls['n'] = 0
    assert run(instance, team(), RunConfig(channels=edges, patience=3)).solved


def test_skip_idle_retries_a_malformed_reply(family):
    instance = family.compile(family.spec.episode(0))
    agent = LLMAgent(instance, 'Analyst', flavor_by_name(instance.source, 'symbolic'),
                     ScriptedClient(['not json', '{"derive": [], "send": []}', 'unused']),
                     response_format=JsonActionFormat(), skip_idle=True)
    view = instance.public_view('Analyst')
    for r in (1, 2, 3):
        agent.act(AgentContext(view=view, round=r, held=frozenset(), inbox=()))
    assert (agent.log.calls, agent.log.skipped_idle) == (2, 1)


def test_diagnostics_localise_the_first_failure(family):
    from proofflow.bench.diagnostics import proof_diagnostics
    from proofflow.bench.family import direct_team
    from proofflow.bench.learners import noisy_team
    from proofflow.runtime.engine import RunConfig, run
    from proofflow.serialization.views import trace_document
    instance = family.compile(family.spec.episode(0))
    edges = family.certificate.channels
    ok = proof_diagnostics(instance, trace_document(run(instance, direct_team(instance, edges), RunConfig(channels=edges))))
    assert ok['first_failure'] == 'none' and ok['proof_progress'] == ok['required_delivered'] == 1
    cut = edges - {('Lab', 'Analyst')}
    d = proof_diagnostics(instance, trace_document(run(instance, direct_team(instance, cut), RunConfig(channels=cut))))
    assert (d['first_failure'], d['first_failure_agent']) == ('communication', 'Analyst')
    assert d['first_failure_missing'].startswith('Defective') and d['required_delivered'] < 1
    lazy = noisy_team(0.999, 0)(instance, edges)
    d = proof_diagnostics(instance, trace_document(run(instance, lazy, RunConfig(channels=edges))))
    assert d['first_failure'] == 'inference' and d['proof_progress'] == 0


def test_compact_prompts_are_short_and_still_sufficient(family):
    instance = family.compile(family.spec.episode(0))
    full = llm_team_factory(family.spec.team, lambda a: ScriptedClient([]), 'm', capabilities='schema')
    compact = llm_team_factory(family.spec.team, lambda a: ScriptedClient([]), 'm', capabilities='schema',
                               prompt_style='compact')
    ctx = AgentContext(view=instance.public_view('Analyst'), round=1, held=frozenset(), inbox=())
    long_ = full(instance, family.certificate.channels)['Analyst']
    short = compact(instance, family.certificate.channels)['Analyst']
    assert len(short.build_prompt(ctx)) + len(short.system) < 0.5 * (len(long_.build_prompt(ctx)) + len(long_.system))
    reply = '{"derive":[{"s":"AtRisk(unit)","r":"R1","from":["hasPart(unit, valve)"]}],"send":[{"s":"AtRisk(unit)","to":"Compliance"}]}'
    parsed = short.format.parse(reply, short.codec)
    assert parsed.clean and parsed.sends[0].recipient == 'Compliance' and parsed.inferences[0].rule_id
    # The prompt-only solver still solves every episode from compact prompts.
    split = split_episodes(family.episodes(), seed=0)
    split = type(split)({**split.groups, 'test': split.groups['test'][:3]}, split.mode, split.seed)

    def team(inst, channels):
        flavor = flavor_by_name(inst.source, 'english')
        return llm_team_factory(family.spec.team, lambda a: PromptSolverClient(flavor), 'solver', flavor='english',
                                capabilities='schema', prompt_style='compact')(inst, channels)
    session = FamilySession(family, split, team_factory=team, policy_name='llm')
    session.freeze(family.certificate.channels, 'certified')
    assert session.evaluate()['summary']['success_rate'] == 1


def test_budget_client_stops_before_overspending(tmp_path):
    from proofflow.flavor.generative import BudgetClient, BudgetExceeded, load_env
    class Priced(UsageClient):
        def complete(self, prompt, system='', max_tokens=2048):
            text = super().complete(prompt, system, max_tokens)
            self.last_usage['cost_usd'] = 0.4
            return text
    client = BudgetClient(Priced(), budget_usd=1.0)
    for _ in range(3):
        client.complete('p')
    assert abs(client.spent_usd - 1.2) < 1e-9
    with pytest.raises(BudgetExceeded):
        client.complete('p')
    env = tmp_path / '.env'
    env.write_text('# comment\nPFB_TEST_KEY="abc"\nPFB_EMPTY=\n')
    import os
    os.environ.pop('PFB_TEST_KEY', None)
    load_env(str(env))
    assert os.environ['PFB_TEST_KEY'] == 'abc' and 'PFB_EMPTY' not in os.environ


def test_premises_as_objects_are_unwrapped_and_rejected_claims_retried(family):
    instance = family.compile(family.spec.episode(0))
    flavor = flavor_by_name(instance.source, 'symbolic')
    registry = LLMAgent(instance, 'Registry', flavor, ScriptedClient([]), response_format=JsonActionFormat(),
                        capabilities='schema')
    reply = '{"derive":[{"s":"hasPart(unit, valve)","r":"R2","from":[{"s":"hasDirectPart(unit, valve)"}]}],"send":[]}'
    parsed = registry.format.parse(reply, registry.codec)
    assert parsed.clean and parsed.inferences[0].premises[0].predicate == 'hasDirectPart'
    claim = '{"derive":[{"s":"AtRisk(unit)","r":"R1","from":[]}],"send":[]}'
    analyst = LLMAgent(instance, 'Analyst', flavor, ScriptedClient([claim, claim, '{"derive":[],"send":[]}']),
                       response_format=JsonActionFormat(), capabilities='schema', skip_idle=True)
    view = instance.public_view('Analyst')
    for r in (1, 2, 3):  # the verifier never accepts AtRisk, so it is never held
        analyst.act(AgentContext(view=view, round=r, held=frozenset(), inbox=()))
    assert analyst.log.calls == 3 and analyst.log.skipped_idle == 0
