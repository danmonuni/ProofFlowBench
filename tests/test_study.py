"""The study harness on the release: design prompts, parsers, turn lists,
scores, the scheduled protocol, the arms, the diagnosis and the statistics."""
import json
import re

import pytest

from proofflow import dataset as D
from proofflow.bench.schedules import check_schedule
from proofflow.core.terms import atom
from proofflow.generation.families import FamilySpec
from proofflow.generation.shapes import CATALOGUE
from proofflow.runtime.engine import run_turns
from proofflow.runtime.simulated import PromptSolverClient
from proofflow.study.design import (DesignError, channels_to_turns, design_prompt, oracle_reply, parse_channels,
                                    parse_turns, read_design, replay_turns, schedule_to_turns, score_channels,
                                    score_turns, shown_agents, turn_channels, turns_to_schedule, visit_counts)
from proofflow.study.execute import (all_cases, case_split, compile_case, diagnose, execute, held_out, plan_for,
                                     presented)
from proofflow.study.run import JsonlCache, load_config, units
from proofflow.study.stats import clustered_rate, paired_contrast
from proofflow.flavor.generative import ScriptedClient

SOLVER = lambda agent, flavor: PromptSolverClient(flavor)


@pytest.fixture(scope='module')
def records():
    return D.by_id()


@pytest.fixture(scope='module')
def subset(records):
    return {d: [records[i] for i in ids] for d, ids in D.evaluation_subset().items()}


# -- the worked example: the two-agent dialogue ----------------------------------


def test_worked_example_turns_to_schedule():
    """A -> B, B -> A, A: visits (A,1) -> (B,1) -> (A,2) and (A,1) -> (A,2), as in the paper."""
    turns = (('A', ('B',)), ('B', ('A',)), ('A', ()))
    s = turns_to_schedule(turns, 'A')
    assert s.nodes == {'A#1', 'B#1', 'A#2'}
    assert s.edges == {('A#1', 'B#1'), ('B#1', 'A#2'), ('A#1', 'A#2')}
    assert turn_channels(turns) == {('A', 'B'), ('B', 'A')}
    assert visit_counts(turns) == {'A': 2, 'B': 1}
    short = (('A', ('B',)), ('B', ('A',)))
    assert visit_counts(short) == {'A': 1, 'B': 1}
    assert turns_to_schedule(short).edges == {('A#1', 'B#1')}   # B's reply reaches no later visit of A


def test_any_turn_list_is_a_valid_schedule(records):
    r = next(x for x in records.values() if x.dataset == 'cyclic-family')
    instance = compile_case(r.spec, 0)
    agents = list(r.spec.team.agents)
    turns = tuple((agents[i % len(agents)], (agents[(i + 1) % len(agents)],)) for i in range(7))
    assert check_schedule(instance, turns_to_schedule(turns))['valid']


# -- prompts ----------------------------------------------------------------------


@pytest.mark.parametrize('presentation', D.PRESENTATIONS)
def test_design_prompt_holds_the_input_and_never_the_target(subset, presentation):
    for dataset, rs in subset.items():
        r = rs[0]
        for level in r.levels:
            system, prompt = design_prompt(r, presentation, level)
            view = r.design_input(presentation, level)
            for a in view['agents']:
                assert a['name'] in prompt
                assert all(s in prompt for s in a['skills'])
            assert ('The cases that can occur' in prompt) == (level == 'case-space')
            assert ('The case:' in prompt) == (level == 'case')
            assert ('"turns"' in prompt) == r.cyclic and ('"channels"' in prompt) != r.cyclic
            assert not re.search(r'\b(agent|c|ev|rel|noise)_[0-9a-f]{10}', prompt)   # no generator ids
            assert ('Notation:' in prompt) == (presentation != 'discursive')


def test_levels_differ_only_by_the_case_space(subset):
    r = subset['acyclic-family'][0]
    _, skills = design_prompt(r, 'symbolic', 'skills')
    _, space = design_prompt(r, 'symbolic', 'case-space')
    assert skills.split('\n\nHow the team works')[0] in space
    with pytest.raises(ValueError):
        design_prompt(r, 'symbolic', 'case')


# -- parsing ------------------------------------------------------------------------


def test_parse_channels_maps_names_and_rejects_bad_replies():
    names = {'Lab': 'a1', 'Ward': 'a2'}
    assert parse_channels('ok: {"channels": [["Lab", "Ward"], ["Lab", "Ward"]]}', names) == {('a1', 'a2')}
    assert parse_channels('{"channels": [{"from": "Lab", "to": "Ward", "fact": "x"}]}', names) == {('a1', 'a2')}
    for bad in ('no json', '{"channels": {}}', '{"channels": [["Lab"]]}', '{"channels": [["Lab", "Lab"]]}',
                '{"channels": [["Lab", "Nobody"]]}'):
        with pytest.raises(DesignError):
            parse_channels(bad, names)


def test_parse_turns():
    names = {'Lab': 'a1', 'Ward': 'a2'}
    reply = '{"turns": [{"agent": "Lab", "send_to": ["Ward"]}, {"agent": "Ward", "send_to": "Lab"}, {"agent": "Lab"}]}'
    assert parse_turns(reply, names) == (('a1', ('a2',)), ('a2', ('a1',)), ('a1', ()))
    for bad in ('{"turns": [{"send_to": []}]}', '{"turns": [{"agent": "Lab", "send_to": ["Lab"]}]}',
                '{"turns": "Lab"}'):
        with pytest.raises(DesignError):
            parse_turns(bad, names)


@pytest.mark.parametrize('presentation', D.PRESENTATIONS)
def test_oracle_reply_round_trips_and_scores_as_correct(subset, presentation):
    for rs in subset.values():
        for r in rs[:3]:
            d = read_design(r, presentation, oracle_reply(r, presentation))
            assert d.parsed
            if r.cyclic:
                cases = [compile_case(r.spec, m) for m in all_cases(r)]
                s = score_turns(r, d.turns, cases)
                assert s['replays'] and s['visit_minimal'] and s['channel_exact'] and s['valid_schedule']
            else:
                s = score_channels(r, d.channels)
                assert s['exact'] and s['sufficient'] and not s['over_design']


def test_scores_of_wrong_designs(subset):
    r = next(x for x in subset['acyclic-instance'] if x.case_needed)
    full = frozenset((i, j) for i in r.spec.team.agents for j in r.spec.team.agents if i != j)
    s = score_channels(r, full)
    assert s['sufficient'] and not s['exact'] and s['extra'] == len(full) - len(r.channels)
    s = score_channels(r, r.description_graph)
    assert s['over_design'] and s['sufficient']
    one = frozenset(sorted(r.channels)[:-1])
    assert not score_channels(r, one)['sufficient'] and score_channels(r, one)['missing'] == 1
    c = subset['cyclic-family'][0]
    turns = schedule_to_turns(c.execution_graph)
    cases = [compile_case(c.spec, m) for m in all_cases(c)]
    assert not score_turns(c, turns[:-1], cases)['replays']
    doubled = turns + turns
    s = score_turns(c, doubled, cases)
    assert s['replays'] and not s['visit_minimal'] and s['channel_exact']


def test_certified_turns_replay_on_every_case_of_every_cyclic_unit(subset):
    for d in ('cyclic-family', 'cyclic-instance'):
        for r in subset[d]:
            turns = schedule_to_turns(r.execution_graph)
            assert all(replay_turns(compile_case(r.spec, m), turns) for m in all_cases(r)), r.id


def test_channels_to_turns():
    assert channels_to_turns({('b', 'a')}, ['a', 'b']) == (('b', ('a',)), ('a', ()))
    assert channels_to_turns({('a', 'b'), ('b', 'a')}, ['a', 'b']) is None


# -- execution ------------------------------------------------------------------------


def test_case_split_is_a_partition(records):
    r = next(x for x in records.values() if x.dataset == 'cyclic-family' and x.spec.size >= 32)
    split = case_split(r)
    masks = [m for part in split.values() for m in part]
    assert sorted(masks) == list(range(r.spec.size)) and all(split.values())
    assert held_out(r) == split['test'][:2]
    i = next(x for x in records.values() if x.kind == 'instance')
    assert held_out(i) == (i.raw['case']['mask'],)


@pytest.mark.parametrize('presentation', D.PRESENTATIONS)
def test_executed_case_is_the_case_the_orchestrator_reads(subset, presentation):
    """Renaming reorders optional facts, so the executed case is carried over by its facts."""
    from proofflow.generation.skins import renamed_mask
    shown = 'symbolic' if presentation == 'discursive' else presentation
    for d in ('acyclic-instance', 'cyclic-instance'):
        for r in subset[d]:
            p = presented(r, presentation)
            m = renamed_mask(r.spec, p.spec, r.raw['case']['mask'], p.predicates, p.individuals)
            facts = sorted(str(a) for a in p.spec.episode(m).abox)
            assert facts == sorted(r.view(shown)['case']), (r.id, presentation)


@pytest.mark.parametrize('presentation', D.PRESENTATIONS)
def test_presented_team_has_the_shown_names(subset, presentation):
    r = subset['cyclic-family'][1]
    p = presented(r, presentation)
    assert set(p.spec.team.agents) == set(shown_agents(r, presentation).values())
    view = r.view(presentation)
    assert p.spec.answering_agent == view['answering_agent']


@pytest.mark.parametrize('presentation', ('abstract', 'symbolic', 'discursive'))
def test_every_arm_solves_with_the_prompt_solver(subset, presentation):
    for dataset, rs in subset.items():
        r = rs[1]
        design = read_design(r, presentation, oracle_reply(r, presentation))
        arms = ('designed', 'certified', 'full', 'single') if dataset == 'acyclic-family' else ('designed', 'certified')
        for arm in arms:
            row = execute(r, presentation, arm, held_out(r)[0], plan_for(r, arm, design), SOLVER)
            assert row['solved'], (r.id, arm, row['diagnosis'])
            if arm in ('designed', 'certified'):
                assert row['protocol'] == 'scheduled' and row['calls'] == row['steps']


def test_cyclic_channel_design_runs_under_rounds_and_is_flagged(subset):
    r = subset['acyclic-family'][2]
    agents = list(r.spec.team.agents)
    cyclic = frozenset(r.channels | {(j, i) for i, j in r.channels})
    from proofflow.study.design import Design
    plan = plan_for(r, 'designed', Design(channels=cyclic))
    assert plan.protocol == 'rounds' and plan.flag
    assert plan_for(r, 'designed', Design(error='x')) is None
    assert plan_for(r, 'certified').protocol == 'scheduled'
    assert len(plan_for(r, 'certified').turns) == len(agents)


def test_scheduled_protocol_and_the_turn_label(subset):
    """Dropping the last turn of the answering agent leaves its premise arriving after its last turn."""
    r = next(x for x in subset['cyclic-family'] if x.agents >= 3)
    instance = compile_case(r.spec, held_out(r)[0])
    turns = schedule_to_turns(r.execution_graph)
    from proofflow.bench.family import direct_team
    from proofflow.serialization.views import trace_document

    def symbolic(turn_list):
        team = direct_team(instance, turn_channels(turn_list))
        return trace_document(run_turns(instance, team, turn_list))
    assert symbolic(turns)['solved']
    answerer = instance.answering_agent
    last = max(t for t, (a, _) in enumerate(turns) if a == answerer)
    cut = turns[:last]
    doc = symbolic(cut)
    assert not doc['solved']
    assert diagnose(instance, doc, cut)['label'] == 'turn'
    # Removing every channel makes it a communication failure.
    silent = tuple((a, ()) for a, _ in turns)
    assert diagnose(instance, symbolic(silent), silent)['label'] == 'communication'


def test_an_agent_that_never_derives_is_an_inference_failure(subset):
    r = subset['acyclic-instance'][1]
    lazy = lambda agent, flavor: PromptSolverClient(flavor, omission=1.0)
    row = execute(r, 'symbolic', 'certified', held_out(r)[0], plan_for(r, 'certified'), lazy)
    assert not row['solved'] and row['diagnosis']['label'] == 'inference'


def test_run_turns_rejects_unknown_agents(subset):
    r = subset['cyclic-family'][0]
    instance = compile_case(r.spec, 0)
    from proofflow.bench.family import direct_team
    with pytest.raises(ValueError):
        run_turns(instance, direct_team(instance, frozenset()), [('nobody', ())])


def test_design_parse_failure_counts_as_design_failure(subset):
    from proofflow.study.run import CheckCondition, DesignCondition, run_design, run_design_check
    config = load_config('configs/study/proofflowbench-study.toml')
    one = {d: rs[:1] for d, rs in subset.items()}
    designer = lambda record, presentation, system, prompt: ('I cannot do that', None)
    c = DesignCondition('x', 'on', 'symbolic', 1)
    designs = run_design(c, one, designer)
    assert len(designs) == 6 and all(not d['score']['parsed'] for d in designs)
    rows = run_design_check(config, CheckCondition(c, 'solver', 'off', 1), designs, one, SOLVER)
    assert rows and all(r['diagnosis']['label'] == 'design' and not r['solved'] and not r['solvable'] for r in rows)


def test_identical_designs_are_executed_once(subset):
    from proofflow.study.run import CheckCondition, DesignCondition, _oracle, run_design, run_design_check
    config = load_config('configs/study/proofflowbench-study.toml')
    one = {d: (rs[:1] if d == 'acyclic-family' else []) for d, rs in subset.items()}
    c = DesignCondition('oracle', 'on', 'symbolic', 1)
    rows = run_design_check(config, CheckCondition(c, 'solver', 'off', 1), run_design(c, one, _oracle), one, SOLVER)
    assert sum(r['executed'] for r in rows) == 2 and sum('reused_from' in r for r in rows) == 2
    assert all(r['solved'] and r['solvable'] and r['design_correct'] for r in rows)


# -- graphs: the certified structure and its perturbations ---------------------------


def test_graphs_are_fixed_and_their_ground_truth_is_what_the_solver_finds(subset):
    """On every graph of a few units per dataset, the prompt-only solver (which derives
    exactly what its prompt allows) succeeds if and only if symbolic agents can."""
    from proofflow.study.graphs import graph_plan, graphs_of, solvable
    from proofflow.study.run import applies
    config = load_config('configs/study/proofflowbench-study.toml')
    seen = set()
    for rs in subset.values():
        for r in rs[:3]:
            for g in graphs_of(r):
                if not applies(config, r, g):
                    continue
                plan = graph_plan(r, g)
                assert plan == graph_plan(r, g)                       # deterministic
                m = held_out(r)[0]
                truth = solvable(r, g, plan, m)
                assert truth == (g in ('certified', 'spurious', 'description', 'full', 'single', 'revisit', 'certified-rounds')
                                 or (truth and g in ('swap', 'drop-send'))), (r.id, g)
                row = execute(r, 'symbolic', g, m, plan, SOLVER)
                assert row['solved'] == truth, (r.id, g, row['diagnosis'])
                assert not row['unsupported_goal']
                seen.add(g)
    assert {'cut1', 'reverse', 'spurious', 'drop-turn', 'one-pass', 'revisit'} <= seen


def test_perturbations_change_what_they_say(subset):
    from proofflow.study.graphs import graph_plan
    from proofflow.study.design import turn_channels
    r = next(x for x in subset['acyclic-instance'] if x.case_needed and len(x.channels) >= 2)
    def ch(g):
        plan = graph_plan(r, g)
        return turn_channels(plan.turns) if plan.turns is not None else plan.channels
    assert ch('certified') == r.channels
    assert len(r.channels - ch('cut1')) == 1 and ch('cut1') < r.channels
    assert len(r.channels - ch('cut2')) == 2
    assert ch('description') == r.description_graph
    extra = ch('spurious') - r.channels
    assert len(extra) == 1 and not extra & r.description_graph
    c = subset['cyclic-family'][0]
    t = graph_plan(c, 'certified').turns
    assert len(graph_plan(c, 'drop-turn').turns) == len(t) - 1
    assert len(graph_plan(c, 'revisit').turns) == len(t) + 1
    one = graph_plan(c, 'one-pass').turns
    assert len({a for a, _ in one}) == len(one) and turn_channels(one) == turn_channels(t)


# -- cache and statistics ----------------------------------------------------------


def test_jsonl_cache_replays_and_separates_draws(tmp_path):
    inner = ScriptedClient(['one', 'two', 'three'])
    c = JsonlCache(inner, tmp_path / 'c.jsonl')
    assert c.complete('p', 's', 10) == 'one' and c.complete('p', 's', 10) == 'one'
    again = JsonlCache(ScriptedClient([]), tmp_path / 'c.jsonl')
    assert again.complete('p', 's', 10) == 'one'
    draw = JsonlCache(inner, tmp_path / 'c.jsonl', sample_id=1)
    assert draw.complete('p', 's', 10) == 'two'


def test_clustered_rate_and_paired_contrast():
    rows = [{'record': r, 'x': x} for r, xs in (('a', (1, 1)), ('b', (0, 0)), ('c', (1, 0))) for x in xs]
    out = clustered_rate(rows, lambda r: r['x'])
    assert out['rate'] == pytest.approx(.5) and out['clusters'] == 3 and 0 <= out['low'] <= .5 <= out['high'] <= 1
    pairs = [{'record': r, 'side': s, 'x': x} for r, s, x in (('a', 'a', 1), ('a', 'b', 0), ('b', 'a', 1),
                                                               ('b', 'b', 1), ('c', 'a', 1))]
    c = paired_contrast(pairs, lambda r: r['x'], lambda r: r['side'], lambda r: r['record'])
    assert c['difference'] == pytest.approx(.5) and c['pairs'] == 2 and c['unpaired'] == 1


def test_config_units_and_blocks():
    from proofflow.study.run import block_conditions, study_conditions
    config = load_config('configs/study/proofflowbench-study.toml')
    u = units(config)
    assert {d: len(v) for d, v in u.items()} == {d: 120 for d in D.DATASETS}
    small = units(config, 24)
    assert all([r.id for r in small[d]] == [r.id for r in u[d][:24]] for d in D.DATASETS)   # nested
    d1 = block_conditions(config, 'D1')
    assert len(d1) == 3 and all(c.reasoning == 'on' and c.presentation == 'symbolic' for c in d1)
    n = {c.planner: c.units for c in d1}
    from proofflow.study.run import tier_units
    assert n['deepseek'] == tier_units(config, 'nemotron') == 120 and tier_units(config, 'qwen-max') == 24
    blocks = study_conditions(config)
    assert len(blocks['D2']) == 4                       # deepseek's symbolic is D1's; best unknown
    with_best = study_conditions(config, best='qwen')    # its symbolic design is D1's (120 units, a superset)
    assert len(with_best['D2']) == 8 and all(c.units == 24 for c in with_best['D2'] if c.planner == 'qwen')
    assert [c.reasoning for c in blocks['D3']] == ['off'] and [c.draw for c in blocks['D4']] == [1]
    assert len(blocks['E1']) == 14 and all(c.presentation == 'symbolic' and c.reasoning == 'off' for c in blocks['E1'])
    assert {c.presentation for c in blocks['E2']} == {'abstract', 'discursive'}
    assert all(c.graph == 'certified' for c in blocks['E2'] + blocks['E3'])
    assert [c.reasoning for c in blocks['E3']] == ['on'] and len(blocks['E4']) == 1
    assert {(c.executor, c.graph) for c in blocks['E5']} == {(e, g) for e in ('qwen', 'gemma') for g in ('certified', 'single')}
    pilot = study_conditions(config, best=None, cap=2)
    assert all(getattr(c, 'units', 2) <= 2 for cs in pilot.values() for c in cs)


def test_check_models_against_a_listing():
    from proofflow.study.run import check_models
    config = load_config('configs/study/proofflowbench-study.toml')
    listing = [{'id': m['id'], 'canonical_slug': m['canonical'], 'supported_parameters': ['reasoning'],
                'pricing': {'prompt': str(m['prices'][0] / 1e6), 'completion': str(m['prices'][1] / 1e6)}}
               for m in config['models']]
    listing += [{'id': m['free_id'], 'canonical_slug': m['canonical'], 'supported_parameters': ['reasoning'],
                 'pricing': {'prompt': '0', 'completion': '0'}} for m in config['models'] if m.get('free_id')]
    assert all(r['ok'] for r in check_models(config, listing).values())
    listing[0]['canonical_slug'] = 'moved-on'
    listing[1]['supported_parameters'] = []
    out = check_models(config, listing[:2])
    assert not out['deepseek']['ok'] and not out['qwen']['ok'] and not out['gemma']['listed']


def test_part_report_flags_truncation_and_a_broken_reasoning_switch():
    from proofflow.study.run import part_report
    config = load_config('configs/study/proofflowbench-study.toml')
    designs = [{'condition': 'design-qwen-off-symbolic', 'model': 'qwen', 'reasoning': 'off',
                'usage': {'stop_reason': 'max_tokens', 'output_tokens': 1000}, 'score': {'parsed': False}},
               {'condition': 'design-qwen-on-symbolic', 'model': 'qwen', 'reasoning': 'on',
                'usage': {'stop_reason': 'stop', 'reasoning_tokens': 500, 'output_tokens': 700},
                'score': {'parsed': True}}]
    executions = [{'condition': 'exec-qwen-off-symbolic-certified', 'model': 'qwen', 'reasoning': 'off',
                   'executed': True, 'calls': 10, 'truncated': 2, 'unparsed_replies': 1,
                   'tokens': {'input': 5000, 'output': 1200, 'reasoning': 300}}]
    r = part_report(config, designs, executions)
    assert any(f.startswith('D3: exec-qwen-off-symbolic-certified') for f in r['flags'])
    assert any(f.startswith('D3: design-qwen-off-symbolic') for f in r['flags'])
    assert any('reasoning tokens with reasoning off' in f for f in r['flags'])
    assert r['measured_tokens_per_call']['design-qwen-on'] == 700
    assert r['measured_tokens_per_call']['agent-qwen-off'] == 120


def test_best_planner_is_read_on_the_shared_units():
    from proofflow.study.run import best_planner, block_conditions
    config = load_config('configs/study/proofflowbench-study.toml')
    config['blocks']['D1']['planners'] = config['blocks']['D1']['planners'] + ['nemotron']   # a free planner
    shared = [r.id for rs in units(config, 24).values() for r in rs]
    rows = []
    for c in block_conditions(config, 'D1'):
        good = c.planner == 'gemma'
        rows += [{'condition': c.name, 'record': i, 'score': {'exact': good}} for i in shared]
    rows.append({'condition': 'design-deepseek-on-symbolic', 'record': 'not-shared', 'score': {'exact': True}})
    assert best_planner(config, rows)['best'] == 'gemma'
    with pytest.raises(ValueError):
        best_planner(config, rows[:10])
    no_free = [r for r in rows if not r['condition'].startswith('design-nemotron')]
    out = best_planner(config, no_free)
    assert out['best'] == 'gemma' and out['left_out'] == ['nemotron']


def test_threads_give_the_same_rows_and_share_one_budget(subset, tmp_path):
    from proofflow.flavor.generative import BudgetExceeded
    from proofflow.study.run import (Budgeted, DesignCondition, JsonlCache, SharedBudget, _oracle, pmap,
                                     run_design)
    one = {d: rs[:3] for d, rs in subset.items()}
    c = DesignCondition('oracle', 'on', 'symbolic', 3)
    assert run_design(c, one, _oracle) == run_design(c, one, _oracle, workers=4)
    assert pmap(lambda x: x * x, list(range(20)), 5) == [x * x for x in range(20)]
    cache = JsonlCache(ScriptedClient(['a'] * 50), tmp_path / 'c.jsonl')
    budget = SharedBudget(1.0)

    class Priced(ScriptedClient):
        def complete(self, prompt, system='', max_tokens=2048):
            self.last_usage = {'cost_usd': 0.3}
            return 'x'
    make = lambda: Budgeted(cache.view(Priced([])), budget, (0, 0))
    with pytest.raises(BudgetExceeded):
        pmap(lambda i: make().complete('p{}'.format(i)), list(range(10)), 2)
    assert 1.0 <= budget.spent_usd < 2.0
    again = Budgeted(cache.view(Priced([])), SharedBudget(0.5), (0, 0))
    assert again.complete('p0') == 'x' and again.budget.spent_usd == 0      # replayed from the cache


def test_free_first_falls_back_to_the_paid_endpoint():
    from proofflow.study.run import FreeFirst

    class Refusing(ScriptedClient):
        def complete(self, prompt, system='', max_tokens=2048):
            raise RuntimeError('HTTP 429 from openrouter: rate limited')
    free, paid = ScriptedClient(['free one']), ScriptedClient(['paid one', 'paid two'])
    c = FreeFirst(free, paid)
    assert c.complete('p') == 'free one' and c.switched is None
    c = FreeFirst(Refusing([]), paid)
    assert c.complete('p') == 'paid one' and c.switched and c.complete('q') == 'paid two'


def test_a_provider_error_is_kept_in_its_row_and_repaired_from_the_cache(subset, tmp_path):
    from proofflow.study.run import DesignCondition, JsonlCache, run_design
    one = {d: rs[:1] for d, rs in subset.items()}
    c = DesignCondition('x', 'on', 'symbolic', 1)
    calls = []

    class Flaky(ScriptedClient):
        def complete(self, prompt, system='', max_tokens=2048):
            calls.append(prompt)
            if len(calls) == 2:
                raise RuntimeError('HTTP 504: timeout')
            return '{"channels": []}'
    cache = JsonlCache(Flaky([]), tmp_path / 'c.jsonl')

    def designer(r, p, system, prompt):
        return cache.complete(prompt, system=system), cache.last_usage
    rows = run_design(c, one, designer)
    assert sum(bool(r['api_error']) for r in rows) == 1 and len(rows) == 6
    again = run_design(c, one, designer)                 # a rerun: five replayed, one sent again
    assert not any(r['api_error'] for r in again) and len(calls) == 7


def test_a_reply_that_reasoned_with_reasoning_off_is_kept_but_never_replayed(tmp_path):
    from proofflow.study.run import JsonlCache

    class Provider(ScriptedClient):
        def __init__(self):
            super().__init__([])
            self.extra = {'reasoning': {'enabled': False}}
            self.n = 0

        def complete(self, prompt, system='', max_tokens=2048):
            self.n += 1
            self.last_usage = {'reasoning_tokens': 900 if self.n == 1 else 0, 'provider': 'X' if self.n == 1 else 'Y'}
            return '' if self.n == 1 else 'ok'
    inner = Provider()
    c = JsonlCache(inner, tmp_path / 'c.jsonl')
    assert c.complete('p') == 'ok' and inner.n == 2
    lines = (tmp_path / 'c.jsonl').read_text().splitlines()
    assert len(lines) == 2 and 'invalid' in json.loads(lines[0])
    again = JsonlCache(Provider(), tmp_path / 'c.jsonl')
    assert again.invalid == 1 and again.complete('p') == 'ok'      # the valid reply replays


def test_routing_is_sent_but_not_part_of_the_request_identity():
    from proofflow.flavor.generative import OpenAICompatibleClient, request_envelope
    a = OpenAICompatibleClient('m', 'https://openrouter.ai/api/v1', extra={'provider': {'ignore': ['A']}})
    b = OpenAICompatibleClient('m', 'https://openrouter.ai/api/v1', extra={'provider': {'ignore': ['A']}},
                               routing={'provider': {'ignore': ['B']}})
    assert request_envelope(a) == request_envelope(b)
    assert b.request('p', '', 10)['provider']['ignore'] == ['A', 'B']


def test_d2_adds_the_runner_up_when_the_best_planner_is_the_default():
    from proofflow.study.run import second_planner
    config = load_config('configs/study/proofflowbench-study.toml')
    assert second_planner(config, {'best': 'qwen', 'runner_up': 'deepseek'}) == 'qwen'
    assert second_planner(config, {'best': 'deepseek', 'runner_up': 'gemma'}) == 'gemma'


def test_a_part_does_not_rerun_a_condition_that_belongs_to_an_earlier_block():
    from proofflow.study.run import study_conditions
    config = load_config('configs/study/proofflowbench-study.toml')
    only_d2 = study_conditions(config, ['D2'], best='qwen')['D2']
    assert 'design-deepseek-on-symbolic' not in {c.name for c in only_d2}
    assert 'design-qwen-on-symbolic' not in {c.name for c in only_d2}


def test_interventions_change_only_the_prompts(subset):
    from proofflow.study.graphs import graph_plan
    r = subset['acyclic-instance'][1]
    assert graph_plan(r, 'certified+facts+chain') == graph_plan(r, 'certified')
    prompts = []

    class Grab(ScriptedClient):
        def complete(self, prompt, system='', max_tokens=2048):
            prompts.append(prompt)
            return '{"derive":[],"send":[]}'
    execute(r, 'symbolic', 'certified+facts+needs+chain', held_out(r)[0], graph_plan(r, 'certified'),
            lambda a, f: Grab([]))
    assert any('Plan: send' in p for p in prompts) and all('Colleagues use' in p for p in prompts)
    assert all('again and again' in p for p in prompts)
    for g in ('certified+facts', 'certified+needs', 'certified+chain'):
        row = execute(r, 'symbolic', g, held_out(r)[0], graph_plan(r, g), SOLVER)
        assert row['solved']
