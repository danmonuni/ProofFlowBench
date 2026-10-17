"""Regression tests for the schedule API.

A schedule is one object with explicit nodes, edges and acceptance; local
visits survive unrolling; per-agent visits are 1..k in order; replay rejects
every structurally invalid schedule.
"""
from __future__ import annotations

import random

import pytest

from proofflow.bench.execution import execution_graph
from proofflow.bench.family import FamilySession, direct_team, split_episodes
from proofflow.bench.schedules import (Schedule, as_schedule, check_schedule, replay_schedule,
                                       trace_unrolled_schedule, unroll_trace)
from proofflow.bench.tracks import InformationAccess
from proofflow.core.terms import atom
from proofflow.generation.families import certify, family_from_shape
from proofflow.generation.shapes import CATALOGUE
from proofflow.logics.el import Name, Subsumption
from proofflow.logics.operational_el import TeamSpec, compile_episode
from proofflow.runtime.engine import run
from proofflow.serialization.views import trace_document

UNROLL = InformationAccess(transcripts=True, structured_claims=True, interventions=True, rewards=True,
                           exploration_rollouts=True, proof_references=True, prompts=True)


@pytest.fixture(scope='module')
def local():
    """One agent, initial P(c), owned rule P -> Q."""
    team = TeamSpec(('A',), (Subsumption('s', Name('P'), Name('Q')),), {'s': 'A'}, {'P': 'A'})
    instance = compile_episode(team, [atom('P', 'c')], atom('Q', 'c'), 'A')
    trace = trace_document(run(instance, direct_team(instance, frozenset())))
    return instance, trace


def test_local_only_learned_schedule_keeps_its_visit_and_replays(local):
    instance, trace = local
    reference = execution_graph(instance)
    learned = unroll_trace(trace, 'A', 'Q(c)')
    assert isinstance(learned, Schedule)
    assert learned.nodes == frozenset({'A#1'}) and learned.edges == frozenset()
    assert learned.acceptance == 'A#1'
    # Same content as the reference document.
    doc = reference.to_document()
    assert learned.to_document()['nodes'] == doc['nodes'] and learned.to_document()['edges'] == doc['edges']
    assert learned.to_document()['acceptance'] == doc['acceptance']
    assert as_schedule(reference) == learned == Schedule.from_document(learned.to_document())
    assert check_schedule(instance, learned)['valid']
    assert replay_schedule(instance, learned)
    assert replay_schedule(instance, reference) and replay_schedule(instance, doc)
    # A plain empty edge set has no visits: nothing is executed.
    assert not replay_schedule(instance, frozenset())


def test_reversed_per_agent_order_is_rejected_by_check_and_replay(local):
    instance, _ = local
    reversed_visits = {('A#2', 'A#1')}
    assert check_schedule(instance, reversed_visits)['visit_order'] is False
    assert not check_schedule(instance, reversed_visits)['valid']
    assert replay_schedule(instance, reversed_visits) is False
    explicit = Schedule(frozenset({'A#1', 'A#2'}), frozenset(reversed_visits), 'A#2')
    assert replay_schedule(instance, explicit) is False


def test_visit_gap_is_rejected(local):
    instance, _ = local
    gap = {('A#1', 'A#3')}
    assert check_schedule(instance, gap)['visit_order'] is False
    assert replay_schedule(instance, gap) is False
    # A node set with a gap but no edges is rejected as well.
    assert not replay_schedule(instance, Schedule(frozenset({'A#1', 'A#3'}), frozenset(), 'A#1'))
    # Consecutive visits not ordered by the edges are rejected.
    assert not check_schedule(instance, Schedule(frozenset({'A#1', 'A#2'}), frozenset(), 'A#2'))['visit_order']


def test_structural_errors_are_rejected(local):
    instance, _ = local
    # Edge to an undeclared node; acceptance not a visit of the answering agent; bad label.
    assert not replay_schedule(instance, Schedule(frozenset({'A#1'}), frozenset({('A#1', 'A#2')}), 'A#1'))
    assert not replay_schedule(instance, Schedule(frozenset({'A#1'}), frozenset(), 'A#2'))
    assert not replay_schedule(instance, Schedule(frozenset({'A#1', 'B#1'}), frozenset(), 'B#1'))
    assert not check_schedule(instance, {('A', 'A#1')})['valid_syntax']


def test_initially_solved_query_is_the_empty_schedule():
    team = TeamSpec(('A', 'B'), (Subsumption('s', Name('P'), Name('Q')),), {'s': 'B'}, {'P': 'A', 'Q': 'A'})
    instance = compile_episode(team, [atom('Q', 'c')], atom('Q', 'c'), 'A')
    reference = execution_graph(instance)
    assert reference.solved_at_start
    trace = trace_document(run(instance, direct_team(instance, frozenset())))
    learned = unroll_trace(trace, 'A', 'Q(c)')
    assert learned == Schedule(frozenset(), frozenset(), None) and learned.solved_at_start
    assert learned.to_document()['acceptance'] == reference.to_document()['acceptance']
    assert check_schedule(instance, learned)['valid']
    assert replay_schedule(instance, learned) and replay_schedule(instance, reference)


@pytest.fixture(scope='module')
def revisit_family():
    spec = family_from_shape(CATALOGUE['chain'](random.Random(0)), 0, optional_facts=2, revisit=True)
    family = certify(spec, allow_revisits=True)
    assert not family.certificate.single_pass
    return family


def test_valid_nonlocal_revisit_schedule_replays(revisit_family):
    family = revisit_family
    split = split_episodes(family.episodes(), seed=0)
    tests = [family.compile(e) for e in split.groups['test']]
    for instance in tests:
        reference = execution_graph(instance)
        assert max(reference.visits.values()) >= 2
        assert check_schedule(instance, reference)['valid']
        assert check_schedule(instance, reference)['covers_transmissions']
        assert replay_schedule(instance, reference)
    session = FamilySession(family, split, UNROLL, exploration_budget=5)
    learned, used = trace_unrolled_schedule(session, family.certificate.channels)
    assert isinstance(learned, Schedule) and used >= 1
    assert any(int(x.rpartition('#')[2]) >= 2 for x in learned.nodes)
    assert learned.acceptance is not None and learned.acceptance in learned.nodes
    for instance in tests:
        assert check_schedule(instance, learned)['valid']
        assert replay_schedule(instance, learned)
    # Reversing one agent's consecutive-visit edge breaks it.
    a, b = next((u, v) for u, v in sorted(learned.edges) if u.rpartition('#')[0] == v.rpartition('#')[0])
    broken = Schedule(learned.nodes, (learned.edges - {(a, b)}) | {(b, a)}, learned.acceptance)
    assert not check_schedule(tests[0], broken)['visit_order'] and not replay_schedule(tests[0], broken)


def test_execution_graph_meets_the_path_lower_bound_on_cyclic_families():
    """X* fires every step at the least visit any valid grouping allows."""
    import random
    from proofflow.bench.execution import execution_graph, visit_lower_bound
    from proofflow.generation.families import FamilyViolation, certify, family_from_shape
    from proofflow.generation.shapes import CATALOGUE
    checked = 0
    for name in ('fork', 'shared', 'chain', 'conj2'):
        if name not in CATALOGUE:
            continue
        for seed in range(3):
            spec = family_from_shape(CATALOGUE[name](random.Random(seed)), seed, optional_facts=2,
                                     alternatives=2, revisit=True)
            try:
                family = certify(spec, allow_revisits=True)
            except FamilyViolation:
                continue
            for episode in family.episodes()[:8]:
                instance = family.compile(episode)
                x = execution_graph(instance)  # raises if the bound is not met
                bound = visit_lower_bound(instance)
                assert max(bound.values()) == max(x.visits.values())
                checked += 1
    assert checked > 0


def _crossed_chains():
    from proofflow.core.terms import atom
    from proofflow.logics.el import And, Name, Subsumption
    from proofflow.logics.operational_el import TeamSpec, compile_episode
    rules = (Subsumption('ap', Name('L'), Name('P')), Subsumption('br', Name('P'), Name('R')),
             Subsumption('bu', Name('M'), Name('U')), Subsumption('av', Name('U'), Name('V')),
             Subsumption('cq', And((Name('R'), Name('V'))), Name('Q')))
    team = TeamSpec(('A', 'B', 'C'), rules, {'ap': 'A', 'br': 'B', 'bu': 'B', 'av': 'A', 'cq': 'C'},
                    {'L': 'A', 'M': 'B'})
    return compile_episode(team, [atom('L', 'c'), atom('M', 'c')], atom('Q', 'c'), 'C')


def test_crossed_chains_lie_outside_the_schedule_certified_track():
    """Every step has lower bound 1, but A and B cannot both act once: two incomparable
    optimal schedules exist, so the instance is refused with a domain error (channels stay certified)."""
    import pytest
    from proofflow.bench.execution import ScheduleDomainError, execution_graph, visit_lower_bound
    from proofflow.bench.schedules import Schedule, replay_schedule
    instance = _crossed_chains()
    assert instance.unique_producer_report().holds
    assert set(visit_lower_bound(instance).values()) == {1}
    assert instance.requirements().exact().channels >= {('A', 'B'), ('B', 'A')}
    for nodes, edges in [({'A#1', 'A#2', 'B#1', 'C#1'},
                          {('A#1', 'B#1'), ('B#1', 'A#2'), ('A#1', 'A#2'), ('B#1', 'C#1'), ('A#2', 'C#1')}),
                         ({'A#1', 'B#1', 'B#2', 'C#1'},
                          {('B#1', 'A#1'), ('A#1', 'B#2'), ('B#1', 'B#2'), ('A#1', 'C#1'), ('B#2', 'C#1')})]:
        assert replay_schedule(instance, Schedule(frozenset(nodes), frozenset(edges), 'C#1', 'C'))
    with pytest.raises(ScheduleDomainError):
        execution_graph(instance)


def test_query_initially_at_another_agent_needs_a_send_and_an_acceptance():
    from proofflow.bench.execution import execution_graph
    from proofflow.bench.schedules import replay_schedule
    from proofflow.core.terms import atom
    from proofflow.logics.operational_el import TeamSpec, compile_episode
    remote = compile_episode(TeamSpec(('A', 'B'), (), {}, {'Q': 'A'}), [atom('Q', 'c')], atom('Q', 'c'), 'B')
    x = execution_graph(remote)
    assert not x.solved_at_start and x.acceptance == ('B', 1)
    assert x.edges == frozenset({(('A', 1), ('B', 1))})
    assert replay_schedule(remote, x)
    local = compile_episode(TeamSpec(('A', 'B'), (), {}, {'Q': 'B'}), [atom('Q', 'c')], atom('Q', 'c'), 'B')
    assert execution_graph(local).solved_at_start
