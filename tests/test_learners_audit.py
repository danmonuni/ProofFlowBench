"""Regression tests for the learners: REINFORCE estimator, group testing, matched noise."""
import math
import random

import pytest
from proofflow.bench.family import FamilySession, split_episodes
from proofflow.bench.learners import (active_pruning_budgeted, block_pruning, edge_reinforce,
                                      full_graph, matched_noisy_team, random_intervention,
                                      reinforce_gradient)
from proofflow.bench.tracks import InformationAccess
from proofflow.generation.el_catalogue import recall
from proofflow.generation.families import certify

ALL = InformationAccess(transcripts=True, structured_claims=True, interventions=True,
                        rewards=True, exploration_rollouts=True)


@pytest.fixture(scope='module')
def family():
    return certify(recall())


def session(family, budget=500, factory=None):
    kwargs = {'team_factory': factory, 'policy_name': 'noisy'} if factory else {}
    return FamilySession(family, split_episodes(family.episodes(), seed=0), ALL, budget, **kwargs)


def test_reinforce_gradient_matches_analytic_expectation():
    """Deterministic invariant setting: R(G) = 1[S <= G] - (lam/m)|G|, so
    E[R] = prod_{e in S} p_e - (lam/m) sum_e p_e and
    dE[R]/dlogit_e = p_e (1 - p_e) ([e in S] prod_{S - e} p - lam/m)."""
    edges = [('a', 'b'), ('b', 'a'), ('a', 'c'), ('c', 'a'), ('b', 'c'), ('c', 'b')]
    required = {('a', 'b'), ('b', 'c')}
    probs = dict(zip(edges, (.7, .4, .5, .6, .55, .3)))
    lam, m, batch, rounds = 1.0, len(edges), 4, 40000
    rng = random.Random(1)
    reward = lambda g: float(required <= g) - lam * len(g) / m
    total = {e: 0.0 for e in edges}
    for _ in range(rounds):
        samples = [frozenset(e for e in edges if rng.random() < probs[e]) for _ in range(batch)]
        grad = reinforce_gradient(samples, [reward(g) for g in samples], probs)
        for e in edges:
            total[e] += grad[e] / rounds
    for e in edges:
        others = math.prod(probs[f] for f in required if f != e)
        expected = probs[e] * (1 - probs[e]) * ((others if e in required else 0.0) - lam / m)
        assert total[e] == pytest.approx(expected, abs=6e-3), e


def test_leave_one_out_needs_no_scaling_but_self_inclusive_mean_shrinks():
    # Two samples: leave-one-out advantage is r_i - r_j; the self-inclusive mean halves it.
    g = reinforce_gradient([frozenset({'x'}), frozenset()], [1.0, 0.0], {'x': .5})
    assert g['x'] == pytest.approx(((1 - 0) * .5 + (0 - 1) * -.5) / 2)


def test_edge_reinforce_estimators(family):
    for estimator in ('loo', 'legacy'):
        s = session(family, budget=64)
        edges = edge_reinforce(s, budget=64, estimator=estimator, seed=0)
        assert edges <= full_graph(s.agents) and s.exploration_used == 64
    with pytest.raises(ValueError):
        edge_reinforce(session(family, 8), budget=8, estimator='nope')


def test_block_pruning_is_exact_within_the_group_testing_bound(family):
    a, b = session(family), session(family)
    assert active_pruning_budgeted(a) == family.certificate.channels
    assert block_pruning(b) == family.certificate.channels
    m, r = len(full_graph(b.agents)), len(family.certificate.channels)
    assert a.exploration_used == m + 1
    # Full-graph check, the all-deleted block, and at most 2 tests per level per required channel.
    assert b.exploration_used <= 2 + 2 * r * math.ceil(math.log2(m))


def test_block_pruning_out_of_budget_stays_sufficient(family):
    s = session(family)
    edges = block_pruning(s, budget=3)
    assert s.exploration_used == 3 and family.certificate.channels <= edges


def test_random_intervention_keeps_required_channels(family):
    s = session(family)
    edges = random_intervention(s, budget=20, seed=3)
    assert family.certificate.channels <= edges and s.exploration_used == 20


def test_matched_noise_masks_do_not_depend_on_exploration(family):
    split = split_episodes(family.episodes(), seed=0)
    train, test = split.groups['train'][0], split.groups['test'][0]
    test_ids = [e.episode_id for e in split.groups['test']]
    full = full_graph(family.spec.team.agents)
    masks = []
    for explorations in (0, 5):
        build = matched_noisy_team(.3, seed=7, family_id='f', test_ids=test_ids)
        for _ in range(explorations):
            build(family.compile(train), full)
        team = build(family.compile(test), full)
        masks.append({a: tuple(s.step_id for s in agent.steps) for a, agent in team.items()})
    assert masks[0] == masks[1]
    # Repeated training executions of one episode draw fresh masks.
    build = matched_noisy_team(.3, seed=7, family_id='f', test_ids=test_ids)
    draws = {tuple(sorted((a, len(x.steps)) for a, x in build(family.compile(train), full).items()))
             for _ in range(12)}
    assert len(draws) > 1


def test_trace_unrolled_schedule_replays_and_cyclic_schedules_do_not(family):
    from proofflow.bench.schedules import check_schedule, replay_schedule, trace_unrolled_schedule
    access = InformationAccess(transcripts=True, structured_claims=True, interventions=True, rewards=True,
                               exploration_rollouts=True, proof_references=True, prompts=True)
    split = split_episodes(family.episodes(), seed=0)
    s = FamilySession(family, split, access, 5)
    schedule, used = trace_unrolled_schedule(s, family.certificate.channels)
    assert schedule and used >= 1
    tests = [family.compile(e) for e in split.groups['test']]
    assert all(replay_schedule(i, schedule) for i in tests)
    assert all(check_schedule(i, schedule)['covers_transmissions'] for i in tests)
    agents = family.spec.team.agents
    cyclic = {(f'{agents[0]}#1', f'{agents[1]}#1'), (f'{agents[1]}#1', f'{agents[0]}#1')}
    assert not replay_schedule(tests[0], cyclic) and not check_schedule(tests[0], cyclic)['acyclic']
    assert not replay_schedule(tests[0], frozenset())  # No visits: the query is never derived.
    with pytest.raises(PermissionError):
        trace_unrolled_schedule(session(family), family.certificate.channels)
