"""Family learners: budgets, access declarations, and the unreliable executor."""
import pytest
from proofflow.bench.family import FamilySession, split_episodes
from proofflow.bench.learners import (active_pruning_budgeted, edge_scores, full_graph,
                                      guided_pruning, noisy_team, temporal_graph, traffic_graph)
from proofflow.bench.tracks import InformationAccess
from proofflow.generation.el_catalogue import recall
from proofflow.generation.families import certify

ALL = InformationAccess(transcripts=True, structured_claims=True, interventions=True,
                        rewards=True, exploration_rollouts=True)


@pytest.fixture(scope='module')
def family():
    return certify(recall())


def session(family, access=ALL, budget=500, factory=None):
    kwargs = {'team_factory': factory, 'policy_name': 'noisy'} if factory else {}
    return FamilySession(family, split_episodes(family.episodes(), seed=0), access, budget, **kwargs)


def test_interventional_learners_recover_exactly_and_guidance_is_cheaper(family):
    a, g = session(family), session(family)
    assert active_pruning_budgeted(a) == family.certificate.channels
    assert guided_pruning(g) == family.certificate.channels
    assert g.exploration_used < a.exploration_used


def test_learners_cycle_through_training_episodes(family):
    s = session(family)
    active_pruning_budgeted(s)
    record = s.freeze(family.certificate.channels, 'x')
    episodes = {x['episode_id'] for x in s.evaluate()['exploration']}
    assert len(episodes) > 1 and record.exploration_used == s.exploration_used


def test_observational_learners_are_confounded_supersets(family):
    access = InformationAccess(transcripts=True, structured_claims=True, exploration_rollouts=True)
    for learner in (traffic_graph, temporal_graph):
        s = session(family, access)
        edges = learner(s, runs=2)
        score = edge_scores(edges, family.certificate.channels)
        assert score['recall'] == 1 and score['precision'] < 1
        assert s.exploration_used == 2


def test_out_of_budget_keeps_untested_edges(family):
    s = session(family)
    edges = active_pruning_budgeted(s, budget=4)
    assert s.exploration_used == 4
    assert family.certificate.channels < edges < full_graph(s.agents)


def test_access_is_enforced(family):
    with pytest.raises(PermissionError):
        active_pruning_budgeted(session(family, InformationAccess(rewards=True, exploration_rollouts=True)))
    with pytest.raises(PermissionError):
        temporal_graph(session(family, InformationAccess(transcripts=True, exploration_rollouts=True)))


def test_noise_never_yields_an_insufficient_graph(family):
    # Successes stay verified, so even heavy omission only costs precision.
    for seed in range(4):
        s = session(family, factory=noisy_team(0.05, seed))
        edges = active_pruning_budgeted(s, repeats=2)
        assert family.certificate.channels <= edges


def test_noise_model_is_seeded_and_zero_noise_is_exact(family):
    runs = []
    for _ in range(2):
        s = session(family, factory=noisy_team(0.03, 7))
        runs.append((active_pruning_budgeted(s), s.exploration_used))
    assert runs[0] == runs[1]
    assert active_pruning_budgeted(session(family, factory=noisy_team(0, 1))) == family.certificate.channels
    with pytest.raises(ValueError):
        noisy_team(1.0, 0)


def test_edge_scores():
    s = edge_scores({('a', 'b'), ('b', 'c')}, {('a', 'b')})
    assert (s['precision'], s['recall'], s['spurious'], s['missing'], s['exact']) == (0.5, 1, 1, 0, False)
    assert edge_scores(set(), set())['exact']
