"""AgentPrune-style learner: low-rank masks, one-shot pruning ratio, determinism, access."""
import math

import pytest
from proofflow.bench.agentprune import agentprune_style, agentprune_train, kept_count, prune
from proofflow.bench.family import FamilySession, split_episodes
from proofflow.bench.learners import full_graph
from proofflow.bench.tracks import InformationAccess
from proofflow.generation.el_catalogue import recall
from proofflow.generation.families import certify

ALL = InformationAccess(transcripts=True, structured_claims=True, interventions=True,
                        rewards=True, exploration_rollouts=True)


@pytest.fixture(scope='module')
def family():
    return certify(recall())


def session(family, access=ALL, budget=40):
    return FamilySession(family, split_episodes(family.episodes(), seed=0), access, budget)


def matrix_rank(rows, tol=1e-9):
    rows = [list(r) for r in rows]
    rank, cols = 0, len(rows[0])
    for c in range(cols):
        pivot = max(range(rank, len(rows)), key=lambda i: abs(rows[i][c]), default=None)
        if pivot is None or abs(rows[pivot][c]) < tol:
            continue
        rows[rank], rows[pivot] = rows[pivot], rows[rank]
        for i in range(len(rows)):
            if i != rank:
                f = rows[i][c] / rows[rank][c]
                rows[i] = [a - f * b for a, b in zip(rows[i], rows[rank])]
        rank += 1
    return rank


def test_low_rank_parameterisation_shape(family):
    s = session(family)
    k = len(s.agents)
    state = agentprune_train(s, budget=20, rank=2, init=0.7, seed=3)
    assert len(state.U) == len(state.V) == k
    assert all(len(row) == 2 for row in (*state.U, *state.V))
    S = state.logits()
    assert len(S) == k and all(len(r) == k for r in S)
    # S - b = U V^T has rank at most 2.
    assert matrix_rank([[x - state.offset for x in r] for r in S]) <= 2
    assert set(state.weights()) == full_graph(s.agents)
    assert all(0 < w < 1 for w in state.weights().values())
    assert state.executions == s.exploration_used == 20 and state.batches == 5


@pytest.mark.parametrize('ratio', [0.0, 0.3, 0.5, 0.7, 0.9, 1.0])
def test_pruning_ratio_respected(family, ratio):
    state = agentprune_train(session(family), budget=12, seed=1)
    m = len(state.agents) * (len(state.agents) - 1)
    edges = prune(state, ratio)
    assert len(edges) == m - math.floor(ratio * m + 1e-9) == kept_count(state, ratio)
    # One-shot magnitude pruning: every kept channel weighs at least as much as every pruned one.
    w = state.weights()
    pruned = set(w) - edges
    if edges and pruned:
        assert min(w[e] for e in edges) >= max(w[e] for e in pruned)
    assert len(prune(state, 'expected')) == round(state.expected_size())
    with pytest.raises(ValueError):
        prune(state, 1.5)


def test_determinism_under_seed(family):
    a = agentprune_train(session(family), budget=24, lr=3.0, seed=7)
    b = agentprune_train(session(family), budget=24, lr=3.0, seed=7)
    c = agentprune_train(session(family), budget=24, lr=3.0, seed=8)
    assert a == b and a != c
    assert (agentprune_style(session(family), budget=24, lr=3.0, seed=7, ratio=0.5)
            == agentprune_style(session(family), budget=24, lr=3.0, seed=7, ratio=0.5))


def test_access_is_enforced(family):
    with pytest.raises(PermissionError):
        agentprune_train(session(family, InformationAccess(rewards=True, exploration_rollouts=True)))
