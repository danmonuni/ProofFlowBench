"""AgentPrune-style spatial-graph optimisation and one-shot pruning.

Adaptation of AgentPrune (Zhang et al., "Cut the Crap: An Economical
Communication Pipeline for LLM-based Multi-Agent Systems", ICLR 2025) to the
symbolic channel graph of a :class:`FamilySession`. What is kept:

*   learnable edge masks over the complete communication graph, each channel
    sampled as an independent Bernoulli with probability ``sigmoid(S_ij)``;
*   a few rounds of policy-gradient (REINFORCE) optimisation of the masks on
    task utility, here success of the sampled graph on a training episode;
*   a low-rank parameterisation of the mask logits, ``S = b + U V^T`` with
    ``U, V`` of shape agents x rank and an L2 penalty on ``U`` and ``V``
    (the variational form of the nuclear norm:
    ``||W||_* = min_{UV^T=W} (||U||_F^2 + ||V||_F^2) / 2``);
*   one-shot magnitude pruning: after the warm-up executions the fraction
    ``ratio`` of lowest-weight channels of the complete graph is removed at
    once and the remaining graph is the learned topology.

What is not kept: temporal (cross-round) edges, an LLM utility, token costs,
and the anchor/robustness terms of the original objective. The constant
offset ``b = logit(init)`` is fixed (not learned); it sets the initial edge
probability as AgentPrune's initial mask probability does.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Optional, Sequence, Tuple, Union

from ..topology.reachability import Channel
from .family import FamilySession
from .learners import _Runner, full_graph, reinforce_gradient

Ratio = Union[float, str]


@dataclass(frozen=True)
class AgentPruneState:
    """Trained low-rank mask parameters and their edge weights."""

    agents: Tuple[str, ...]
    offset: float
    U: Tuple[Tuple[float, ...], ...]
    V: Tuple[Tuple[float, ...], ...]
    executions: int
    batches: int

    def logits(self) -> List[List[float]]:
        k, r = len(self.agents), len(self.U[0]) if self.U else 0
        return [[self.offset + sum(self.U[i][a] * self.V[j][a] for a in range(r)) for j in range(k)]
                for i in range(k)]

    def weights(self) -> Dict[Channel, float]:
        """Edge probability sigmoid(S_ij) for every off-diagonal channel."""
        S = self.logits()
        return {(a, b): _sigmoid(S[i][j]) for i, a in enumerate(self.agents)
                for j, b in enumerate(self.agents) if i != j}

    def expected_size(self) -> float:
        return sum(self.weights().values())


def _sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x)) if x >= 0 else math.exp(x) / (1 + math.exp(x))


def init_factors(k: int, rank: int, scale: float, rng: random.Random) -> Tuple[List[List[float]], List[List[float]]]:
    U = [[rng.gauss(0.0, scale) for _ in range(rank)] for _ in range(k)]
    V = [[rng.gauss(0.0, scale) for _ in range(rank)] for _ in range(k)]
    return U, V


def agentprune_train(session: FamilySession, budget: Optional[int] = None, rank: int = 2,
                     batch: int = 4, lr: float = 1.0, l2: float = 0.01, init: float = 0.5,
                     scale: float = 0.1, seed: int = 0) -> AgentPruneState:
    """Warm-up phase: REINFORCE on success over low-rank sigmoid edge masks.

    Each batch samples ``batch`` graphs under one parameter vector, runs each on
    the next training episode, and takes one gradient-ascent step on
    ``E[success] - l2/2 (||U||^2 + ||V||^2)``: the leave-one-out score-function
    gradient with respect to the logits (``reinforce_gradient``) is chained
    through ``S = b + U V^T``. Every execution of the budget is a warm-up
    execution.
    """
    if not (session.access.rewards and session.access.interventions):
        raise PermissionError('AgentPrune-style optimisation needs success feedback and channel interventions')
    if rank < 1 or batch < 1 or not 0 < init < 1 or l2 < 0:
        raise ValueError('invalid AgentPrune hyperparameters')
    agents = tuple(session.agents)
    k = len(agents)
    index = {a: i for i, a in enumerate(agents)}
    edges = sorted(full_graph(agents))
    rng = random.Random(seed)
    U, V = init_factors(k, rank, scale, rng)
    offset = math.log(init / (1 - init))
    runner = _Runner(session, budget)
    executions = batches = 0

    def probs() -> Dict[Channel, float]:
        return {(a, b): _sigmoid(offset + sum(U[index[a]][r] * V[index[b]][r] for r in range(rank)))
                for a, b in edges}

    while runner.left > 0:
        p = probs()
        samples, rewards = [], []
        for _ in range(min(batch, runner.left)):
            chosen = frozenset(e for e in edges if rng.random() < p[e])
            rewards.append(float(bool(runner.run(chosen).get('solved'))))
            samples.append(chosen)
            executions += 1
        grad = reinforce_gradient(samples, rewards, p)
        G = [[0.0] * k for _ in range(k)]
        for (a, b), g in grad.items():
            G[index[a]][index[b]] = g
        dU = [[sum(G[i][j] * V[j][r] for j in range(k)) - l2 * U[i][r] for r in range(rank)] for i in range(k)]
        dV = [[sum(G[i][j] * U[i][r] for i in range(k)) - l2 * V[j][r] for r in range(rank)] for j in range(k)]
        U = [[U[i][r] + lr * dU[i][r] for r in range(rank)] for i in range(k)]
        V = [[V[j][r] + lr * dV[j][r] for r in range(rank)] for j in range(k)]
        batches += 1
    return AgentPruneState(agents, offset, tuple(map(tuple, U)), tuple(map(tuple, V)), executions, batches)


def kept_count(state: AgentPruneState, ratio: Ratio) -> int:
    """Number of channels kept: ``m - floor(ratio * m)`` or the expected sampled size."""
    m = len(state.agents) * (len(state.agents) - 1)
    if ratio == 'expected':
        return min(m, max(0, round(state.expected_size())))
    if not isinstance(ratio, (int, float)) or not 0 <= ratio <= 1:
        raise ValueError("ratio must be in [0, 1] or 'expected'")
    return m - math.floor(ratio * m + 1e-9)


def prune(state: AgentPruneState, ratio: Ratio) -> FrozenSet[Channel]:
    """One-shot magnitude pruning: keep the highest-weight channels.

    Ties are broken by the sorted channel order, so the result is deterministic.
    """
    weights = state.weights()
    order = sorted(weights, key=lambda e: (-weights[e], e))
    return frozenset(order[:kept_count(state, ratio)])


def agentprune_style(session: FamilySession, budget: Optional[int] = None, ratio: Ratio = 0.5,
                     rank: int = 2, batch: int = 4, lr: float = 1.0, l2: float = 0.01,
                     init: float = 0.5, scale: float = 0.1, seed: int = 0) -> FrozenSet[Channel]:
    """AgentPrune-style learner: low-rank REINFORCE warm-up, then one-shot pruning.

    ``ratio`` is the share of the k(k-1) channels removed, or ``'expected'`` to
    keep as many channels as the final policy samples in expectation.
    """
    state = agentprune_train(session, budget=budget, rank=rank, batch=batch, lr=lr, l2=l2,
                             init=init, scale=scale, seed=seed)
    return prune(state, ratio)
