"""Family-level topology learners and an unreliable-executor model.

Every learner works through a :class:`FamilySession` and therefore only sees
what the session's declared access grants. Two families of learner:

*   **Interventional** (``active_pruning_budgeted``, ``guided_pruning``,
    ``block_pruning``, ``random_intervention``, ``edge_reinforce``):
    execute training episodes under modified channel sets and observe only
    success. With a sound verifier a success is one-sided evidence: it proves
    the tested graph sufficient, while a failure may be executor noise. So an
    edge is dropped as soon as *any* of ``repeats`` attempts without it
    succeeds.
*   **Observational** (``traffic_graph``, ``temporal_graph``): run the full
    graph and read transcripts, never removing a channel. They are the
    baselines the paper argues cannot identify required channels, because a
    send-all team moves irrelevant conclusions along every channel.

Runs cycle through the training episodes rather than reusing one, so the
learners are exposed to the evidence variation of the family.
"""
from __future__ import annotations

import random
from typing import FrozenSet, Iterable, List, Mapping, Optional, Sequence

from ..core.instance import Instance
from ..runtime.agents import Agent, SymbolicAgent
from ..topology.reachability import Channel
from .family import FamilySession, SessionStateError, direct_team


def full_graph(agents: Sequence[str]) -> FrozenSet[Channel]:
    return frozenset((i, j) for i in agents for j in agents if i != j)


class _Runner:
    """Budget-aware exploration that cycles through training episodes."""

    def __init__(self, session: FamilySession, budget: Optional[int] = None) -> None:
        self.session = session
        self.limit = session.exploration_budget if budget is None else min(budget, session.exploration_budget)
        self.episodes = [e.get('episode_id', e.get('instance_id')) for e in session.learning_view()['episodes']]
        self.next = 0

    @property
    def left(self) -> int:
        return self.limit - self.session.exploration_used

    def run(self, edges: Iterable[Channel]) -> dict:
        if self.left <= 0:
            raise SessionStateError('learner budget exhausted')
        episode = self.episodes[self.next % len(self.episodes)]
        self.next += 1
        return self.session.explore(sorted(edges), episode_id=episode)

    def solves(self, edges: FrozenSet[Channel], repeats: int) -> Optional[bool]:
        """True on any success; False after ``repeats`` failures; None if out of budget."""
        for _ in range(repeats):
            if self.left <= 0:
                return None
            if self.run(edges).get('solved'):
                return True
        return False


def _prune(runner: _Runner, edges: FrozenSet[Channel], candidates: Sequence[Channel],
           repeats: int) -> FrozenSet[Channel]:
    for edge in candidates:
        verdict = runner.solves(edges - {edge}, repeats)
        if verdict is None:
            break  # Out of budget: every untested edge stays, so the graph stays sufficient.
        if verdict:
            edges = edges - {edge}
    return edges


def active_pruning_budgeted(session: FamilySession, budget: Optional[int] = None,
                            repeats: int = 1, seed: Optional[int] = None) -> FrozenSet[Channel]:
    """Outcome-only greedy pruning from the full graph, one edge at a time.

    ``seed`` shuffles the edge order (``None``: sorted). Without a success on
    the full graph within ``repeats`` attempts, the full graph is returned.
    """
    if not (session.access.rewards and session.access.interventions):
        raise PermissionError('active pruning needs success feedback and channel interventions')
    runner = _Runner(session, budget)
    edges = full_graph(session.agents)
    if not runner.solves(edges, repeats):
        return edges
    order = sorted(edges)
    if seed is not None:
        random.Random(seed).shuffle(order)
    return _prune(runner, edges, order, repeats)


def _traffic(trace: Mapping) -> FrozenSet[Channel]:
    return frozenset((m['sender'], m['recipient']) for m in trace['messages']
                     if m['delivered_round'] is not None and not m['blocked'])


def _precedence(trace: Mapping) -> FrozenSet[Channel]:
    last = {}
    for claim in trace['claims']:
        if claim['kind'] == 'inferred':
            last[claim['agent']] = max(last.get(claim['agent'], -1), claim['round'])
    return frozenset((m['sender'], m['recipient']) for m in trace['messages']
                     if m['delivered_round'] is not None and not m['blocked']
                     and last.get(m['recipient'], -1) >= m['delivered_round'])


def guided_pruning(session: FamilySession, budget: Optional[int] = None,
                   repeats: int = 1, observe: int = 1) -> FrozenSet[Channel]:
    """Observation proposes, intervention verifies.

    Temporal-precedence candidates from ``observe`` full-graph transcripts are
    checked for sufficiency and then pruned. If the candidate graph fails (for
    example, a required last hop that triggers no inference at its recipient),
    pruning falls back to the full graph, so the result is always a graph that
    was observed to succeed.
    """
    if not (session.access.rewards and session.access.interventions
            and session.access.transcripts and session.access.structured_claims):
        raise PermissionError('guided pruning needs transcripts, claims, success feedback and interventions')
    runner = _Runner(session, budget)
    full = full_graph(session.agents)
    candidates, solved = frozenset(), False
    for _ in range(observe):
        if runner.left <= 0:
            break
        seen = runner.run(full)
        candidates |= _precedence(seen['trace'])
        solved |= bool(seen.get('solved'))
    if not solved:
        return full
    verdict = runner.solves(candidates, repeats)
    if verdict is None:
        return full
    start = candidates if verdict else full
    return _prune(runner, start, sorted(start), repeats)


def traffic_graph(session: FamilySession, runs: int = 1) -> FrozenSet[Channel]:
    """Observational: every channel that delivered a message on the full graph."""
    if not session.access.transcripts:
        raise PermissionError('observational learners need transcript access')
    runner = _Runner(session, runs)
    edges = frozenset()
    while runner.left > 0:
        edges |= _traffic(runner.run(full_graph(session.agents))['trace'])
    return edges


def temporal_graph(session: FamilySession, runs: int = 1) -> FrozenSet[Channel]:
    """Observational: i -> j when j made an inference after a delivery from i.

    The standard "message precedes action" heuristic. It needs claim records
    (structured claims) but no premise references.
    """
    if not (session.access.transcripts and session.access.structured_claims):
        raise PermissionError('temporal precedence needs transcripts with structured claims')
    runner = _Runner(session, runs)
    edges = frozenset()
    while runner.left > 0:
        edges |= _precedence(runner.run(full_graph(session.agents))['trace'])
    return edges


def noisy_team(omission: float, seed: int):
    """Team factory whose agents each skip every ground skill w.p. ``omission``.

    Models an unreliable (e.g. LLM) executor that sometimes fails to apply a
    capability it has. The omission is fixed for the whole episode, so retrying
    rounds does not repair it. Claims stay verified, so a reported success is
    still a genuine proof; only failures become ambiguous.
    """
    if not 0 <= omission < 1:
        raise ValueError('omission probability must be in [0, 1)')
    rng = random.Random(seed)

    def build(instance: Instance, channels: FrozenSet[Channel]) -> Mapping[str, Agent]:
        team = dict(direct_team(instance, channels))
        if omission == 0:
            return team
        for name, agent in team.items():
            kept = tuple(s for s in agent.steps if rng.random() >= omission)
            team[name] = SymbolicAgent(kept, agent.send_policy)
        return team
    return build


def edge_scores(predicted: Iterable[Channel], reference: Iterable[Channel]) -> dict:
    predicted, reference = frozenset(predicted), frozenset(reference)
    hit = len(predicted & reference)
    precision = hit / len(predicted) if predicted else (1.0 if not reference else 0.0)
    recall = hit / len(reference) if reference else 1.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {'precision': precision, 'recall': recall, 'f1': f1,
            'missing': len(reference - predicted), 'spurious': len(predicted - reference),
            'exact': predicted == reference}


def reinforce_gradient(samples: Sequence[FrozenSet[Channel]], rewards: Sequence[float],
                       probs: Mapping[Channel, float], baseline: str = 'leave-one-out') -> dict:
    """Score-function estimate of d E[R] / d logit, from one batch.

    Every sample was drawn under the same parameters, whose edge probabilities
    are ``probs``; each sample's score ``1[e in G] - p_e`` uses exactly those
    probabilities. ``baseline='leave-one-out'`` subtracts the mean reward of
    the *other* samples, which keeps the estimate unbiased for any batch of at
    least two (a batch mean that includes the sample itself scales the
    expected gradient by (B-1)/B). ``'none'`` uses no baseline.
    """
    n = len(samples)
    if n != len(rewards) or n == 0:
        raise ValueError('need one reward per sample and a nonempty batch')
    if baseline == 'leave-one-out' and n > 1:
        total = sum(rewards)
        base = [(total - r) / (n - 1) for r in rewards]
    elif baseline in ('leave-one-out', 'none'):
        base = [0.0] * n
    else:
        raise ValueError(f'unknown baseline {baseline!r}')
    grad = {e: 0.0 for e in probs}
    for chosen, reward, b in zip(samples, rewards, base):
        advantage = reward - b
        if advantage:
            for e, p in probs.items():
                grad[e] += advantage * ((e in chosen) - p) / n
    return grad


def edge_reinforce(session: FamilySession, budget: Optional[int] = None, batch: int = 4,
                   lr: float = 1.0, penalty: float = 0.2, init: float = 0.5,
                   seed: int = 0, estimator: str = 'loo') -> FrozenSet[Channel]:
    """GPTSwarm-style edge optimisation: an independent Bernoulli per channel,
    trained by REINFORCE on outcome reward minus a per-edge cost.

    Each training execution samples a graph from the current edge
    probabilities; the reward is success minus ``penalty`` times the share of
    possible channels used. The learned graph is the most likely one (every
    channel with probability above 1/2). It sees only success, like active
    pruning, but intervenes by sampling rather than by single-edge removals.

    ``estimator='loo'`` (default): the whole batch is sampled under one
    parameter vector, every sample's gradient uses the probabilities that
    generated the batch, the baseline is leave-one-out, and the logits are
    updated once per batch (``reinforce_gradient``).

    ``estimator='legacy'`` reproduces results/reinforce-v1: batch-mean
    baseline including the sample itself, and logits updated sample by sample
    inside the batch, so later samples' scores use already-updated
    probabilities. Kept only for reproducibility; it is not a consistent
    estimator of the policy gradient.
    """
    import math
    if not (session.access.rewards and session.access.interventions):
        raise PermissionError('edge optimisation needs success feedback and channel interventions')
    if estimator not in ('loo', 'legacy'):
        raise ValueError(f'unknown estimator {estimator!r}')
    runner = _Runner(session, budget)
    edges = sorted(full_graph(session.agents))
    rng = random.Random(seed)
    logit = {e: math.log(init / (1 - init)) for e in edges}
    prob = lambda e: 1 / (1 + math.exp(-logit[e]))
    while runner.left > 0:
        samples = []
        for _ in range(min(batch, runner.left)):
            chosen = frozenset(e for e in edges if rng.random() < prob(e))
            reward = float(bool(runner.run(chosen).get('solved'))) - penalty * len(chosen) / len(edges)
            samples.append((chosen, reward))
        if estimator == 'legacy':
            baseline = sum(r for _, r in samples) / len(samples)
            for chosen, reward in samples:
                for e in edges:
                    logit[e] += lr * (reward - baseline) * ((e in chosen) - prob(e)) / len(samples)
        else:
            grad = reinforce_gradient([c for c, _ in samples], [r for _, r in samples],
                                      {e: prob(e) for e in edges})
            for e in edges:
                logit[e] += lr * grad[e]
    return frozenset(e for e in edges if prob(e) > .5)


def block_pruning(session: FamilySession, budget: Optional[int] = None, repeats: int = 1,
                  seed: Optional[int] = None) -> FrozenSet[Channel]:
    """Divide-and-test (adaptive group testing) from the full graph.

    Same access as active pruning: success feedback and channel interventions.
    With a sufficient graph G and a set D of channels, deleting D succeeds
    exactly when D contains no required channel (noiseless, sound verifier).
    The pruner first checks the full graph, then tries to delete every
    candidate at once; a block whose deletion fails is split in two halves.
    When the first half of a failed block is deleted successfully, the second
    half must hold a required channel, so it is split without being tested
    whole. A single channel whose deletion fails is kept. Out of budget, every
    untested channel stays, so the graph stays sufficient.

    ``seed`` shuffles the candidate order (``None``: sorted).
    """
    if not (session.access.rewards and session.access.interventions):
        raise PermissionError('block pruning needs success feedback and channel interventions')
    runner = _Runner(session, budget)
    edges = full_graph(session.agents)
    if not runner.solves(edges, repeats):
        return edges
    order = sorted(edges)
    if seed is not None:
        random.Random(seed).shuffle(order)
    state = {'edges': edges, 'stop': False}

    def visit(block: List[Channel], known_bad: bool) -> None:
        if state['stop'] or not block:
            return
        if not known_bad:
            verdict = runner.solves(state['edges'] - set(block), repeats)
            if verdict is None:
                state['stop'] = True
                return
            if verdict:
                state['edges'] = state['edges'] - set(block)
                return
        if len(block) == 1:
            return  # A required channel (or, under noise, a channel that never failed-free).
        half = len(block) // 2
        left, right = block[:half], block[half:]
        visit(left, False)
        if state['stop']:
            return
        left_deleted = not (set(left) & state['edges'])
        # The failed block minus a deletable left half still fails, so the right half holds a required channel.
        visit(right, left_deleted)

    visit(order, False)
    return state['edges']


def random_intervention(session: FamilySession, budget: int, keep: float = 0.75,
                        seed: int = 0) -> FrozenSet[Channel]:
    """Budget-matched random-intervention baseline.

    Each execution runs an independent random subgraph (every channel kept
    with probability ``keep``). A success proves the sampled graph sufficient,
    so the estimate is the intersection of the full graph with every sampled
    graph that succeeded; with no success, the full graph. Same access as
    active pruning, non-adaptive design.
    """
    if not (session.access.rewards and session.access.interventions):
        raise PermissionError('random interventions need success feedback and channel interventions')
    runner = _Runner(session, budget)
    rng = random.Random(seed)
    edges = full_graph(session.agents)
    order = sorted(edges)
    while runner.left > 0:
        chosen = frozenset(e for e in order if rng.random() < keep)
        if runner.run(chosen).get('solved'):
            edges = edges & chosen
    return edges


def matched_noisy_team(omission: float, seed: int, family_id: str = '',
                       test_ids: Iterable[str] = ()):
    """Like ``noisy_team``, but with omission masks fixed in advance.

    Whether agent ``a`` omits ground step ``s`` in an execution is a hash of
    (seed, stream, family, episode, repetition, agent, step), where the stream
    is ``test`` for held-out episodes (``test_ids``) and ``train`` otherwise,
    and the repetition counts earlier executions of the same episode built by
    this factory. Two methods therefore meet identical masks on their n-th
    execution of a training episode and on every held-out execution, however
    many random draws their exploration consumed. Build one factory per
    session.
    """
    import hashlib
    if not 0 <= omission < 1:
        raise ValueError('omission probability must be in [0, 1)')
    test_ids = frozenset(test_ids)
    seen: dict = {}

    def uniform(*key) -> float:
        digest = hashlib.sha256('|'.join(map(str, key)).encode()).digest()
        return int.from_bytes(digest[:8], 'big') / 2 ** 64

    def build(instance: Instance, channels: FrozenSet[Channel]) -> Mapping[str, Agent]:
        team = dict(direct_team(instance, channels))
        episode = instance.instance_id
        repetition = seen.get(episode, 0)
        seen[episode] = repetition + 1
        if omission == 0:
            return team
        stream = 'test' if episode in test_ids else 'train'
        for name, agent in team.items():
            kept = tuple(s for s in agent.steps
                         if uniform(seed, stream, family_id, episode, repetition, name, s.step_id) >= omission)
            team[name] = SymbolicAgent(kept, agent.send_policy)
        return team
    return build


def robust_pruning(session: FamilySession, budget: Optional[int] = None) -> FrozenSet[Channel]:
    """Greedy pruning that removes a channel only if the graph without it
    succeeds on EVERY training episode.

    For the robust (union) track, where members need different graphs: a
    single success proves only that member's E* is covered, so one-success
    pruners may drop channels that other members need. A removal is rejected
    at the first failing episode. Without a success of the full graph on every
    training episode, or out of budget, untested channels stay.
    """
    if not (session.access.rewards and session.access.interventions):
        raise PermissionError('robust pruning needs success feedback and channel interventions')
    runner = _Runner(session, budget)
    episodes = list(runner.episodes)

    def all_solve(edges: FrozenSet[Channel]) -> Optional[bool]:
        for episode in episodes:
            if runner.left <= 0:
                return None
            if not runner.session.explore(sorted(edges), episode_id=episode).get('solved'):
                return False
        return True

    edges = full_graph(session.agents)
    if not all_solve(edges):
        return edges
    for edge in sorted(edges):
        verdict = all_solve(edges - {edge})
        if verdict is None:
            break
        if verdict:
            edges = edges - {edge}
    return edges
