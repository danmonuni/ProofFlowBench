"""The second outcome-only baseline: AgentPrune-style optimisation on the release's family units.

Same protocol as :mod:`proofflow.study.reinforce`: the learner
(:func:`proofflow.bench.agentprune.agentprune_style`, low-rank edge masks trained
by REINFORCE on success, then one-shot magnitude pruning) never reads the team
description; it runs symbolic teams under the rounds protocol on the training
cases of the record's 60/20/20 split and sees only success. The learned graph is
executed on every validation case (outside the budget), then frozen and tested.

One setting (learning rate, L2 weight on the factors, pruning ratio) is selected
from validation alone over :data:`GRID`, ties broken by the fewest learned
channels, and locked. The initial edge probability is AgentPrune's 0.5 and the
rank is 2. The ratio ``'expected'`` keeps as many channels as the final policy
samples in expectation; a number removes that share of the k(k-1) channels.
Neither the selection nor the ratio uses the target or a test case.
"""
from __future__ import annotations

import itertools
import statistics as st
from typing import List, Mapping, Sequence, Tuple

from ..bench.agentprune import agentprune_style
from ..bench.family import FamilySession
from ..bench.learners import edge_scores
from ..dataset import Record
from .reinforce import INTERVENE, family_of

BUDGETS = (16, 64, 256)
GRID = tuple(itertools.product((0.3, 1.0, 3.0), (0.01, 0.1), ('expected', 0.5, 0.8)))
INIT, RANK = 0.5, 2


def trial(record: Record, family, split, lr: float, l2: float, ratio, budget: int, seed: int = 0) -> dict:
    validation = split.groups['validation']
    session = FamilySession(family, split, INTERVENE, exploration_budget=budget + len(validation))
    edges = agentprune_style(session, budget=budget, ratio=ratio, rank=RANK, lr=lr, l2=l2, init=INIT, seed=seed)
    used = session.exploration_used
    val = [bool(session.explore(sorted(edges), episode_id=e.episode_id, group='validation').get('solved'))
           for e in validation]
    session.freeze(edges, 'agentprune-style', allow_cycles=True)
    result = session.evaluate()['summary']
    k = record.agents
    return {'record': record.id, 'dataset': record.dataset, 'agents': k, 'learner': 'agentprune-style',
            'required_edges': len(record.channels), 'lr': lr, 'l2': l2, 'ratio': ratio, 'init': INIT,
            'rank': RANK, 'budget': budget, 'runs_used': used, 'validation_success': sum(val) / len(val),
            'learned_edges': len(edges), 'edge_share': len(edges) / (k * (k - 1)) if k > 1 else 0.0,
            **edge_scores(edges, record.channels), 'test_success': result['success_rate'],
            'learned': sorted(map(list, edges))}


def record_rows(record: Record, seed: int = 0) -> List[dict]:
    """Every grid setting at every budget on one family record."""
    family, split = family_of(record)
    return [trial(record, family, split, lr, l2, ratio, b, seed) for lr, l2, ratio in GRID for b in BUDGETS]


def _setting(r: Mapping) -> tuple:
    return (r['lr'], r['l2'], r['ratio'])


def aggregate(rows: Sequence[Mapping], setting, budget: int, dataset: str = None) -> dict:
    g = [r for r in rows if _setting(r) == tuple(setting) and r['budget'] == budget and dataset in (None, r['dataset'])]
    return {'lr': setting[0], 'l2': setting[1], 'ratio': setting[2], 'budget': budget,
            'dataset': dataset or 'all', 'units': len(g),
            'validation_success': st.mean(r['validation_success'] for r in g),
            'edge_share': st.mean(r['edge_share'] for r in g),
            'exact': st.mean(float(r['exact']) for r in g), 'precision': st.mean(r['precision'] for r in g),
            'recall': st.mean(r['recall'] for r in g), 'test_success': st.mean(r['test_success'] for r in g)}


def select(rows: Sequence[Mapping], budget: int = max(BUDGETS)) -> Tuple[tuple, List[dict]]:
    """Validation-only selection: highest mean validation success, then the fewest channels."""
    cands = [aggregate(rows, s, budget) for s in GRID]
    best = max(c['validation_success'] for c in cands)
    top = [c for c in cands if c['validation_success'] >= best - 1e-12]
    choice = min(top, key=lambda c: (c['edge_share'], c['lr'], c['l2'], str(c['ratio'])))
    return (choice['lr'], choice['l2'], choice['ratio']), cands
