"""The outcome-only baseline: REINFORCE edge optimisation on the release's family units.

The learner (:func:`proofflow.bench.learners.edge_reinforce`) never reads the
team description; it runs the team on graphs it samples and sees only
success. Teams are symbolic agents under the rounds protocol, so the learner
costs no model calls. Training executions use the training cases of the
record's 60/20/20 split (:func:`proofflow.study.execute.case_split`); after
training, the learned graph is executed once on every validation case (outside
the training budget), then frozen and tested.

One setting (initial probability, learning rate, edge cost) is selected from
validation alone over :data:`GRID` at the largest budget, ties broken by the
fewest learned channels, and locked. Neither criterion uses the target or a
test case. With a deterministic executor validation and test success coincide
on invariant families, so the selection is protocol-clean but carries the
same information as test success.
"""
from __future__ import annotations

import itertools
import statistics as st
from typing import Dict, List, Mapping, Sequence, Tuple

from ..bench.family import EpisodeSplit, FamilySession
from ..bench.learners import edge_reinforce, edge_scores
from ..bench.tracks import InformationAccess
from ..dataset import Record
from ..generation.families import CertifiedFamily, certify
from .execute import case_split

BUDGETS = (16, 64, 256)
GRID = tuple(itertools.product((0.5, 0.7, 0.9), (1.0, 3.0, 10.0), (0.2, 0.5, 1.0)))
#: What the learner may do: run graphs it chooses and observe success.
INTERVENE = InformationAccess(transcripts=True, structured_claims=True, interventions=True,
                              rewards=True, exploration_rollouts=True)


class _Cached(CertifiedFamily):
    """A certified family whose compiled cases are memoised (the learner runs
    the same few cases hundreds of times)."""

    def compile(self, episode):
        cache = self.__dict__.setdefault('_compiled', {})
        if episode.episode_id not in cache:
            cache[episode.episode_id] = CertifiedFamily.compile(self, episode)
        return cache[episode.episode_id]


def family_of(record: Record) -> Tuple[CertifiedFamily, EpisodeSplit]:
    if record.kind != 'family':
        raise ValueError('the learner runs only on family records')
    family = certify(record.spec, allow_revisits=record.cyclic)
    if frozenset(family.certificate.channels) != record.channels:
        raise ValueError('{}: recertified channels differ from the stored target'.format(record.id))
    family = _Cached(family.spec, family.certificate)
    split = case_split(record)
    groups = {g: tuple(record.spec.episode(m) for m in masks) for g, masks in split.items()}
    return family, EpisodeSplit(groups, 'within-team', 0)


def trial(record: Record, family, split, init: float, lr: float, penalty: float, budget: int,
          seed: int = 0) -> dict:
    validation = split.groups['validation']
    session = FamilySession(family, split, INTERVENE, exploration_budget=budget + len(validation))
    edges = edge_reinforce(session, budget=budget, init=init, lr=lr, penalty=penalty, seed=seed)
    used = session.exploration_used
    val = [bool(session.explore(sorted(edges), episode_id=e.episode_id, group='validation').get('solved'))
           for e in validation]
    session.freeze(edges, 'edge-reinforce', allow_cycles=True)
    result = session.evaluate()['summary']
    k = record.agents
    return {'record': record.id, 'dataset': record.dataset, 'agents': k,
            'required_edges': len(record.channels), 'init': init, 'lr': lr, 'penalty': penalty,
            'budget': budget, 'runs_used': used, 'validation_success': sum(val) / len(val),
            'learned_edges': len(edges), 'edge_share': len(edges) / (k * (k - 1)) if k > 1 else 0.0,
            **edge_scores(edges, record.channels), 'test_success': result['success_rate'],
            'learned': sorted(map(list, edges))}


def record_rows(record: Record, seed: int = 0) -> List[dict]:
    """Every grid setting at every budget on one family record."""
    family, split = family_of(record)
    return [trial(record, family, split, i, l, p, b, seed) for i, l, p in GRID for b in BUDGETS]


def aggregate(rows: Sequence[Mapping], setting, budget: int, dataset: str = None) -> dict:
    g = [r for r in rows if (r['init'], r['lr'], r['penalty']) == tuple(setting) and r['budget'] == budget
         and dataset in (None, r['dataset'])]
    return {'init': setting[0], 'lr': setting[1], 'penalty': setting[2], 'budget': budget,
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
    choice = min(top, key=lambda c: (c['edge_share'], c['init'], c['lr'], c['penalty']))
    return (choice['init'], choice['lr'], choice['penalty']), cands


def first_exact_budget(rows: Sequence[Mapping], setting) -> Dict[str, object]:
    """Per record: the first budget at which the locked setting returns the target, or None."""
    out = {}
    for rid in sorted({r['record'] for r in rows}):
        hits = sorted(r['budget'] for r in rows if r['record'] == rid and r['exact']
                      and (r['init'], r['lr'], r['penalty']) == tuple(setting))
        out[rid] = hits[0] if hits else None
    return out
