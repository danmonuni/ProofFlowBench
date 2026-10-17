"""Rates with record-clustered bootstrap intervals, and paired contrasts.

The record is the unit of resampling: in a family dataset a record is a team
with all its cases, in an instance dataset one case of a team that occurs
nowhere else. A rate over rows (designs or executions) is resampled by drawing
whole records with replacement, so rows of one record (levels, cases) move
together. A paired contrast is computed within matched keys (the same record,
case and every other factor), then resampled by record in the same way.
"""
from __future__ import annotations

import random
from typing import Callable, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence, Tuple

RESAMPLES = 2000


def _quantiles(values: List[float], level: float = .95) -> Tuple[float, float]:
    values = sorted(values)
    lo = values[int((1 - level) / 2 * (len(values) - 1))]
    hi = values[int((1 + level) / 2 * (len(values) - 1))]
    return lo, hi


def clustered_rate(rows: Sequence[Mapping], value: Callable[[Mapping], float],
                   cluster: Callable[[Mapping], Hashable] = lambda r: r['record'],
                   resamples: int = RESAMPLES, seed: int = 0) -> dict:
    """Mean of ``value`` over rows, with a 95% interval from resampling clusters."""
    if not rows:
        return {'rate': None, 'low': None, 'high': None, 'rows': 0, 'clusters': 0}
    groups: Dict[Hashable, List[float]] = {}
    for r in rows:
        groups.setdefault(cluster(r), []).append(float(value(r)))
    keys = sorted(groups, key=str)
    rate = sum(sum(v) for v in groups.values()) / len(rows)
    rng = random.Random(seed)
    draws = []
    for _ in range(resamples):
        picked = [groups[rng.choice(keys)] for _ in keys]
        n = sum(len(v) for v in picked)
        draws.append(sum(sum(v) for v in picked) / n)
    lo, hi = _quantiles(draws)
    return {'rate': rate, 'low': lo, 'high': hi, 'rows': len(rows), 'clusters': len(keys)}


def paired_contrast(rows: Sequence[Mapping], value: Callable[[Mapping], float],
                    side: Callable[[Mapping], Optional[str]], match: Callable[[Mapping], Hashable],
                    cluster: Callable[[Mapping], Hashable] = lambda r: r['record'],
                    resamples: int = RESAMPLES, seed: int = 0) -> dict:
    """Mean of ``value(a) - value(b)`` over matched pairs, where ``side(row)`` is
    ``'a'``, ``'b'`` or ``None`` (not part of the contrast) and ``match`` gives the
    key that pairs an ``a`` row with a ``b`` row. Unpaired rows are dropped and
    counted. Resampled by cluster."""
    sides: Dict[Hashable, Dict[str, Mapping]] = {}
    for r in rows:
        s = side(r)
        if s in ('a', 'b'):
            sides.setdefault(match(r), {})[s] = r
    pairs = [(p['a'], p['b']) for p in sides.values() if 'a' in p and 'b' in p]
    unpaired = sum(1 for p in sides.values() if len(p) == 1)
    diffs = [{'record': cluster(a), 'd': float(value(a)) - float(value(b))} for a, b in pairs]
    out = clustered_rate(diffs, lambda r: r['d'], lambda r: r['record'], resamples, seed)
    return {'difference': out['rate'], 'low': out['low'], 'high': out['high'], 'pairs': len(pairs),
            'clusters': out['clusters'], 'unpaired': unpaired}
