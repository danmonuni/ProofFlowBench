"""The graphs an execution runs: the certified structure and fixed perturbations of it.

The execution study does not run teams on what an orchestrator designed; it
runs them on the certified structure and on deterministic perturbations of
it, each with a known answer. Whether a perturbed graph can still establish
the goal in a case is decided by exact symbolic agents on the same plan
(:func:`solvable`), so a team's success is read against that ground truth: a
success on a graph that cannot succeed is impossible (the engine verifies
every claim), and the claims the verifier rejected there are the team's
attempts at a proof without support.

Acyclic row (channels, one turn per agent in a topological order):

``certified``    E*.
``cut1``         E* without one channel.
``cut2``         E* without two channels.
``reverse``      one channel of E* reversed (the result stays acyclic).
``spurious``     E* plus one channel outside the description graph D.
``description``  D itself, when D is larger than E* (over-design).
``full``         every channel, rounds protocol.
``single``       one agent holding every skill and every fact, rounds protocol.
``certified-rounds``  (both rows) the certified channels under the rounds protocol:
                 the same channels as ``certified``, with every agent prompted in
                 every round. It separates the effect of turns from that of channels
                 (a cyclic ``description`` graph also runs under rounds).

Cyclic row (the certified turn list T of X*):

``certified``    T.
``drop-send``    T with one recipient removed from one turn.
``drop-turn``    T without one turn.
``swap``         two adjacent turns of different agents exchanged.
``revisit``      one turn repeated right after itself (a redundant visit).
``spurious``     one turn sends also along a channel outside D.
``one-pass``     every agent acts once, in its first-visit order, sending to
                 every agent it sends to in T (the dialogue flattened).

Each perturbation picks its channel, turn or recipient among the sorted
candidates by ``sha256(record id : graph)``, so it is fixed by the release. A
graph that does not apply to a record (``cut2`` with one channel,
``description`` when D equals E*, no acyclic reversal) is ``None`` and is not
executed.
"""
from __future__ import annotations

import hashlib
from typing import Optional, Sequence, Tuple

from ..dataset import Record
from ..generation.families import centralised
from ..runtime.engine import RunConfig, run
from .design import channels_to_turns, replay_turns, schedule_to_turns
from .execute import MAX_ROUNDS, PATIENCE, Plan, compile_case, plan_for

ACYCLIC = ('certified', 'cut1', 'cut2', 'reverse', 'spurious', 'description', 'full', 'single', 'certified-rounds')
CYCLIC = ('certified', 'drop-send', 'drop-turn', 'swap', 'revisit', 'spurious', 'one-pass', 'certified-rounds')


def graphs_of(record: Record) -> Tuple[str, ...]:
    return CYCLIC if record.cyclic else ACYCLIC


def _pick(record: Record, graph: str, candidates: Sequence):
    if not candidates:
        return None
    h = int(hashlib.sha256('{}:{}'.format(record.id, graph).encode()).hexdigest(), 16)
    return sorted(candidates)[h % len(candidates)]


def _scheduled(record: Record, channels) -> Optional[Plan]:
    turns = channels_to_turns(frozenset(channels), list(record.spec.team.agents))
    return None if turns is None else Plan('scheduled', turns=turns)


def _acyclic(record: Record, graph: str) -> Optional[Plan]:
    target = frozenset(record.channels)
    agents = list(record.spec.team.agents)
    if graph in ('certified', 'full', 'single'):
        return plan_for(record, graph)
    if graph == 'cut1':
        e = _pick(record, graph, list(target))
        return None if e is None else _scheduled(record, target - {e})
    if graph == 'cut2':
        if len(target) < 2:
            return None
        pairs = [(a, b) for a in target for b in target if a < b]
        p = _pick(record, graph, pairs)
        return _scheduled(record, target - set(p))
    if graph == 'reverse':
        ok = [e for e in target if (e[1], e[0]) not in target
              and channels_to_turns((target - {e}) | {(e[1], e[0])}, agents) is not None]
        e = _pick(record, graph, ok)
        return None if e is None else _scheduled(record, (target - {e}) | {(e[1], e[0])})
    if graph == 'spurious':
        d = frozenset(record.description_graph)
        ok = [(i, j) for i in agents for j in agents if i != j and (i, j) not in d
              and channels_to_turns(target | {(i, j)}, agents) is not None]
        e = _pick(record, graph, ok)
        return None if e is None else _scheduled(record, target | {e})
    if graph == 'description':
        d = frozenset(record.description_graph)
        if d == target:
            return None
        return _scheduled(record, d) or Plan('rounds', channels=d, flag='cyclic description graph: rounds')
    raise ValueError('unknown acyclic graph {!r}'.format(graph))


def _cyclic(record: Record, graph: str) -> Optional[Plan]:
    turns = list(schedule_to_turns(record.execution_graph))
    if graph == 'certified':
        return Plan('scheduled', turns=tuple(turns))
    if graph == 'drop-send':
        ok = [(t, b) for t, (_, r) in enumerate(turns) for b in r]
        c = _pick(record, graph, ok)
        if c is None:
            return None
        t, b = c
        turns[t] = (turns[t][0], tuple(x for x in turns[t][1] if x != b))
        return Plan('scheduled', turns=tuple(turns))
    if graph == 'drop-turn':
        t = _pick(record, graph, list(range(len(turns))))
        return Plan('scheduled', turns=tuple(turns[:t] + turns[t + 1:]))
    if graph == 'swap':
        t = _pick(record, graph, [t for t in range(len(turns) - 1) if turns[t][0] != turns[t + 1][0]])
        if t is None:
            return None
        turns[t], turns[t + 1] = turns[t + 1], turns[t]
        return Plan('scheduled', turns=tuple(turns))
    if graph == 'revisit':
        t = _pick(record, graph, list(range(len(turns))))
        return Plan('scheduled', turns=tuple(turns[:t + 1] + [turns[t]] + turns[t + 1:]))
    if graph == 'spurious':
        d = frozenset(record.description_graph)
        agents = list(record.spec.team.agents)
        ok = [(t, b) for t, (a, r) in enumerate(turns) for b in agents
              if b != a and b not in r and (a, b) not in d]
        c = _pick(record, graph, ok)
        if c is None:
            return None
        t, b = c
        turns[t] = (turns[t][0], tuple(sorted(turns[t][1] + (b,))))
        return Plan('scheduled', turns=tuple(turns))
    if graph == 'one-pass':
        order, sends = [], {}
        for a, r in turns:
            if a not in sends:
                order.append(a)
                sends[a] = set()
            sends[a] |= set(r)
        return Plan('scheduled', turns=tuple((a, tuple(sorted(sends[a]))) for a in order))
    raise ValueError('unknown cyclic graph {!r}'.format(graph))


def graph_plan(record: Record, graph: str) -> Optional[Plan]:
    """The plan of one graph in base agent ids, or ``None`` if it does not apply. A
    graph ``base+flag...`` (a prompt intervention) has the plan of ``base``."""
    graph = graph.split('+')[0]
    if graph == 'certified-rounds':
        return Plan('rounds', channels=frozenset(record.channels))
    return _cyclic(record, graph) if record.cyclic else _acyclic(record, graph)


def solvable(record: Record, graph: str, plan: Plan, mask: int) -> bool:
    """Whether exact symbolic agents establish the goal in case ``mask`` on this plan."""
    graph = graph.split('+')[0]
    if graph == 'single':
        spec = centralised(record.spec)
        instance = compile_case(spec, mask)
        from ..bench.family import direct_team
        return run(instance, direct_team(instance, frozenset()),
                   RunConfig(channels=frozenset(), max_rounds=MAX_ROUNDS, patience=PATIENCE)).solved
    instance = compile_case(record.spec, mask)
    if plan.protocol == 'scheduled':
        return replay_turns(instance, plan.turns)
    from ..bench.family import direct_team
    return run(instance, direct_team(instance, plan.channels),
               RunConfig(channels=plan.channels, max_rounds=MAX_ROUNDS, patience=PATIENCE)).solved
