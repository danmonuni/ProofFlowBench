"""Execution schedules over agent visits: validation, replay, and a trace-unrolled learner.

A schedule is one object, :class:`Schedule`, with explicit visit ``nodes``
(labels ``'agent#k'``), precedence ``edges`` between them, and an optional
``acceptance`` visit -- the same content as ``ExecutionGraph.to_document()``
(bench/execution.py), which :meth:`Schedule.to_document` mirrors. Local visits
without any edge (a proof local to one agent) are therefore kept. An
``ExecutionGraph``, such a document, or a plain iterable of labelled edges is
accepted wherever a schedule is (see :func:`as_schedule`); a plain edge set is
read for backward compatibility with nodes = its endpoints and no declared
acceptance, so it cannot express an isolated visit.

A schedule is scored by what it does rather than by equality with one
reference schedule (audit 4.4):

* ``check_schedule``: structural validation -- syntax, edges between declared
  nodes, known agents, acyclicity, per-agent visit order (each agent's visits
  are exactly ``1..k`` with no gap, and visit ``k-1`` precedes visit ``k`` along
  the edges), a well-formed acceptance visit (a declared visit of the
  answering agent) -- plus the diagnostic of whether every required
  transmission of ``T*`` is carried by some edge between visits of its sender
  and recipient. The diagnostic is structural only: it does not establish that
  the fact is available at the sending visit.
* ``replay_schedule``: execute it. A schedule that fails structural validation
  (every key of ``check_schedule`` except ``covers_transmissions``) is rejected.
  Visits run in **one deterministic topological linearisation** of the
  partial order (ties broken by ``(k, agent)``, i.e. sorted); replay does not
  check every linearisation, so it is not a universal partial-order
  correctness check. At a visit the agent fires every owned step it can
  (local forward chaining) and then sends, along each outgoing edge to another
  agent, every fact it may send (owned or locally derived, as in the
  benchmark's direct policy). Success: the answering agent holds the query at
  the end of the acceptance visit when one is declared, otherwise after the
  last visit (with no visits: iff it holds the query initially).
* ``trace_unrolled_schedule``: a simple schedule learner. From one successful
  training transcript on a given channel graph it slices backwards from the
  query along the agents' own submitted premises and the deliveries that
  supplied them, reads off visits (rounds in which an agent made a needed
  inference or sent a needed fact) and the delivery edges, numbers each
  agent's visits in time order, and records the acceptance visit.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional, Set, Tuple, Union

from ..core.instance import Instance
from ..topology.reachability import Channel

Labelled = FrozenSet[Tuple[str, str]]
#: Version of :meth:`Schedule.to_document`, aligned with ``execution.DOCUMENT_VERSION``.
SCHEDULE_DOCUMENT_VERSION = 1


@dataclass(frozen=True)
class Schedule:
    """Visits, precedence edges and acceptance, all as ``'agent#k'`` labels.

    Iterating a schedule yields its edges, so code written for the older
    edge-set API (e.g. edge-set scoring) keeps working; ``nodes`` and
    ``acceptance`` carry what an edge set cannot. ``answering_agent`` (not
    compared) names the agent that accepts, also when the schedule is empty
    because the query is held initially (solved at start).
    """

    nodes: FrozenSet[str]
    edges: Labelled
    acceptance: Optional[str] = None
    answering_agent: Optional[str] = field(default=None, compare=False)

    def __iter__(self) -> Iterator[Tuple[str, str]]:
        return iter(sorted(self.edges))

    @property
    def solved_at_start(self) -> bool:
        return self.acceptance is None and not self.nodes

    def labelled(self) -> Labelled:
        return self.edges

    def to_document(self) -> dict:
        agent = self.acceptance.rpartition('#')[0] if self.acceptance else self.answering_agent
        return {'version': SCHEDULE_DOCUMENT_VERSION, 'nodes': sorted(self.nodes),
                'edges': sorted([a, b] for a, b in self.edges),
                'acceptance': {'agent': agent, 'visit': self.acceptance,
                               'solved_at_start': self.solved_at_start}}

    @classmethod
    def from_document(cls, document: Mapping) -> 'Schedule':
        acceptance, agent = document.get('acceptance'), None
        if isinstance(acceptance, Mapping):
            acceptance, agent = acceptance.get('visit'), acceptance.get('agent')
        return cls(frozenset(document.get('nodes', ())),
                   frozenset((a, b) for a, b in document.get('edges', ())), acceptance, agent)


ScheduleLike = Union[Schedule, Mapping, Iterable[Tuple[str, str]]]


def as_schedule(schedule: ScheduleLike) -> Schedule:
    """Normalise a schedule: a :class:`Schedule`, an ``ExecutionGraph`` or its
    ``to_document()``, or a plain edge iterable (nodes = endpoints, no acceptance)."""
    if isinstance(schedule, Schedule):
        return schedule
    if hasattr(schedule, 'to_document') and hasattr(schedule, 'nodes'):
        return Schedule.from_document(schedule.to_document())
    if isinstance(schedule, Mapping):
        return Schedule.from_document(schedule)
    edges = frozenset((a, b) for a, b in schedule)
    return Schedule(frozenset(x for e in edges for x in e), edges, None)


def _visit(label: str) -> Tuple[str, int]:
    if not isinstance(label, str):
        raise ValueError(f'not a visit label: {label!r}')
    agent, _, k = label.rpartition('#')
    if not agent or not k.isdigit() or int(k) < 1:
        raise ValueError(f'not a visit label: {label!r}')
    return agent, int(k)


def _order(schedule: ScheduleLike) -> Optional[List[Tuple[str, int]]]:
    """The deterministic topological linearisation used by replay (ties by ``(k, agent)``), or None if cyclic."""
    schedule = as_schedule(schedule)
    nodes = {_visit(x) for x in schedule.nodes} | {_visit(x) for e in schedule.edges for x in e}
    succ: Dict[Tuple[str, int], Set[Tuple[str, int]]] = {n: set() for n in nodes}
    indeg = {n: 0 for n in nodes}
    for a, b in schedule.edges:
        u, v = _visit(a), _visit(b)
        if v not in succ[u]:
            succ[u].add(v)
            indeg[v] += 1
    ready = sorted((n for n in nodes if indeg[n] == 0), key=lambda n: (n[1], n[0]))
    out = []
    while ready:
        n = ready.pop(0)
        out.append(n)
        for v in sorted(succ[n], key=lambda n: (n[1], n[0])):
            indeg[v] -= 1
            if indeg[v] == 0:
                ready.append(v)
        ready.sort(key=lambda n: (n[1], n[0]))
    return out if len(out) == len(nodes) else None


STRUCTURAL = ('valid_syntax', 'consistent_nodes', 'acyclic', 'known_agents', 'visit_order', 'valid_acceptance')


def check_schedule(instance: Instance, schedule: ScheduleLike) -> dict:
    """Structural checks (``STRUCTURAL`` keys, plus ``valid`` = all of them) and
    the ``covers_transmissions`` diagnostic."""
    schedule = as_schedule(schedule)
    failed = {k: False for k in STRUCTURAL + ('covers_transmissions', 'valid')}
    try:
        nodes = {_visit(x) for x in schedule.nodes}
        edges = {(_visit(a), _visit(b)) for a, b in schedule.edges}
        acceptance = _visit(schedule.acceptance) if schedule.acceptance is not None else None
        order = _order(schedule)
    except (ValueError, TypeError):
        return failed
    consistent = all(u in nodes and v in nodes for u, v in edges)
    nodes |= {x for e in edges for x in e}
    # Per-agent indices form 1..k, and k-1 reaches k along the edges.
    succ: Dict[Tuple[str, int], Set[Tuple[str, int]]] = {}
    for u, v in edges:
        succ.setdefault(u, set()).add(v)

    def reaches(u, v) -> bool:
        stack, seen = [u], set()
        while stack:
            n = stack.pop()
            for m in succ.get(n, ()):
                if m == v:
                    return True
                if m not in seen:
                    seen.add(m)
                    stack.append(m)
        return False
    per_agent: Dict[str, Set[int]] = {}
    for a, k in nodes:
        per_agent.setdefault(a, set()).add(k)
    visit_order = order is not None and all(
        ks == set(range(1, max(ks) + 1)) and all(reaches((a, k - 1), (a, k)) for k in ks if k > 1)
        for a, ks in per_agent.items())
    answerer = instance.answering_agent
    valid_acceptance = (schedule.answering_agent in (None, answerer)
                        and (acceptance is None or (acceptance in nodes and acceptance[0] == answerer)))
    pairs = {(u[0], v[0]) for u, v in edges}
    required = instance.requirements().exact().transmissions
    out = {'valid_syntax': True, 'consistent_nodes': consistent, 'acyclic': order is not None,
           'known_agents': set(per_agent) <= set(instance.agents), 'visit_order': visit_order,
           'valid_acceptance': valid_acceptance,
           'covers_transmissions': all((t.sender, t.recipient) in pairs for t in required)}
    out['valid'] = all(out[k] for k in STRUCTURAL)
    return out


def replay_schedule(instance: Instance, schedule: ScheduleLike) -> bool:
    """Execute a visit schedule symbolically along one deterministic linearisation.

    Returns False for any structurally invalid schedule (malformed labels,
    edges to undeclared nodes, unknown agents, cycles, per-agent visit gaps or
    reversed per-agent order, an acceptance visit that is not a declared visit
    of the answering agent). Otherwise the visits run in the single sorted
    topological order of :func:`_order` -- not every linearisation of the
    partial order is tried, so success here does not certify the schedule
    under all interleavings. Success: the answering agent holds the query at
    the end of the declared acceptance visit, or, with none declared, after
    the last visit (with no visits at all: iff it holds the query initially).
    """
    from .family import direct_team
    schedule = as_schedule(schedule)
    if not check_schedule(instance, schedule)['valid']:
        return False
    order = _order(schedule)
    acceptance = _visit(schedule.acceptance) if schedule.acceptance is not None else None
    theory, ownership = instance.theory, instance.ownership
    team = direct_team(instance, frozenset())
    held = {a: set(ownership.facts_of(theory, a)) for a in instance.agents}
    sendable = {a: ownership.facts_of(theory, a) | frozenset(s.conclusion for s in instance.local_steps(a))
                for a in instance.agents}
    answerer = instance.answering_agent
    out: Dict[Tuple[str, int], Set[str]] = {}
    for a, b in schedule.edges:
        u, v = _visit(a), _visit(b)
        if u[0] != v[0]:
            out.setdefault(u, set()).add(v[0])
    for agent, k in order:
        steps = team[agent].steps
        changed = True
        while changed:
            changed = False
            for s in steps:
                if s.conclusion not in held[agent] and s.premises <= held[agent]:
                    held[agent].add(s.conclusion)
                    changed = True
        for recipient in out.get((agent, k), ()):
            held[recipient] |= held[agent] & sendable[agent]
        if (agent, k) == acceptance:
            return instance.query in held[answerer]
    return instance.query in held[answerer]


def unroll_trace(trace: Mapping, answerer: str, query: str) -> Optional[Schedule]:
    """Visit schedule read off one successful transcript (claims with premise references).

    Node-preserving: every visit in which an agent made a needed inference or
    sent a needed fact is a node, edges or not (a proof local to the answering
    agent yields ``{answerer#1}`` with no edges). The acceptance visit is the
    one that infers the query, or a separate final visit of the answering agent
    when the query is delivered to it; when the answerer holds the query
    initially the schedule is empty (solved at start). Each agent's visits are
    numbered 1..k in round order and chained by consecutive edges.
    """
    first: Dict[Tuple[str, str], Mapping] = {}
    for c in sorted(trace['claims'], key=lambda c: c['round']):
        if c['kind'] in ('inferred', 'received'):
            first.setdefault((c['agent'], c['atom']), c)
    deliveries: Dict[Tuple[str, str], Mapping] = {}
    for m in sorted((m for m in trace['messages'] if m['delivered_round'] is not None and not m['blocked']),
                    key=lambda m: (m['delivered_round'], m['id'])):
        deliveries.setdefault((m['recipient'], m['atom']), m)
    inferences: Dict[Tuple[str, str], Mapping] = {}
    sends: List[Mapping] = []
    stack, seen = [(answerer, query)], set()
    while stack:
        key = stack.pop()
        if key in seen:
            continue
        seen.add(key)
        claim = first.get(key)
        if claim is None:
            continue  # Initial holding.
        if claim['kind'] == 'inferred':
            if 'premise_refs' not in claim:
                return None  # Premise references are required.
            inferences[key] = claim
            stack.extend((key[0], p) for p in claim['premise_refs'])
        else:
            message = deliveries.get(key)
            if message is None:
                return None
            sends.append(message)
            stack.append((message['sender'], message['atom']))
    rounds: Dict[str, Set[int]] = {}
    for (agent, _), c in inferences.items():
        rounds.setdefault(agent, set()).add(c['round'])
    for m in sends:
        rounds.setdefault(m['sender'], set()).add(m['sent_round'])
    index = {a: {r: i + 1 for i, r in enumerate(sorted(rs))} for a, rs in rounds.items()}
    label = lambda a, r: f'{a}#{index[a][r]}'
    nodes: Set[str] = {label(a, r) for a, rs in rounds.items() for r in rs}
    acceptance: Optional[str] = None
    if (answerer, query) in inferences:
        acceptance = label(answerer, inferences[(answerer, query)]['round'])
    edges: Set[Tuple[str, str]] = set()
    for m in sends:
        users = [label(m['recipient'], c['round']) for (a, _), c in inferences.items()
                 if a == m['recipient'] and m['atom'] in c['premise_refs']]
        if not users and m['recipient'] == answerer and m['atom'] == query:
            # Accepting the delivered query is a visit of its own, after every earlier one.
            last = len(index.get(answerer, {}))
            users = [f'{answerer}#{last + 1}']
            acceptance = users[0]
        for u in users:
            nodes.add(u)
            edges.add((label(m['sender'], m['sent_round']), u))
    for x in list(nodes):
        a, k = _visit(x)
        for j in range(2, k + 1):
            nodes.add(f'{a}#{j}')
            edges.add((f'{a}#{j - 1}', f'{a}#{j}'))
    return Schedule(frozenset(nodes), frozenset(edges), acceptance, answerer)


def trace_unrolled_schedule(session, channels: Iterable[Channel], attempts: int = 3) -> Tuple[Optional[Schedule], int]:
    """Run training episodes on ``channels`` until one succeeds and unroll its transcript.

    Needs transcripts with structured claims and the agents' submitted premise
    references, interventions (to run the given graph), success feedback, and
    the public task (answering agent and query) from the learning view, so the
    session must declare ``prompts``. In this benchmark's access model the
    agents' submitted premise references count as ``proof_references``; the
    learner declares it.
    Returns (schedule or None, executions used).
    """
    access = session.access
    if not (access.transcripts and access.structured_claims and access.proof_references
            and access.rewards and access.exploration_rollouts):
        raise PermissionError('trace unrolling needs transcripts, claims with premise references and success feedback')
    view = session.learning_view()
    episodes = view['episodes']
    used = 0
    for i in range(attempts):
        if session.exploration_used >= session.exploration_budget:
            break
        episode = episodes[i % len(episodes)]
        public = episode if 'query' in episode else None
        record = session.explore(sorted(channels), episode_id=episode.get('episode_id', episode.get('instance_id')))
        used += 1
        if record.get('solved') and public is not None:
            return unroll_trace(record['trace'], public['answering_agent'], public['query']), used
    return None, used
