"""Structure of a team that holds without any case: keys and the description graph.

Two things a release needs to know about a family before any case is drawn:

:func:`structure_key`
    A hash of the family that is invariant under renaming agents, predicates,
    skills and individuals. Two families with the same key are, for every
    purpose of the benchmark, the same task under different names, so a
    release keeps at most one family per key and its datasets share no key.
    The key is a Weisfeiler--Leman colour refinement of the family's typed
    graph (agents, predicates, skills, ownership, placement, case-space roles,
    query); equal keys are necessary for isomorphism and, at this size,
    almost always sufficient. Merging the rare non-isomorphic collision only
    makes the release smaller, never leaks a task between datasets.

:func:`description_graph`
    The channels that the team's *description* alone implies, read off the
    skills and the data placement without any case: walk back from the query
    through the skills whose conclusion is needed, and connect every producer
    of a needed premise to the agent whose skill consumes it. This is what an
    orchestrator that sees only the skills can know. On a channel-invariant
    family whose relevant evidence all occurs in some admissible case it
    coincides with E*_Omega; the release checks this per family
    (``description_determined``) and admits into the family datasets only
    families where it holds, so the skills-only design task has the same
    target as the case-space task.
"""
from __future__ import annotations

import hashlib
import json
from collections import defaultdict
from typing import Dict, FrozenSet, Iterable, List, Set, Tuple

from ..generation.families import FamilySpec
from ..logics.operational_el import patterns

Edge = Tuple[str, str]


def _h(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':')).encode()).hexdigest()[:20]


def structure_key(spec: FamilySpec, rounds: int = 6) -> str:
    """A renaming-invariant hash of the whole family (team, case space, query)."""
    team = spec.team
    nodes: Dict[tuple, list] = {}
    edges: List[Tuple[tuple, tuple, str]] = []
    required = {a.predicate for a in spec.required}
    optional = {a.predicate for a in spec.optional}
    choice = {}
    for k, slot in enumerate(spec.choices):
        for j, option in enumerate(slot):
            for a in option:
                choice[a.predicate] = len(slot)
    for a in team.agents:
        nodes[('agent', a)] = ['agent', a == spec.answering_agent]
    predicates: Dict[str, int] = {}
    for skill in team.tbox:
        node = ('skill', skill.axiom_id)
        nodes[node] = ['skill', type(skill).__name__]
        edges.append((node, ('agent', team.owner_t[skill.axiom_id]), 'owner'))
        before, after = patterns(skill)
        variables = {}
        for pos, atom_ in enumerate(before):
            predicates[atom_.predicate] = atom_.arity
            # Variables are typed by first appearance: X is the subject, Y.. fillers.
            shape = [variables.setdefault(t.name, len(variables)) for t in atom_.terms]
            edges.append((node, ('pred', atom_.predicate), 'lhs:' + ','.join(map(str, shape))))
        for atom_ in after:
            predicates[atom_.predicate] = atom_.arity
            edges.append((node, ('pred', atom_.predicate), 'rhs'))
    for p in team.placement:
        predicates.setdefault(p, 1)
    for a in (*spec.required, *spec.optional, spec.query):
        predicates.setdefault(a.predicate, a.arity)
    for p, arity in predicates.items():
        nodes[('pred', p)] = ['pred', arity, p in required, p in optional, choice.get(p, 0),
                              p == spec.query.predicate]
    for p, agent in team.placement.items():
        edges.append((('pred', p), ('agent', agent), 'placed'))
    # Choice bundles: atoms of one option are linked, options of one slot are siblings.
    for k, slot in enumerate(spec.choices):
        slot_node = ('slot', k)
        nodes[slot_node] = ['slot', len(slot)]
        for j, option in enumerate(slot):
            opt = ('option', k, j)
            nodes[opt] = ['option', len(option)]
            edges.append((slot_node, opt, 'option'))
            for a in option:
                edges.append((opt, ('pred', a.predicate), 'atom:' + str(a.arity)))
    neighbours = defaultdict(list)
    for u, v, label in edges:
        neighbours[u].append(('>' + label, v))
        neighbours[v].append(('<' + label, u))
    colour = {n: _h(label) for n, label in nodes.items()}
    for _ in range(rounds):
        colour = {n: _h([colour[n], sorted([t, colour[v]] for t, v in neighbours[n])]) for n in nodes}
    return _h(sorted(colour.values()))


def description_graph(spec: FamilySpec) -> FrozenSet[Edge]:
    """Channels implied by the skills and the placement alone (no case)."""
    team = spec.team
    needed: Set[str] = {spec.query.predicate}
    relevant = []
    changed = True
    rules = [(skill, *patterns(skill)) for skill in team.tbox]
    while changed:
        changed = False
        for skill, before, after in rules:
            if skill in relevant or not any(a.predicate in needed for a in after):
                continue
            relevant.append(skill)
            needed.update(a.predicate for a in before)
            changed = True
    producers: Dict[str, Set[str]] = defaultdict(set)
    for p, agent in team.placement.items():
        producers[p].add(agent)
    for skill in relevant:
        for a in patterns(skill)[1]:
            producers[a.predicate].add(team.owner_t[skill.axiom_id])
    channels = set()
    for skill in relevant:
        consumer = team.owner_t[skill.axiom_id]
        for a in patterns(skill)[0]:
            channels.update((i, consumer) for i in producers[a.predicate] if i != consumer)
    channels.update((i, spec.answering_agent) for i in producers[spec.query.predicate]
                    if i != spec.answering_agent)
    return frozenset(channels)


def skeleton(spec: FamilySpec) -> Dict[str, int]:
    """Size measures of the team that need no certificate."""
    return {'agents': len(spec.team.agents), 'skills': len(spec.team.tbox),
            'predicates': len({a.predicate for s in spec.team.tbox for side in patterns(s) for a in side}
                              | set(spec.team.placement)),
            'choice_slots': len(spec.choices), 'optional_facts': len(spec.optional),
            'admissible_cases': spec.size}


def is_acyclic(edges: Iterable[Edge]) -> bool:
    adjacency = defaultdict(list)
    for i, j in edges:
        adjacency[i].append(j)
    state: Dict[str, int] = {}

    def visit(a) -> bool:
        state[a] = 1
        for b in adjacency[a]:
            if state.get(b) == 1 or (b not in state and not visit(b)):
                return False
        state[a] = 2
        return True
    return all(state.get(a) == 2 or visit(a) for a in list(adjacency))
