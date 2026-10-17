"""Finite operational EL for distributed ABox reasoning.

Supported: named concepts, conjunction, existential restrictions on the left,
conjunctive named conclusions, and role inclusions. No existential witnesses,
Top/bottom, equality, negation, or recursive ground programs (checked on the
full ground program, dormant rules included). Unsupported input
is rejected, never silently approximated as full OWL 2 EL.

All ground capabilities are retained for execution, including ones whose
premises are absent. Only the evaluator's provenance record uses fired steps.
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Mapping, Sequence, Tuple, Union

from ..core.instance import Instance
from ..core.normal import DerivationStep, NormalTheory, SourceItem
from ..core.terms import Atom, atom, var
from ..partition.ownership import Ownership
from ..topology.protocol import Protocol
from .el import And, Concept, Exists, Name, Subsumption
from .horn import HORN, HornFact, HornRule, HornTheory

VERSION = 'el-forward-v1'


def digest(value: Any) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     ensure_ascii=False).encode()).hexdigest()


def name_ok(value: str) -> None:
    if not isinstance(value, str) or not re.fullmatch(r'[A-Za-z_][A-Za-z_0-9]*', value):
        raise ValueError('identifiers must match [A-Za-z_][A-Za-z_0-9]*')


def atom_document(a: Atom) -> dict:
    return {'predicate': a.predicate, 'terms': [t.name for t in a.terms]}


def read_atom(value: Mapping[str, Any]) -> Atom:
    return atom(value['predicate'], *value['terms'])


def concept_document(c: Concept) -> dict:
    if isinstance(c, Name):
        return {'kind': 'name', 'name': c.name}
    if isinstance(c, And):
        return {'kind': 'and', 'items': [concept_document(x) for x in c.conjuncts]}
    if isinstance(c, Exists):
        return {'kind': 'exists', 'role': c.role, 'filler': concept_document(c.filler)}
    raise ValueError('unsupported concept in the finite operational EL fragment')


def read_concept(d: Mapping[str, Any]) -> Concept:
    if d['kind'] == 'name':
        return Name(d['name'])
    if d['kind'] == 'and':
        return And(tuple(read_concept(x) for x in d['items']))
    if d['kind'] == 'exists':
        return Exists(d['role'], read_concept(d['filler']))
    raise ValueError('unknown concept kind')


@dataclass(frozen=True)
class RoleInclusion:
    axiom_id: str
    sub: str
    sup: str

    def render(self) -> str:
        return '{} <= {}'.format(self.sub, self.sup)


Skill = Union[Subsumption, RoleInclusion]


def skill_document(skill: Skill) -> dict:
    if isinstance(skill, RoleInclusion):
        return {'id': skill.axiom_id, 'kind': 'role', 'sub': skill.sub, 'sup': skill.sup}
    return {'id': skill.axiom_id, 'kind': 'gci',
            'lhs': concept_document(skill.lhs), 'rhs': concept_document(skill.rhs)}


def read_skill(d: Mapping[str, Any]) -> Skill:
    if d['kind'] == 'role':
        return RoleInclusion(d['id'], d['sub'], d['sup'])
    if d['kind'] == 'gci':
        return Subsumption(d['id'], read_concept(d['lhs']), read_concept(d['rhs']))
    raise ValueError('unknown skill kind')


def patterns(skill: Skill) -> Tuple[Tuple[Atom, ...], Tuple[Atom, ...]]:
    """The schema's premises and conclusions, independent of episode facts."""
    x = var('X')
    if isinstance(skill, RoleInclusion):
        name_ok(skill.sub)
        name_ok(skill.sup)
        y = var('Y')
        return (atom(skill.sub, x, y),), (atom(skill.sup, x, y),)
    counter = itertools.count()

    def lhs(c: Concept, subject) -> list:
        if isinstance(c, Name):
            name_ok(c.name)
            return [atom(c.name, subject)]
        if isinstance(c, And):
            return [p for item in c.conjuncts for p in lhs(item, subject)]
        if isinstance(c, Exists):
            name_ok(c.role)
            other = var('Y{}'.format(next(counter)))
            return [atom(c.role, subject, other)] + lhs(c.filler, other)
        raise ValueError('unsupported left-hand concept')

    def rhs(c: Concept) -> list:
        if isinstance(c, Name):
            name_ok(c.name)
            return [atom(c.name, x)]
        if isinstance(c, And):
            return [p for item in c.conjuncts for p in rhs(item)]
        raise ValueError('only named/conjunctive conclusions are supported; no witnesses')

    return tuple(dict.fromkeys(lhs(skill.lhs, x))), tuple(dict.fromkeys(rhs(skill.rhs)))


@dataclass(frozen=True)
class TeamSpec:
    agents: Tuple[str, ...]
    tbox: Tuple[Skill, ...]
    owner_t: Mapping[str, str]
    placement: Mapping[str, str]
    protocol: Protocol = Protocol()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'agents', tuple(self.agents))
        object.__setattr__(self, 'tbox', tuple(self.tbox))
        object.__setattr__(self, 'owner_t', MappingProxyType(dict(self.owner_t)))
        object.__setattr__(self, 'placement', MappingProxyType(dict(self.placement)))
        if not self.agents or len(set(self.agents)) != len(self.agents):
            raise ValueError('team needs distinct agents')
        for a in self.agents:
            name_ok(a)
        ids = [s.axiom_id for s in self.tbox]
        if len(ids) != len(set(ids)) or set(ids) != set(self.owner_t):
            raise ValueError('every distinct TBox source must have exactly one owner')
        for sid in ids:
            name_ok(sid)
            if sid.startswith(('fact_', 'ground_')):
                raise ValueError('fact_ and ground_ source prefixes are reserved for compilation')
        if any(a not in self.agents for a in (*self.owner_t.values(), *self.placement.values())):
            raise ValueError('unknown capability or data owner')
        if self.protocol != Protocol():
            raise ValueError('invariant benchmark requires the exact checked direct protocol')
        signatures = {}
        for skill in self.tbox:
            before, after = patterns(skill)
            for a in (*before, *after):
                if a.predicate in signatures and signatures[a.predicate] != a.arity:
                    raise ValueError('concept and role namespaces must be disjoint')
                signatures[a.predicate] = a.arity
        for predicate in self.placement:
            name_ok(predicate)

    def to_document(self) -> dict:
        return {'version': VERSION, 'agents': list(self.agents),
                'tbox': [skill_document(s) for s in self.tbox],
                'owner_t': dict(self.owner_t), 'placement': dict(self.placement),
                'protocol': {'checked': True, 'relays': False, 'bundles': False}}

    @classmethod
    def from_document(cls, d: Mapping[str, Any]) -> 'TeamSpec':
        if d['version'] != VERSION or d['protocol'] != {
                'checked': True, 'relays': False, 'bundles': False}:
            raise ValueError('unsupported team version or protocol')
        return cls(tuple(d['agents']), tuple(read_skill(s) for s in d['tbox']),
                   d['owner_t'], d['placement'])

    @property
    def fingerprint(self) -> str:
        return digest(self.to_document())

    def skill_view(self, agent: str) -> Tuple[str, ...]:
        if agent not in self.agents:
            raise KeyError(agent)
        return tuple(sorted(s.render() for s in self.tbox if self.owner_t[s.axiom_id] == agent))


def compile_episode(team: TeamSpec, abox: Sequence[Atom], query: Atom,
                    answering_agent: str, instance_id: str = 'episode',
                    domain: Sequence[str] = (), max_groundings: int = 100000,
                    metadata: Mapping[str, Any] | None = None) -> Instance:
    """Compile the whole local theory, without filtering it to query support.

    Every TBox skill is grounded over the episode domain, and the complete
    ground program must be acyclic (``atom_ranking``): a cycle among dormant
    groundings that never fire, e.g. ``A <-> B`` with neither asserted, is
    still rejected. This implementation restriction is stronger than the
    nonrecursiveness the theory needs for the fired record or query slice.
    """
    abox = tuple(abox)
    if len(set(abox)) != len(abox):
        raise ValueError('duplicate ABox assertion')
    signatures = {}
    for skill in team.tbox:
        pre, post = patterns(skill)
        for a in (*pre, *post):
            signatures[a.predicate] = a.arity
    for a in (*abox, query):
        name_ok(a.predicate)
        if not a.is_ground or a.arity not in (1, 2):
            raise ValueError('ABox assertions must be ground concepts or roles')
        for t in a.terms:
            name_ok(t.name)
        if a.predicate in signatures and signatures[a.predicate] != a.arity:
            raise ValueError('predicate arity disagrees with the TBox')
        signatures[a.predicate] = a.arity
    if query.arity != 1:
        raise ValueError('the query must be a concept assertion')
    individuals = tuple(sorted(set(domain) | {t.name for a in (*abox, query) for t in a.terms}))
    for name in individuals:
        name_ok(name)
    facts = []
    owners = dict(team.owner_t)
    for a in sorted(abox, key=str):
        if a.predicate not in team.placement:
            raise ValueError('no placement policy for {}'.format(a.predicate))
        sid = 'fact_' + digest(atom_document(a))
        owners[sid] = team.placement[a.predicate]
        facts.append(HornFact(sid, a))
    rules = []
    parents = {}
    for skill in team.tbox:
        pre, post = patterns(skill)
        variables = sorted({v for a in (*pre, *post) for v in a.variables})
        count = len(individuals) ** len(variables) * len(post)
        if count + len(rules) > max_groundings:
            raise ValueError('complete grounding exceeds max_groundings; no truncation allowed')
        for values in itertools.product(individuals, repeat=len(variables)):
            theta = {v: atom('_', value).terms[0] for v, value in zip(variables, values)}
            body = tuple(dict.fromkeys(a.substitute(theta) for a in pre))
            for conclusion in post:
                head = conclusion.substitute(theta)
                sid = 'ground_' + digest([skill.axiom_id, [atom_document(a) for a in body],
                                          atom_document(head)])
                parents[sid] = skill.axiom_id
                rules.append(HornRule(sid, body, head))
    source = HornTheory(tuple(facts), tuple(rules), name=instance_id)
    fired = HORN.compile(source)  # Also rejects recursion before provenance extraction.
    sources = dict(fired.sources)
    for sid, parent in parents.items():
        item = sources[sid]
        sources[sid] = SourceItem(sid, 'rule', item.display, item.payload, parent=parent)
    for skill in team.tbox:
        sources[skill.axiom_id] = SourceItem(skill.axiom_id, 'axiom', skill.render(), skill)
    normal = NormalTheory(fired.facts, fired.steps, sources, fired.fact_source,
                          logic=VERSION, notes=fired.notes)
    licenses = tuple(DerivationStep('license_' + r.rule_id, frozenset(r.premises),
                                    r.conclusion, r.rule_id) for r in rules)
    return Instance(normal, Ownership(team.agents, owners, answering_agent), query,
                    protocol=team.protocol, instance_id=instance_id, source=source,
                    metadata=metadata, licensed_steps=licenses)
