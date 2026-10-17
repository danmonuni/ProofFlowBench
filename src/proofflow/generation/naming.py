"""Coherent domain names for a generated family, chosen by a language model.

:mod:`~proofflow.generation.skins` names a family from fixed word pools typed
by structural role: cheap and deterministic, but the rules it produces pair
words at random ("anything with an irregular culture is a renal memo"). A
*naming* instead shows a namer the family's structure -- every rule with its
owner, which concepts are case evidence, intermediate findings, the decision
or irrelevant notes, who receives which data, and the case space -- under
neutral placeholders (``C1``, ``R1``, ``A1``, ``I1``), and asks for one domain
and one name per placeholder such that each rule reads as a sensible inference
of that domain.

The namer is anything that turns :func:`naming_prompt` into JSON: an LLM
through :class:`NamingClient` (any :class:`~proofflow.flavor.generative.LLMClient`),
or answers written offline from exported prompts. Either way the answer goes through the same
checks, which are what make the result usable as a benchmark condition:

* :func:`parse_naming`: every placeholder named exactly once, names are
  identifiers of the right shape (concepts ``UpperCamel``, relations
  ``lowerCamel`` starting with a verb such as ``has``, agents ``UpperCamel``,
  individuals lower case), and the renaming is injective;
* :func:`~proofflow.generation.skins.check_skin`: the renamed family is
  recertified, its channels are the source's under the agent renaming, and the
  ``symbolic`` and ``discursive`` presentations still parse back exactly.

Nothing checks that the rules are *true* of the domain: a naming is judged
coherent by its author, not verified, and is reported as such. The certified
labels never depend on it.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Dict, Mapping, Optional, Sequence, Tuple

from ..logics.el import And, Exists, Name
from ..logics.operational_el import RoleInclusion
from .families import FamilySpec
from .skins import SkinnedFamily, check_skin, rename_family, structural_roles

NAMING_VERSION = 'naming-v1'

NAMING_SYSTEM = (
    "You name the parts of a formal reasoning exercise so that it reads as a coherent case-handling "
    "procedure in one real-world domain. You are given rules over placeholder names and must return "
    "only a JSON object mapping every placeholder to a name. Do not change the structure; only name it."
)

ROLE_HELP = {
    'goal': 'the decision the team must reach about the case',
    'evidence': 'an observation that can be part of a case',
    'noise': 'an observation that can be part of a case but that no rule uses',
    'assessment': 'a conclusion that directly feeds the decision',
    'finding': 'an intermediate conclusion',
    'note': 'a conclusion that no route to the decision uses',
    'relation': 'a relation between two individuals',
}

_CONCEPT = re.compile(r'^[A-Z][A-Za-z]{1,40}$')
_RELATION = re.compile(r'^[a-z]+[A-Z][A-Za-z]{0,40}$')
_AGENT = re.compile(r'^[A-Z][A-Za-z]{1,40}$')
_INDIVIDUAL = re.compile(r'^[a-z][a-z0-9]{1,20}$')
_RESERVED = {'a', 'an', 'the', 'is', 'has', 'and', 'or', 'not', 'some', 'something', 'anything'}


@dataclass(frozen=True)
class Placeholders:
    """The neutral ids a namer sees, and the family names they stand for."""

    concepts: Mapping[str, str]      # 'C1' -> predicate
    relations: Mapping[str, str]     # 'R1' -> predicate
    agents: Mapping[str, str]        # 'A1' -> agent
    individuals: Mapping[str, str]   # 'I1' -> individual


def placeholders(spec: FamilySpec) -> Placeholders:
    roles = structural_roles(spec)
    order = ('goal', 'assessment', 'finding', 'evidence', 'noise', 'note')
    concepts = sorted((p for p, r in roles.items() if r != 'relation'),
                      key=lambda p: (order.index(roles[p]) if roles[p] in order else 9, p))
    relations = sorted(p for p, r in roles.items() if r == 'relation')
    individuals = sorted(spec.domain, key=lambda x: (x != 'case', x))
    return Placeholders({f'C{i + 1}': p for i, p in enumerate(concepts)},
                        {f'R{i + 1}': p for i, p in enumerate(relations)},
                        {f'A{i + 1}': a for i, a in enumerate(sorted(spec.team.agents))},
                        {f'I{i + 1}': x for i, x in enumerate(individuals)})


def _concept_text(c, ids: Mapping[str, str]) -> str:
    if isinstance(c, Name):
        return ids[c.name]
    if isinstance(c, And):
        return ' and '.join(_concept_text(x, ids) for x in c.conjuncts)
    if isinstance(c, Exists):
        inner = _concept_text(c.filler, ids)
        return f'{ids[c.role]} some ({inner})' if isinstance(c.filler, And) else f'{ids[c.role]} some {inner}'
    raise ValueError('unsupported concept')


def naming_prompt(spec: FamilySpec, domain_hint: Optional[str] = None) -> Tuple[str, Placeholders]:
    """The prompt a namer answers, and the placeholder table it refers to."""
    ph = placeholders(spec)
    roles = structural_roles(spec)
    ids = {v: k for table in (ph.concepts, ph.relations, ph.agents, ph.individuals) for k, v in table.items()}
    lines = ['A team of agents handles cases. Every rule below is owned by one agent, who alone applies it.',
             '"X <= Y" means: anything that is X is also Y. "R some X" means: has an R that is X.', '',
             'Concepts (properties of one individual):']
    lines += [f'  {k}: {ROLE_HELP[roles[p]]}' for k, p in ph.concepts.items()]
    if ph.relations:
        lines.append('Relations (between two individuals):')
        lines += [f'  {k}' for k in ph.relations]
    lines.append('Agents and their rules:')
    for k, a in ph.agents.items():
        owned = [s for s in spec.team.tbox if spec.team.owner_t[s.axiom_id] == a]
        rules = []
        for s in owned:
            if isinstance(s, RoleInclusion):
                rules.append(f'{ids[s.sub]} <= {ids[s.sup]}')
            else:
                rules.append(f'{_concept_text(s.lhs, ids)} <= {_concept_text(s.rhs, ids)}')
        data = sorted(ids[p] for p, owner in spec.team.placement.items() if owner == a)
        lines.append(f'  {k}: ' + ('; '.join(rules) if rules else 'no rules'))
        if data:
            lines.append(f'      receives case data about: {", ".join(data)}')
    fact = lambda at: '{}({})'.format(ids[at.predicate], ', '.join(ids[t.name] for t in at.terms))
    lines.append('Cases: individuals ' + ', '.join(ph.individuals)
                 + (f' ({ids["case"]} is the case being decided)' if 'case' in spec.domain else ''))
    if spec.required:
        lines.append('  every case contains: ' + ', '.join(map(fact, spec.required)))
    for i, slot in enumerate(spec.choices, 1):
        lines.append(f'  choice {i}, exactly one of: ' + ' | '.join(' and '.join(map(fact, o)) for o in slot))
    if spec.optional:
        lines.append('  optionally, any of: ' + ', '.join(map(fact, spec.optional)))
    lines.append(f'Decision: {ids[spec.answering_agent]} must decide whether '
                 f'{fact(spec.query)} holds.')
    lines += ['', 'Choose ONE realistic domain (e.g. a hospital ward, a customs office, a bank, an airline '
              'maintenance base, a software incident team, a court, a farm) in which this procedure could exist'
              + (f' (preferably: {domain_hint})' if domain_hint else '') + '. Name every placeholder so that '
              'each rule reads as a sensible inference in that domain, agents are units or roles of that '
              'domain, and individuals are the kinds of entity involved.',
              'Name format: concepts UpperCamelCase (an observation may start with Has, e.g. HasCrackedSeal; '
              'otherwise a noun phrase or adjective, e.g. QuarantineCase, Defective); relations lowerCamelCase '
              'starting with a verb (hasPart, ownedBy, shippedVia); agents UpperCamelCase (QualityLab); '
              'individuals one lower-case word (shipment, valve). Letters only, all names distinct, at most '
              'four words each.',
              'Reply with JSON only: {"domain": "...", "setting": "one sentence", "names": {"C1": "...", ...}} '
              'covering every placeholder above (C, R, A and I).']
    return '\n'.join(lines), ph


class NamingError(ValueError):
    pass


def parse_naming(text: str, ph: Placeholders) -> Tuple[str, str, Dict[str, str], Dict[str, str], Dict[str, str]]:
    """``(domain, setting, predicates, agents, individuals)`` from a namer's reply, or NamingError."""
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        raise NamingError('no JSON object in the reply')
    try:
        doc = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise NamingError(f'invalid JSON: {exc}') from None
    names = doc.get('names')
    if not isinstance(names, dict):
        raise NamingError('missing "names" object')
    expected = {**ph.concepts, **ph.relations, **ph.agents, **ph.individuals}
    missing = sorted(set(expected) - set(names), key=lambda k: (k[0], int(k[1:])))
    extra = sorted(set(names) - set(expected))
    if missing or extra:
        raise NamingError(f'placeholders missing {missing} or unknown {extra}')
    problems = []
    for table, pattern, what in ((ph.concepts, _CONCEPT, 'concept'), (ph.relations, _RELATION, 'relation'),
                                 (ph.agents, _AGENT, 'agent'), (ph.individuals, _INDIVIDUAL, 'individual')):
        for k in table:
            v = names[k]
            if not isinstance(v, str) or not pattern.match(v) or v.lower() in _RESERVED:
                problems.append(f'{k}={v!r} is not a valid {what} name')
    values = [str(v).lower() for v in names.values()]
    dups = sorted({v for v in values if values.count(v) > 1})
    if dups:
        problems.append(f'names used twice (case-insensitive): {dups}')
    if problems:
        raise NamingError('; '.join(problems))
    predicates = {p: names[k] for k, p in {**ph.concepts, **ph.relations}.items()}
    agents = {a: names[k] for k, a in ph.agents.items()}
    individuals = {x: names[k] for k, x in ph.individuals.items()}
    return str(doc.get('domain', '')).strip(), str(doc.get('setting', '')).strip(), predicates, agents, individuals


@dataclass(frozen=True)
class NamedFamily:
    """A family renamed by a namer, with the checks passed and the provenance kept."""

    skinned: SkinnedFamily
    setting: str
    namer: str
    prompt: str
    response: str
    usage: Optional[Mapping] = None
    version: str = NAMING_VERSION

    @property
    def spec(self) -> FamilySpec:
        return self.skinned.spec

    def to_document(self) -> dict:
        return {**self.skinned.to_document(), 'setting': self.setting, 'namer': self.namer,
                'prompt': self.prompt, 'response': self.response,
                'usage': dict(self.usage) if self.usage else None, 'version': self.version,
                'status': 'coherence judged by the namer, not verified; labels recertified'}


def apply_naming(spec: FamilySpec, response: str, prompt: str, ph: Placeholders, namer: str,
                 source_certificate=None, usage=None) -> NamedFamily:
    """Parse, rename and check one reply; raises NamingError or ValueError on failure."""
    domain, setting, predicates, agents, individuals = parse_naming(response, ph)
    renamed = rename_family(spec, predicates, agents, individuals, spec.name + '-named')
    skinned = SkinnedFamily(renamed, spec.fingerprint, domain or 'unspecified', 0, predicates, agents,
                            individuals, structural_roles(spec))
    try:
        check_skin(skinned, source_certificate)
    except Exception as exc:  # render collisions, changed certificate
        raise NamingError(f'renamed family fails its checks: {exc}') from None
    return NamedFamily(skinned, setting, namer, prompt, response, usage)


class NamingClient:
    """Name families with a language model, retrying with the error on a failed check."""

    def __init__(self, client, model: str, retries: int = 2, max_tokens: int = 2048) -> None:
        self.client = client
        self.model = model
        self.retries = retries
        self.max_tokens = max_tokens

    def name(self, spec: FamilySpec, source_certificate=None, domain_hint: Optional[str] = None) -> NamedFamily:
        prompt, ph = naming_prompt(spec, domain_hint)
        ask, last = prompt, None
        for _ in range(self.retries + 1):
            self.client.last_usage = None
            reply = self.client.complete(ask, system=NAMING_SYSTEM, max_tokens=self.max_tokens)
            try:
                return apply_naming(spec, reply, prompt, ph, self.model, source_certificate,
                                    getattr(self.client, 'last_usage', None))
            except NamingError as exc:
                last = exc
                ask = f'{prompt}\n\nYour previous reply was rejected: {exc}\nReply again with corrected JSON.'
        raise NamingError(f'no valid naming after {self.retries + 1} attempts: {last}')
