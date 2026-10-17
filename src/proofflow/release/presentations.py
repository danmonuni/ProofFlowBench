"""The three presentations of a record, and the compiler that names a family.

Every record of a release carries its own presentation mapping: for each
predicate an ``abstract`` nonce word, a ``symbolic`` identifier and a
``discursive`` English phrase; for each agent and individual an abstract and a
named form. The views an orchestrator reads (skills, data, case space or case,
query) are rendered from it and stored as well, so a reader of the dataset
needs no code to see what a model is shown.

The abstract mapping is computed (seeded nonce words). The symbolic and
discursive mappings come from one *naming*: a reply, in JSON, to
:func:`naming_prompt`, which shows the family under neutral placeholders
(``C1``, ``R1``, ``A1``, ``I1``) together with the release's flavor
directives. The reply gives, per concept, the English predicate a sentence
would use ("has a cracked seal", "is a recall candidate"), per relation the
phrase that links two individuals ("is supplied by"), and names for agents
and individuals. The symbolic identifier is *derived* from the phrase
(``HasCrackedSeal``, ``RecallCandidate``, ``isSuppliedBy``), so the two named
presentations say the same thing by construction.

Who writes the reply is open (an optional ``namer`` note records it):

* answers to exported prompts written offline, which is how the released
  datasets were compiled (``proofflow release export`` / ``import``);
* a language model through :class:`PresentationCompiler` and any
  :class:`~proofflow.flavor.generative.LLMClient`
  (``proofflow release compile --model ...``), for users who want to rename a
  release, or name a new one, at scale.

A fourth view, ``shuffled``, is a control computed from the naming: the
symbolic identifiers permuted at random within the record (concepts among
concepts, relations among relations, agents among agents, individuals among
individuals), in the symbolic syntax. It has the words of the domain but not
their sense, so it separates what real words add over nonce words (abstract
against shuffled) from what words that fit the structure add (shuffled
against symbolic). See :func:`shuffle_naming`.

Either way the reply passes the same checks before it enters a record:
every placeholder named once, phrases and names well formed and distinct,
the renamed family recertified with the same channels (the same case's
channels for an instance record), and the exact render/parse round trip of
the symbolic and discursive presentations. Nothing checks that a rule is
*true* of its domain; a naming is coherent by its author's judgement.
"""
from __future__ import annotations

import json
import random
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.terms import Atom
from ..generation.families import FamilySpec, FamilyViolation, certify, check_case
from ..generation.naming import ROLE_HELP, Placeholders, _concept_text, placeholders
from ..generation.skins import rename_family, renamed_mask, structural_roles
from ..logics.operational_el import RoleInclusion
from .directives import FlavorDirectives

PRESENTATION_VERSION = 'presentation-v2'
PRESENTATIONS = ('abstract', 'symbolic', 'discursive', 'shuffled')

SYSTEM = ("You give a formal reasoning exercise the words of one real-world domain, so that it reads as a "
          "coherent case-handling procedure. You never change its structure; you only name its parts. "
          "Reply with one JSON object and nothing else.")

_ARTICLES = ('a', 'an', 'the')
_PHRASE = re.compile(r'^[a-z]+( [a-z]+){0,6}$')
_AGENT = re.compile(r'^[A-Z][A-Za-z]{1,40}$')
#: An individual is one lower-case word (shipment, valve) or a short tag
#: (B1), the latter where a word would repeat its relation ("has a boiler B1").
_INDIVIDUAL = re.compile(r'^([a-z]{2,20}|[A-Z][0-9]{1,3})$')
_RESERVED = {'a', 'an', 'the', 'is', 'has', 'and', 'or', 'not', 'some', 'something', 'anything', 'that',
             'if', 'then', 'whenever', 'it', 'thing', 'else'}


class PresentationError(ValueError):
    """A naming reply that cannot be used; the message says why."""


# -- names derived from phrases ---------------------------------------------


def _words(phrase: str) -> List[str]:
    return [w for w in phrase.split() if w not in _ARTICLES]


def concept_identifier(phrase: str) -> str:
    """``has a cracked seal`` -> ``HasCrackedSeal``; ``is a recall candidate`` -> ``RecallCandidate``."""
    words = _words(phrase)
    if len(words) > 1 and words[0] == 'is':
        words = words[1:]
    return ''.join(w.capitalize() for w in words)


def relation_identifier(phrase: str) -> str:
    """``is supplied by`` -> ``isSuppliedBy``; ``has a part`` -> ``hasPart``."""
    words = _words(phrase)
    return words[0] + ''.join(w.capitalize() for w in words[1:])


def _verb_first(phrase: str) -> bool:
    first = phrase.split()[0]
    return (first in ('is', 'has', 'was', 'were', 'are', 'must', 'should', 'may', 'can', 'cannot')
            or (first.endswith('s') and not first.endswith('ss')) or first.endswith('ed'))


# -- the prompt ---------------------------------------------------------------


def naming_prompt(spec: FamilySpec, directives: FlavorDirectives = FlavorDirectives(),
                  domain_key: Optional[str] = None) -> Tuple[str, Placeholders]:
    """The prompt a namer answers, and the placeholder table it refers to."""
    ph = placeholders(spec)
    roles = structural_roles(spec)
    ids = {v: k for table in (ph.concepts, ph.relations, ph.agents, ph.individuals) for k, v in table.items()}
    lines = ['A team of agents handles cases. Every rule below is owned by one agent, who alone applies it.',
             '"X <= Y" means: anything that is X is also Y. "R some X" means: has an R that is X.', '',
             'Concepts (properties of one individual):']
    lines += ['  {}: {}'.format(k, ROLE_HELP[roles[p]]) for k, p in ph.concepts.items()]
    if ph.relations:
        lines.append('Relations (between two individuals):')
        lines += ['  {}'.format(k) for k in ph.relations]
    lines.append('Agents and their rules:')
    for k, a in ph.agents.items():
        owned = [s for s in spec.team.tbox if spec.team.owner_t[s.axiom_id] == a]
        rules = []
        for s in owned:
            if isinstance(s, RoleInclusion):
                rules.append('{} <= {}'.format(ids[s.sub], ids[s.sup]))
            else:
                rules.append('{} <= {}'.format(_concept_text(s.lhs, ids), _concept_text(s.rhs, ids)))
        data = sorted((ids[p] for p, owner in spec.team.placement.items() if owner == a),
                      key=lambda k: (k[0], int(k[1:])))
        lines.append('  {}: '.format(k) + ('; '.join(rules) if rules else 'no rules'))
        if data:
            lines.append('      receives case data about: {}'.format(', '.join(data)))
    fact = lambda at: '{}({})'.format(ids[at.predicate], ', '.join(ids[t.name] for t in at.terms))
    lines.append('Cases: individuals ' + ', '.join(ph.individuals)
                 + (' ({} is the case being decided)'.format(ids['case']) if 'case' in spec.domain else ''))
    if spec.required:
        lines.append('  every case contains: ' + ', '.join(map(fact, spec.required)))
    for i, slot in enumerate(spec.choices, 1):
        lines.append('  choice {}, exactly one of: '.format(i) + ' | '.join(' and '.join(map(fact, o)) for o in slot))
    if spec.optional:
        lines.append('  optionally, any of: ' + ', '.join(map(fact, spec.optional)))
    lines.append('Decision: {} must decide whether {} holds.'.format(ids[spec.answering_agent], fact(spec.query)))
    lines += ['', *directives.instructions(domain_key), '',
              'Name every placeholder so that each rule reads as a sensible inference of the domain.',
              'Concepts: the English predicate said of one individual, lower case, as it follows the '
              'individual\'s name: "is grounded", "is a recall candidate", "has a cracked seal", '
              '"needs an engine change". Start with a verb (is, has, needs, shows, ...); at most seven words, '
              'letters and spaces only. The decision and the conclusions read as judgements, the observations '
              'as things a case record can state.',
              'Relations: the phrase that links two individuals as in "<first> PHRASE <second>": '
              '"has part", "is supplied by", "was referred by". Start with a verb. A relation that occurs in '
              'a relation rule ("R2 <= R1") must be a verb phrase ("is fed by", "draws power from"), not '
              '"has a ..." or another verb followed by an article.',
              'Agents: UpperCamelCase names. Individuals: one lower-case word each (shipment, valve), or a '
              'short tag (B1) where the word would repeat the relation that links it ("premises has a boiler '
              'B1", not "premises has a boiler boiler").',
              'Symbolic names are derived from the phrases by dropping "a", "an", "the" and a leading "is" '
              '("has a cracked seal" -> HasCrackedSeal, "is supplied by" -> isSuppliedBy), so these must stay '
              'distinct; all agent and individual names must be distinct too.',
              'Reply with JSON only: {"domain": "...", "setting": "one sentence", "concepts": {"C1": "...", ...}, '
              '"relations": {"R1": "...", ...}, "agents": {"A1": "...", ...}, "individuals": {"I1": "...", ...}} '
              'covering every placeholder above.']
    return '\n'.join(lines), ph


# -- the reply ----------------------------------------------------------------


@dataclass(frozen=True)
class Naming:
    """A parsed reply: identifiers and phrases per base name."""

    domain: str
    setting: str
    identifiers: Mapping[str, str]   # base predicate -> symbolic identifier
    phrases: Mapping[str, str]       # base predicate -> discursive phrase
    agents: Mapping[str, str]        # base agent -> name
    individuals: Mapping[str, str]   # base individual -> name


def _key(k: str) -> Tuple[str, int]:
    return k[0], int(k[1:])


def parse_naming(text: str, ph: Placeholders) -> Naming:
    m = re.search(r'\{.*\}', text, re.S)
    if not m:
        raise PresentationError('no JSON object in the reply')
    try:
        doc = json.loads(m.group(0))
    except json.JSONDecodeError as exc:
        raise PresentationError('invalid JSON: {}'.format(exc)) from None
    problems = []
    tables = {'concepts': ph.concepts, 'relations': ph.relations, 'agents': ph.agents,
              'individuals': ph.individuals}
    got = {}
    for field, table in tables.items():
        part = doc.get(field, {}) if table else doc.get(field, {}) or {}
        if not isinstance(part, dict):
            problems.append('"{}" must be an object'.format(field))
            continue
        missing = sorted(set(table) - set(part), key=_key)
        extra = sorted(set(part) - set(table))
        if missing or extra:
            problems.append('{}: missing {} or unknown {}'.format(field, missing, extra))
        got[field] = {k: str(v).strip() if isinstance(v, str) else v for k, v in part.items()}
    if problems:
        raise PresentationError('; '.join(problems))
    identifiers, phrases = {}, {}
    for field, derive in (('concepts', concept_identifier), ('relations', relation_identifier)):
        for k, p in tables[field].items():
            v = got[field][k]
            v = v.lower() if isinstance(v, str) else v
            if not isinstance(v, str) or not _PHRASE.match(v) or not _verb_first(v) or not _words(v):
                problems.append('{}={!r} is not a valid {} phrase'.format(k, got[field][k], field[:-1]))
                continue
            phrases[p], identifiers[p] = v, derive(v)
            if field == 'concepts' and len(_words(v)) == 1 and v.split()[0] in ('is', 'has'):
                problems.append('{}={!r} says nothing after the verb'.format(k, v))
    for field, pattern in (('agents', _AGENT), ('individuals', _INDIVIDUAL)):
        for k in tables[field]:
            v = got[field][k]
            if not isinstance(v, str) or not pattern.match(v) or v.lower() in _RESERVED:
                problems.append('{}={!r} is not a valid {} name'.format(k, v, field[:-1]))
    for what, values in (('symbolic names', list(identifiers.values())),
                         ('agent names', [got['agents'][k] for k in tables['agents']]),
                         ('individual names', [got['individuals'][k] for k in tables['individuals']])):
        lowered = [str(v).lower() for v in values]
        dups = sorted({v for v in lowered if lowered.count(v) > 1})
        if dups:
            problems.append('{} used twice: {}'.format(what, dups))
    # An agent named like a concept ("RecordsRisk") reads as that concept in every view.
    clash = sorted({str(got['agents'][k]) for k in tables['agents']}
                   & {v for p, v in identifiers.items() if not v[:1].islower()})
    if clash:
        problems.append('agent named like a concept: {}'.format(clash))
    if problems:
        raise PresentationError('; '.join(problems))
    return Naming(str(doc.get('domain', '')).strip(), str(doc.get('setting', '')).strip(), identifiers,
                  phrases, {a: got['agents'][k] for k, a in ph.agents.items()},
                  {x: got['individuals'][k] for k, x in ph.individuals.items()})


def _repeats(spec: FamilySpec, naming: Naming) -> List[str]:
    """Facts whose object's name repeats a word of the relation ("has a sample sample")."""
    facts = (*spec.required, *spec.optional, *(a for slot in spec.choices for o in slot for a in o))
    out = set()
    for a in facts:
        if a.arity == 2 and a.predicate in naming.phrases:
            name = naming.individuals.get(a.terms[1].name, a.terms[1].name)
            if name.lower() in naming.phrases[a.predicate].split():
                out.add('"... {} {}"'.format(naming.phrases[a.predicate], name))
    return sorted(out)


# -- the shuffled control -------------------------------------------------------


def _derangement(items: Sequence[str], rng: random.Random) -> Dict[str, str]:
    """A random permutation without fixed points (the identity for one item)."""
    items = sorted(items)
    if len(items) < 2:
        return {x: x for x in items}
    while True:
        out = items[:]
        rng.shuffle(out)
        if all(a != b for a, b in zip(items, out)):
            return dict(zip(items, out))


def shuffle_naming(naming: Naming, spec: FamilySpec, seed: str) -> Naming:
    """The naming with its names permuted, deterministically from ``seed``.

    Concept identifiers are permuted among concepts and relation identifiers
    among relations, agent names among agents and individual names among
    individuals, each a derangement where there are at least two. The result
    is injective, so the record's logic and targets are unchanged; only the
    fit between the words and the structure is destroyed."""
    from ..flavor.presentation import Vocabulary
    rng = random.Random('shuffled:' + seed)
    arity = Vocabulary.of_team(spec.team, spec).predicates
    perm: Dict[str, str] = {}
    for k in (1, 2):
        perm.update(_derangement([p for p in naming.identifiers if arity.get(p, 1) == k], rng))
    agents = _derangement(list(naming.agents), rng)
    individuals = _derangement(list(naming.individuals), rng)
    return Naming(naming.domain, naming.setting,
                  {p: naming.identifiers[perm[p]] for p in naming.identifiers},
                  {p: naming.phrases[perm[p]] for p in naming.phrases},
                  {a: naming.agents[agents[a]] for a in naming.agents},
                  {x: naming.individuals[individuals[x]] for x in naming.individuals})


# -- rendering the views --------------------------------------------------------


def _view(spec: FamilySpec, presentation: str, phrases=None, case: Sequence[Atom] = (),
          family_level: bool = True, base_spec: Optional[FamilySpec] = None) -> dict:
    """What an orchestrator can be shown, under one presentation."""
    from ..flavor.presentation import (Vocabulary, case_space, discursive_language, opaque_renaming,
                                       team_text)
    text = team_text(spec.team, spec, presentation, phrases=phrases)
    agents = [{'name': text.agents[a], 'skills': list(text.skills[a]), 'receives': list(text.receives[a])}
              for a in text.order]
    view = {'agents': agents, 'query': text.query,
            'answering_agent': text.agents.get(text.answering_agent, text.answering_agent)}
    if family_level:
        view['case_space'] = list(case_space(spec, presentation, phrases=phrases))
    if case:
        if presentation == 'symbolic':
            show = str
        elif presentation == 'abstract':
            renaming = opaque_renaming(Vocabulary.of_team(spec.team, spec))
            show = lambda a: str(renaming.atom(a))
        else:
            renderer, _ = discursive_language(Vocabulary.of_team(spec.team, spec), phrases)
            show = renderer.clause
        view['case'] = [show(a) for a in sorted(case, key=str)]
    return view


def abstract_mapping(spec: FamilySpec) -> dict:
    from ..flavor.presentation import Vocabulary, opaque_agents, opaque_renaming
    renaming = opaque_renaming(Vocabulary.of_team(spec.team, spec))
    return {'predicates': {p: renaming.predicate(p) for p in Vocabulary.of_team(spec.team, spec).predicates},
            'agents': opaque_agents(spec.team.agents),
            'individuals': {x: renaming.constant(x) for x in spec.domain}}


def _rename_atoms(atoms: Sequence[Atom], naming: Naming) -> Tuple[Atom, ...]:
    from ..core.terms import atom
    return tuple(atom(naming.identifiers.get(a.predicate, a.predicate),
                      *(naming.individuals.get(t.name, t.name) for t in a.terms)) for a in atoms)


def apply_naming(record: Mapping[str, Any], naming: Naming, namer: str, prompt: str, response: str,
                 directives: FlavorDirectives, check_episodes: int = 3) -> dict:
    """The ``presentations`` block of ``record`` under ``naming``, after every check."""
    from ..flavor.flavor import flavor_by_name
    spec = FamilySpec.from_document(record['specification'])
    cyclic = record['row'] == 'cyclic'
    from ..flavor.presentation import noun_relation
    nouns = sorted({naming.phrases[p] for s in spec.team.tbox if isinstance(s, RoleInclusion)
                    for p in (s.sub, s.sup) if noun_relation(naming.phrases.get(p, ''))})
    if nouns:
        raise PresentationError('a relation in a relation rule must be a verb phrase, not {}'.format(
            ', '.join('"{}"'.format(n) for n in nouns)))
    repeats = _repeats(spec, naming)
    if repeats:
        raise PresentationError('an individual repeats its relation: {}; name it by a tag such as B1'
                                .format(', '.join(repeats)))
    named = rename_family(spec, naming.identifiers, naming.agents, naming.individuals, spec.name + '-named')
    shuffle = shuffle_naming(naming, spec, record['id'])
    shuffled = rename_family(spec, shuffle.identifiers, shuffle.agents, shuffle.individuals,
                             spec.name + '-shuffled')
    phrases = {naming.identifiers[p]: v for p, v in naming.phrases.items()}
    expected = {(naming.agents[i], naming.agents[j]) for i, j in record['targets']['channels']}
    try:
        if record['kind'] == 'family':
            family = certify(named, allow_revisits=cyclic)
            if set(family.certificate.channels) != expected:
                raise PresentationError('renaming changed the certified channel set')
            if set(certify(shuffled, allow_revisits=cyclic).certificate.channels) != \
                    {(shuffle.agents[i], shuffle.agents[j]) for i, j in record['targets']['channels']}:
                raise PresentationError('shuffling changed the certified channel set')
            theories = [family.compile(e).source
                        for e in family.episodes(seed=0, count=min(check_episodes, named.size))]
        else:
            # The same case under each renaming (renaming reorders the optional facts).
            mask = record['case']['mask']
            req, _, _ = check_case(named, renamed_mask(spec, named, mask, naming.identifiers, naming.individuals),
                                   allow_revisits=cyclic)
            if set(req.channels) != expected:
                raise PresentationError('renaming changed the channels of the case')
            req, _, _ = check_case(shuffled, renamed_mask(spec, shuffled, mask, shuffle.identifiers,
                                                          shuffle.individuals), allow_revisits=cyclic)
            if set(req.channels) != {(shuffle.agents[i], shuffle.agents[j])
                                     for i, j in record['targets']['channels']}:
                raise PresentationError('shuffling changed the channels of the case')
            from ..generation.families import _compile
            theories = [_compile(named, named.episode(renamed_mask(spec, named, mask, naming.identifiers,
                                                                   naming.individuals))).source]
        for theory in theories:
            flavor_by_name(theory, 'symbolic')
            flavor_by_name(theory, 'discursive', phrases=phrases)
        family_level = record['kind'] == 'family'
        case = tuple(FamilySpec.from_document(record['specification']).episode(record['case']['mask']).abox) \
            if not family_level else ()
        views = {'abstract': _view(spec, 'abstract', case=case, family_level=family_level),
                 'symbolic': _view(named, 'symbolic', case=_rename_atoms(case, naming), family_level=family_level),
                 'discursive': _view(named, 'discursive', phrases, case=_rename_atoms(case, naming),
                                     family_level=family_level),
                 'shuffled': _view(shuffled, 'symbolic', case=_rename_atoms(case, shuffle),
                                   family_level=family_level)}
    except PresentationError:
        raise
    except (FamilyViolation, ValueError, KeyError) as exc:
        raise PresentationError('renamed record fails its checks: {}'.format(exc)) from None
    abstract = abstract_mapping(spec)
    predicates = {p: {'abstract': abstract['predicates'].get(p), 'symbolic': naming.identifiers[p],
                      'discursive': naming.phrases[p], 'shuffled': shuffle.identifiers[p]}
                  for p in sorted(naming.identifiers)}
    return {'version': PRESENTATION_VERSION, 'domain': record.get('domain'), 'domain_label': naming.domain,
            'setting': naming.setting, **({'namer': namer} if namer else {}), 'directives': directives.digest,
            'status': 'coherence judged by the namer, not verified; targets recertified under the renaming',
            'mapping': {'predicates': predicates,
                        'agents': {a: {'abstract': abstract['agents'][a], 'symbolic': naming.agents[a],
                                       'shuffled': shuffle.agents[a]} for a in sorted(naming.agents)},
                        'individuals': {x: {'abstract': abstract['individuals'][x],
                                            'symbolic': naming.individuals[x],
                                            'shuffled': shuffle.individuals[x]}
                                        for x in sorted(naming.individuals)}},
            'views': views, 'prompt': prompt, 'response': response}


# -- compilers ------------------------------------------------------------------


def compile_reply(record: Mapping[str, Any], response: str, namer: Optional[str] = None,
                  directives: FlavorDirectives = FlavorDirectives()) -> dict:
    """Check one reply (from any namer) against its record; the presentations block."""
    spec = FamilySpec.from_document(record['specification'])
    prompt, ph = naming_prompt(spec, directives, record.get('domain'))
    text = response if isinstance(response, str) else json.dumps(response)
    return apply_naming(record, parse_naming(text, ph), namer, prompt, text, directives)


class PresentationCompiler:
    """Name records through a language model, retrying with the error.

    ``client`` is any :class:`~proofflow.flavor.generative.LLMClient` (wrap it
    in ``BudgetClient`` and ``CachingClient`` to cap and cache spending), for
    users who want an API-called model to name a release.
    """

    def __init__(self, client, model: str, directives: FlavorDirectives = FlavorDirectives(),
                 retries: int = 2, max_tokens: int = 4096) -> None:
        self.client, self.model, self.directives = client, model, directives
        self.retries, self.max_tokens = retries, max_tokens

    def compile(self, record: Mapping[str, Any]) -> dict:
        spec = FamilySpec.from_document(record['specification'])
        prompt, ph = naming_prompt(spec, self.directives, record.get('domain'))
        ask, last = prompt, None
        for _ in range(self.retries + 1):
            reply = self.client.complete(ask, system=SYSTEM, max_tokens=self.max_tokens)
            try:
                block = apply_naming(record, parse_naming(reply, ph), self.model, prompt, reply, self.directives)
                block['usage'] = getattr(self.client, 'last_usage', None)
                return block
            except PresentationError as exc:
                last = exc
                ask = '{}\n\nYour previous reply was rejected: {}\nReply again with corrected JSON.'.format(prompt, exc)
        raise PresentationError('no valid naming after {} attempts: {}'.format(self.retries + 1, last))
