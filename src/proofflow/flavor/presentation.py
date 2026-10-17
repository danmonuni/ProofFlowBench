"""The three named presentations: ``abstract``, ``symbolic`` and ``discursive``.

Every LLM-facing prompt in the benchmark (agent turns and designer prompts) is
built under exactly one of these, chosen by name.  They differ only in surface
form; the formal content, ownership and ground truth are identical, and every
presentation's reply parser inverts its renderer exactly.

``abstract``
    Rule notation (``hasPart(?X, ?Y) & Defective(?Y) -> AtRisk(?X)``) with
    every concept, role, individual *and agent* name replaced by an opaque
    nonce word.  Identifier scheme: a two-syllable pronounceable nonce word
    (e.g. ``Vrouthsnae``) drawn from a generator seeded by
    ``sha256(seed:name:attempt)``, so a name maps to the same word in every
    episode, in the agents' prompts and in the designer's prompt.  Concepts and
    agents are capitalised, roles and individuals are lower case (the usual DL
    convention, which carries no domain meaning).  ``attempt`` only increases
    on a collision inside one vocabulary; the mapping is checked injective.
    Pronounceable words rather than hex tokens keep tokenisation comparable to
    real words (cf. :func:`proofflow.flavor.renaming.nonce_renaming`).
``symbolic``
    The same rule notation with the original, suggestive names.
``discursive``
    Natural-language sentences with the names verbalised (camelCase split
    into lower-case words, with a small curated lexicon for awkward names).
    Facts read ``valve is cracked`` / ``unit has part valve``; axioms read
    ``Anything that has part something defective is at risk.`` and
    ``Whenever something has direct part something else, it has part that
    thing.``  Replies are parsed by matching against the finite set of ground
    atoms the vocabulary can express, after normalising case, articles,
    punctuation and whitespace, so the parse is exact and never a guess.

The legacy flavors (``english``, ``nonce``, ``domain``, ``counterfactual``)
remain available through :func:`proofflow.flavor.flavor.flavor_by_name` so
saved results that used them still reproduce.
"""

from __future__ import annotations

import hashlib
import itertools
import random
import re
from dataclasses import dataclass, field
from typing import (Dict, FrozenSet, Iterable, Iterator, List, Mapping, Optional,
                    Sequence, Set, Tuple)

from ..core.terms import Atom, Const, Term, Var
from .language import ParseError, Parser, RenderError, Renderer
from .renaming import Renaming, nonce_word

#: The three first-class presentations, in their canonical order.
PRESENTATIONS: Tuple[str, ...] = ('abstract', 'symbolic', 'discursive')
#: Older flavors kept so previously saved results reproduce.
LEGACY_FLAVORS: Tuple[str, ...] = ('english', 'nonce', 'domain', 'counterfactual')
#: Everything :func:`flavor_by_name` accepts.
ALL_FLAVORS: Tuple[str, ...] = PRESENTATIONS + LEGACY_FLAVORS


# -- vocabulary ---------------------------------------------------------


@dataclass(frozen=True)
class Vocabulary:
    """Predicate names with their arity, and individual names."""

    predicates: Mapping[str, int] = field(default_factory=dict)
    constants: Tuple[str, ...] = ()

    @staticmethod
    def of_atoms(atoms: Iterable[Atom]) -> 'Vocabulary':
        predicates: Dict[str, int] = {}
        constants: Set[str] = set()
        for a in atoms:
            if predicates.setdefault(a.predicate, a.arity) != a.arity:
                raise ValueError('predicate {} used with two arities'.format(a.predicate))
            constants.update(t.name for t in a.terms if isinstance(t, Const))
        return Vocabulary(dict(sorted(predicates.items())), tuple(sorted(constants)))

    @staticmethod
    def of_theory(theory) -> 'Vocabulary':
        """Every symbol of a Horn theory (facts and rules)."""
        atoms: List[Atom] = [f.atom for f in theory.facts]
        for r in theory.rules:
            atoms.extend(r.premises)
            atoms.append(r.conclusion)
        return Vocabulary.of_atoms(atoms)

    @staticmethod
    def of_team(team_spec, family_spec=None) -> 'Vocabulary':
        """Every symbol a team designer could see: TBox, data placement, query."""
        from ..logics.operational_el import patterns
        atoms: List[Atom] = []
        for skill in team_spec.tbox:
            premises, conclusions = patterns(skill)
            atoms.extend(premises)
            atoms.extend(conclusions)
        if family_spec is not None:
            atoms.extend(family_spec.required)
            atoms.extend(family_spec.optional)
            atoms.extend(a for slot in family_spec.choices for option in slot for a in option)
            atoms.append(family_spec.query)
        vocab = Vocabulary.of_atoms(atoms)
        # A placement-only predicate with no known arity is a concept name.
        extra = {p: 1 for p in team_spec.placement if p not in vocab.predicates}
        return Vocabulary(dict(sorted({**vocab.predicates, **extra}.items())), vocab.constants)


# -- abstract: opaque identifiers ---------------------------------------


def opaque_word(name: str, seed: int = 0, attempt: int = 0) -> str:
    """The lower-case nonce word for ``name``; a pure function of its inputs."""
    digest = hashlib.sha256('{}:{}:{}'.format(seed, name, attempt).encode()).hexdigest()
    return nonce_word(random.Random(int(digest[:16], 16)), 2)


def _opaque_map(names: Iterable[str], seed: int, capitalise, taken: Set[str]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for name in sorted(set(names)):
        for attempt in itertools.count():
            word = opaque_word(name, seed, attempt)
            word = word.capitalize() if capitalise(name) else word
            if word.lower() not in taken:
                taken.add(word.lower())
                out[name] = word
                break
    return out


def opaque_renaming(vocabulary: Vocabulary, seed: int = 0) -> Renaming:
    """Concepts capitalised, roles and individuals lower case; injective."""
    taken: Set[str] = set()
    predicates = _opaque_map(vocabulary.predicates, seed,
                             lambda p: vocabulary.predicates[p] != 2, taken)
    constants = _opaque_map(vocabulary.constants, seed, lambda c: False, taken)
    return Renaming(predicates, constants, name='abstract-{}'.format(seed))


def opaque_agents(agents: Iterable[str], seed: int = 0) -> Dict[str, str]:
    """Opaque, capitalised agent names (a different hash domain from symbols)."""
    return _opaque_map(agents, seed + 7919, lambda a: True, set())


# -- discursive: verbalisation ------------------------------------------


_PREPOSITIONS = frozenset(('at', 'on', 'in', 'under', 'with', 'by', 'to', 'of', 'for',
                           'from', 'about', 'without', 'within', 'into', 'over'))
_ADJECTIVE_SUFFIXES = ('ed', 'ive', 'ous', 'ful', 'less', 'ic', 'al', 'ble', 'en', 'ent')
_ARTICLES = frozenset(('a', 'an', 'the'))

#: Hand-written verbalisations where the default reading is awkward.  Keys are
#: the theory's own names; the values are the predicate as said of an
#: individual ("valve is cracked", "unit has part valve").  A concept phrase
#: starting with "is " can be merged ("is A and B") and, when the rest is an
#: adjective, used attributively ("something defective").
CONCEPT_PHRASES: Mapping[str, str] = {
    'Recall': 'is subject to recall',
    'Reject': 'is to be rejected',
    'Pneumonia': 'has pneumonia',
    'PneumoniaSign': 'shows a sign of pneumonia',
    'HighCRP': 'has high CRP',
    'HighWBC': 'has high WBC',
    'AssetsFrozen': 'has frozen assets',
    'FatigueFailure': 'shows fatigue failure',
    'RiskFactor': 'has a risk factor',
    'OnSanctionsList': 'is on a sanctions list',
}
ROLE_PHRASES: Mapping[str, str] = {}


def split_name(name: str) -> List[str]:
    """``hasDirectPart`` -> ``has direct part``; acronyms keep their case."""
    parts = re.findall(r'[A-Z]+(?=[A-Z][a-z]|\d|$)|[A-Z]?[a-z]+|\d+', name)
    return [p if (p.isupper() and len(p) > 1) else p.lower() for p in parts]


def _identifier(name: str) -> bool:
    """A generated id (digits/underscores) is kept verbatim, not split."""
    return bool(re.search(r'[\d_]', name))


def _article(word: str) -> str:
    return 'an' if word[:1].lower() in 'aeiou' else 'a'


def concept_phrase(name: str) -> str:
    if name in CONCEPT_PHRASES:
        return CONCEPT_PHRASES[name]
    if _identifier(name):
        return 'is ' + name
    words = split_name(name)
    if not words:
        return 'is ' + name
    text = ' '.join(words)
    if words[0] in ('has', 'have', 'shows'):
        return text
    if words[0] in _PREPOSITIONS or words[-1].endswith(_ADJECTIVE_SUFFIXES[:1]) \
            or (len(words) == 1 and words[0].endswith(_ADJECTIVE_SUFFIXES)):
        return 'is ' + text
    return 'is {} {}'.format(_article(words[0]), text)


def role_phrase(name: str) -> str:
    if name in ROLE_PHRASES:
        return ROLE_PHRASES[name]
    if _identifier(name):
        return 'is {} of'.format(name)
    words = split_name(name)
    text = ' '.join(words)
    if words and (words[0] in ('has', 'have', 'holds', 'is')
                  or (len(words) > 1 and words[0].endswith('s') and not words[0].endswith('ss'))):
        return text
    if words and words[-1] in _PREPOSITIONS:
        return 'is ' + text
    return 'is {} of'.format(text)


def noun_relation(phrase: str) -> bool:
    """A relation phrase that ends in its object's noun: ``has a boiler``,
    ``concerns a medicine`` (an article after the verb, no final preposition).
    Its filler is said with ``that`` (``has a boiler that is broken``), not
    ``something`` (``has a boiler something broken``)."""
    words = phrase.split()
    return len(words) > 2 and words[1] in _ARTICLES and words[-1] not in _PREPOSITIONS


def normalise(text: str, articles: FrozenSet[str] = _ARTICLES) -> str:
    """Case, articles, punctuation and whitespace insensitive key."""
    tokens = re.sub(r'[^\w\s]', ' ', text.lower()).split()
    return ' '.join(t for t in tokens if t not in articles)


@dataclass(frozen=True)
class _Phrase:
    predicate: str
    text: str           # as rendered
    key: Tuple[str, ...]  # normalised tokens


class Lexicon:
    """The verbalisation of one vocabulary, checked to be unambiguous."""

    def __init__(self, vocabulary: Vocabulary, phrases: Optional[Mapping[str, str]] = None) -> None:
        self.vocabulary = vocabulary
        #: Hand-written verbalisations per predicate (a dataset's discursive
        #: mapping); they take precedence over the derived phrases.
        self.phrases: Dict[str, str] = dict(phrases or {})
        lowered = {c.lower(): c for c in vocabulary.constants}
        if len(lowered) != len(vocabulary.constants):
            raise RenderError('two individuals differ only in case')
        self.constants: Dict[str, str] = lowered
        # An individual literally called "a" must not be dropped as an article.
        self.articles = frozenset(_ARTICLES - set(lowered))
        self.unary: Dict[str, _Phrase] = {}
        self.binary: Dict[str, _Phrase] = {}
        for p, arity in vocabulary.predicates.items():
            if arity == 1:
                self.unary[p] = self._phrase(p, self.phrases.get(p) or concept_phrase(p))
            elif arity == 2:
                self.binary[p] = self._phrase(p, self.phrases.get(p) or role_phrase(p))
            else:
                raise RenderError('discursive presentation covers concepts and roles; '
                                  '{} has arity {}'.format(p, arity))
        for table in (self.unary, self.binary):
            keys = [ph.key for ph in table.values()]
            if len(set(keys)) != len(keys):
                dup = sorted({' '.join(k) for k in keys if keys.count(k) > 1})
                raise RenderError('verbalisations collide: {}'.format(dup))
        # Attributive and copula-elided forms of "is ..." concept phrases.
        #: Relations whose phrase names the object's kind (see noun_relation).
        self.nouns: FrozenSet[str] = frozenset(p for p, ph in self.binary.items() if noun_relation(ph.text))
        self.is_tail: Dict[str, Tuple[str, ...]] = {}
        self.attributive: Dict[str, Tuple[str, ...]] = {}
        for p, ph in self.unary.items():
            if ph.text.startswith('is '):
                rest = ph.text[3:]
                self.is_tail[p] = self.key(rest)
                if rest.split()[0] not in _ARTICLES:
                    self.attributive[p] = self.key(rest)
        self._index: Optional[Dict[str, Optional[Atom]]] = None

    def key(self, text: str) -> Tuple[str, ...]:
        return tuple(normalise(text, self.articles).split())

    def _phrase(self, p: str, text: str) -> _Phrase:
        return _Phrase(p, text, self.key(text))

    def phrase(self, predicate: str, arity: int) -> str:
        table = self.unary if arity == 1 else self.binary
        if predicate in table:
            return table[predicate].text
        if predicate in self.phrases:
            return self.phrases[predicate]
        if arity == 1:
            return concept_phrase(predicate)
        if arity == 2:
            return role_phrase(predicate)
        raise RenderError('discursive presentation covers arities 1 and 2')

    # The finite set of renderable ground atoms, keyed by normalised text.
    def ground_index(self) -> Dict[str, Optional[Atom]]:
        if self._index is None:
            index: Dict[str, Optional[Atom]] = {}

            def put(text: str, a: Atom) -> None:
                k = normalise(text, self.articles)
                index[k] = a if k not in index else None  # None marks a collision
            consts = self.vocabulary.constants
            for p, ph in self.unary.items():
                for c in consts:
                    put('{} {}'.format(c, ph.text), Atom(p, (Const(c),)))
            for p, ph in self.binary.items():
                for c1 in consts:
                    for c2 in consts:
                        put('{} {} {}'.format(c1, ph.text, c2), Atom(p, (Const(c1), Const(c2))))
            self._index = index
        return self._index


# -- discursive rendering -----------------------------------------------


_LETTERS = 'XYZWUVTSRQPONMLKJ'


def _term(t: Term) -> str:
    return t.name if isinstance(t, Const) else t.name


def _tree(premises: Sequence[Atom], conclusion: Atom):
    """``(unary, edges)`` per variable if the rule is a tree rooted at the
    conclusion's subject, with every premise over variables; else ``None``."""
    if conclusion.arity != 1 or not isinstance(conclusion.terms[0], Var):
        return None
    root = conclusion.terms[0]
    unary: Dict[Var, List[str]] = {root: []}
    edges: Dict[Var, List[Tuple[str, Var]]] = {root: []}
    parent: Dict[Var, Var] = {}
    for a in premises:
        if not all(isinstance(t, Var) for t in a.terms):
            return None
        if a.arity == 2:
            v, w = a.terms
            if w == root or w in parent or v == w:
                return None
            parent[w] = v
    reached = {root}
    frontier = [root]
    while frontier:
        v = frontier.pop()
        for w, p in parent.items():
            if p == v and w not in reached:
                reached.add(w)
                frontier.append(w)
    for a in premises:
        if any(t not in reached for t in a.terms):
            return None
        if a.arity == 1:
            unary.setdefault(a.terms[0], []).append(a.predicate)
        elif a.arity == 2:
            edges.setdefault(a.terms[0], []).append((a.predicate, a.terms[1]))
        else:
            return None
    return root, unary, edges


class DiscursiveRenderer(Renderer):
    """Sentences over a :class:`Lexicon`; rules self-check their parse."""

    name = 'discursive'
    version = '1'

    def __init__(self, lexicon: Lexicon) -> None:
        self.lexicon = lexicon
        self.parser: Optional['DiscursiveParser'] = None

    def clause(self, a: Atom) -> str:
        if a.arity not in (1, 2):
            raise RenderError('discursive presentation covers concepts and roles')
        phrase = self.lexicon.phrase(a.predicate, a.arity)
        if a.arity == 1:
            return '{} {}'.format(_term(a.terms[0]), phrase)
        return '{} {} {}'.format(_term(a.terms[0]), phrase, _term(a.terms[1]))

    def atom(self, a: Atom) -> str:
        return self.clause(a) + '.'

    # -- rules ------------------------------------------------------------

    def _description(self, v: Var, unary, edges) -> str:
        phrases = [self.lexicon.phrase(p, 1) for p in sorted(unary.get(v, ()))]
        tails = [p[3:] for p in phrases if p.startswith('is ')]
        items = ['is ' + ' and '.join(tails)] if tails else []
        items += [p for p in phrases if not p.startswith('is ')]
        for role, w in sorted(edges.get(v, ()), key=lambda e: (e[0], self._filler(e[1], unary, edges, e[0]))):
            items.append(' '.join(filter(None, (self.lexicon.phrase(role, 2),
                                                self._filler(w, unary, edges, role)))))
        return ' and '.join(items)

    def _filler(self, w: Var, unary, edges, role: Optional[str] = None) -> str:
        own, out = unary.get(w, ()), edges.get(w, ())
        if role in self.lexicon.nouns:
            # "has a boiler", "has a boiler that is broken"
            return 'that ' + self._description(w, unary, edges) if (own or out) else ''
        if not own and not out:
            return 'something'
        if len(own) == 1 and not out:
            phrase = self.lexicon.phrase(own[0], 1)
            if phrase.startswith('is ') and phrase.split()[1] not in _ARTICLES:
                return 'something ' + phrase[3:]
        return 'something that ' + self._description(w, unary, edges)

    def _structured(self, premises: Sequence[Atom], conclusion: Atom) -> Optional[str]:
        if (conclusion.arity == 2 and len(premises) == 1 and premises[0].arity == 2
                and all(isinstance(t, Var) for t in (*premises[0].terms, *conclusion.terms))
                and premises[0].terms == conclusion.terms
                and premises[0].terms[0] != premises[0].terms[1]):
            return 'Whenever something {} something else, it {} that thing.'.format(
                self.lexicon.phrase(premises[0].predicate, 2),
                self.lexicon.phrase(conclusion.predicate, 2))
        tree = _tree(premises, conclusion)
        if tree is None or not premises:
            return None
        root, unary, edges = tree
        return 'Anything that {} {}.'.format(self._description(root, unary, edges),
                                             self.lexicon.phrase(conclusion.predicate, 1))

    def _conditional(self, premises: Sequence[Atom], conclusion: Atom) -> str:
        letters: Dict[Var, Var] = {}
        for a in (*premises, conclusion):
            for t in a.terms:
                if isinstance(t, Var) and t not in letters:
                    letters[t] = Var(_LETTERS[len(letters)])
        rn = lambda a: Atom(a.predicate, tuple(letters.get(t, t) for t in a.terms))
        body = ' and '.join(self.clause(rn(p)) for p in premises)
        return 'If {}, then {}.'.format(body, self.clause(rn(conclusion)))

    def rule(self, premises: Sequence[Atom], conclusion: Atom) -> str:
        text = self._structured(premises, conclusion)
        if text is not None and self.parser is not None:
            try:
                back = self.parser.rule(text)
            except ParseError:
                back = None
            if back is None or not alpha_equal(back, (tuple(premises), conclusion)):
                text = None  # ambiguous or unparseable sentence: use the explicit form
        return text if text is not None else self._conditional(premises, conclusion)


# -- discursive parsing -------------------------------------------------


def _vars(rule) -> List[Var]:
    premises, conclusion = rule
    out: List[Var] = []
    for a in (*premises, conclusion):
        for t in a.terms:
            if isinstance(t, Var) and t not in out:
                out.append(t)
    return out


def alpha_equal(r1, r2) -> bool:
    """Rules equal up to a consistent renaming of variables (premises as a set)."""
    v1, v2 = _vars(r1), _vars(r2)
    if len(v1) != len(v2) or len(v1) > 8:
        return False
    target = (frozenset(r2[0]), r2[1])
    for perm in itertools.permutations(v2):
        theta = dict(zip(v1, perm))
        sub = lambda a: Atom(a.predicate, tuple(theta.get(t, t) for t in a.terms))
        if (frozenset(sub(p) for p in r1[0]), sub(r1[1])) == target:
            return True
    return False


def _match(tokens: Sequence[str], i: int, key: Sequence[str]) -> bool:
    return tuple(tokens[i:i + len(key)]) == tuple(key)


class DiscursiveParser(Parser):
    """Inverts :class:`DiscursiveRenderer` over the same lexicon.

    Facts are looked up in the finite index of renderable ground atoms.  Rules
    are parsed by an exhaustive backtracking reading of the grammar; a reading
    is accepted only if re-rendering it reproduces the text and no other
    reading does, so an ambiguous sentence is an error rather than a guess.
    """

    name = 'discursive'

    def __init__(self, lexicon: Lexicon, renderer: Optional[DiscursiveRenderer] = None) -> None:
        self.lexicon = lexicon
        self.renderer = renderer or DiscursiveRenderer(lexicon)

    def _key(self, text: str) -> str:
        return normalise(text, self.lexicon.articles)

    def atom(self, text: str) -> Atom:
        key = self._key(text)
        index = self.lexicon.ground_index()
        if key not in index:
            raise ParseError('not a statement this vocabulary can express: {!r}'.format(text))
        if index[key] is None:
            raise ParseError('ambiguous statement: {!r}'.format(text))
        return index[key]

    def is_rule(self, line: str) -> bool:
        first = self._key(line).split()[:1]
        return first in (['if'], ['anything'], ['whenever'])

    def rule(self, text: str) -> Tuple[Tuple[Atom, ...], Atom]:
        tokens = self._key(text).split()
        if tokens[:1] == ['whenever']:
            candidates = list(self._role_inclusion(tokens))
        elif tokens[:2] == ['anything', 'that']:
            candidates = list(self._concept_inclusion(tokens))
        elif tokens[:1] == ['if']:
            candidates = list(self._conditional(tokens))
        else:
            raise ParseError('not a rule: {!r}'.format(text))
        target = self._key(text)
        distinct: List[Tuple[Tuple[Atom, ...], Atom]] = []
        for cand in candidates:
            if any(alpha_equal(cand, d) for d in distinct):
                continue
            # Accept only readings that render back to this very sentence.
            if tokens[:1] != ['if']:
                rendered = self.renderer._structured(*cand)
            else:
                rendered = self.renderer._conditional(*cand)
            if rendered is not None and self._key(rendered) == target:
                distinct.append(cand)
        if not distinct:
            raise ParseError('no reading of the rule: {!r}'.format(text))
        if len(distinct) > 1:
            raise ParseError('ambiguous rule: {!r}'.format(text))
        return distinct[0]

    # -- role inclusion -----------------------------------------------------

    def _role_inclusion(self, tokens):
        m = re.fullmatch(r'whenever something (.+) something else it (.+) that thing', ' '.join(tokens))
        if not m:
            return
        x, y = Var('X'), Var('Y')
        for p, ph in self.lexicon.binary.items():
            if ' '.join(ph.key) != m.group(1):
                continue
            for q, qh in self.lexicon.binary.items():
                if ' '.join(qh.key) == m.group(2):
                    yield (Atom(p, (x, y)),), Atom(q, (x, y))

    # -- concept inclusion with a tree-shaped left-hand side ----------------

    def _concept_inclusion(self, tokens):
        for p, ph in self.lexicon.unary.items():
            n = len(ph.key)
            if len(tokens) <= 2 + n or tuple(tokens[-n:]) != ph.key:
                continue
            body = tokens[2:len(tokens) - n]
            counter = itertools.count(1)
            fresh = lambda: Var('V{}'.format(next(counter)))
            root = Var('V0')
            for atoms, j in self._items(body, 0, root, fresh, False):
                if j == len(body):
                    yield _canonical(tuple(atoms), Atom(p, (root,)))

    def _items(self, toks, i, v, fresh, prev_is) -> Iterator[Tuple[List[Atom], int]]:
        for atoms, j, is_item in self._item(toks, i, v, fresh, prev_is):
            yield atoms, j
            if j < len(toks) and toks[j] == 'and':
                for more, k in self._items(toks, j + 1, v, fresh, is_item):
                    yield atoms + more, k

    def _item(self, toks, i, v, fresh, prev_is):
        lex = self.lexicon
        for p, ph in lex.unary.items():
            if _match(toks, i, ph.key):
                yield [Atom(p, (v,))], i + len(ph.key), ph.key[:1] == ('is',)
        if prev_is:
            for p, key in lex.is_tail.items():
                if _match(toks, i, key):
                    yield [Atom(p, (v,))], i + len(key), True
        for r, rh in lex.binary.items():
            if not _match(toks, i, rh.key):
                continue
            j = i + len(rh.key)
            if r in lex.nouns:
                w = fresh()
                edge = Atom(r, (v, w))
                yield [edge], j, False
                if toks[j:j + 1] == ['that']:
                    for inner, m in self._items(toks, j + 1, w, fresh, False):
                        yield [edge] + inner, m, False
                continue
            if toks[j:j + 1] != ['something']:
                continue
            w = fresh()
            k = j + 1
            edge = Atom(r, (v, w))
            yield [edge], k, False
            for p, key in lex.attributive.items():
                if _match(toks, k, key):
                    yield [edge, Atom(p, (w,))], k + len(key), False
            if toks[k:k + 1] == ['that']:
                for inner, m in self._items(toks, k + 1, w, fresh, False):
                    yield [edge] + inner, m, False

    # -- explicit conditional ("If ..., then ...") --------------------------

    def _clause(self, toks) -> List[Atom]:
        out = []
        term = self._term
        for p, ph in self.lexicon.unary.items():
            n = len(ph.key)
            if len(toks) == n + 1 and tuple(toks[1:]) == ph.key:
                t = term(toks[0])
                if t is not None:
                    out.append(Atom(p, (t,)))
        for r, rh in self.lexicon.binary.items():
            n = len(rh.key)
            if len(toks) == n + 2 and tuple(toks[1:-1]) == rh.key:
                t1, t2 = term(toks[0]), term(toks[-1])
                if t1 is not None and t2 is not None:
                    out.append(Atom(r, (t1, t2)))
        return out

    def _term(self, token: str) -> Optional[Term]:
        if token in self.lexicon.constants:
            return Const(self.lexicon.constants[token])
        if len(token) == 1 and token.upper() in _LETTERS:
            return Var(token.upper())
        return None

    def _conjunction(self, toks) -> Iterator[List[Atom]]:
        for a in self._clause(toks):
            yield [a]
        for i, t in enumerate(toks):
            if t == 'and' and 0 < i < len(toks) - 1:
                for first in self._clause(toks[:i]):
                    for rest in self._conjunction(toks[i + 1:]):
                        yield [first] + rest

    def _conditional(self, tokens):
        for t, word in enumerate(tokens):
            if word != 'then' or t < 2:
                continue
            for head in self._clause(tokens[t + 1:]):
                for body in self._conjunction(tokens[1:t]):
                    yield tuple(body), head


def _canonical(premises: Tuple[Atom, ...], conclusion: Atom):
    """Rename parser variables to single letters, root first."""
    names: Dict[Var, Var] = {}
    for a in (conclusion, *premises):
        for t in a.terms:
            if isinstance(t, Var) and t not in names:
                names[t] = Var(_LETTERS[len(names)])
    sub = lambda a: Atom(a.predicate, tuple(names.get(t, t) for t in a.terms))
    return tuple(sub(p) for p in premises), sub(conclusion)


def discursive_language(vocabulary: Vocabulary, phrases: Optional[Mapping[str, str]] = None
                        ) -> Tuple[DiscursiveRenderer, DiscursiveParser]:
    """A renderer/parser pair sharing one lexicon (the renderer self-checks).

    ``phrases`` maps predicates to hand-written verbalisations, as a dataset's
    discursive presentation stores them; other predicates are verbalised from
    their names."""
    lexicon = Lexicon(vocabulary, phrases)
    renderer = DiscursiveRenderer(lexicon)
    parser = DiscursiveParser(lexicon, renderer)
    renderer.parser = parser
    return renderer, parser


# -- designer prompts ---------------------------------------------------


@dataclass(frozen=True)
class TeamText:
    """A team specification as one presentation shows it to a designer."""

    agents: Mapping[str, str]                 # base id -> shown name
    skills: Mapping[str, Tuple[str, ...]]     # base id -> skill lines
    receives: Mapping[str, Tuple[str, ...]]   # base id -> data kinds
    query: str
    answering_agent: str

    #: Base ids in listing order: the team's own order for ``symbolic`` (the
    #: original prompt), else sorted by shown name so order cannot leak names.
    order: Tuple[str, ...] = ()

    def base_agent(self, shown: str) -> str:
        inverse = {v: k for k, v in self.agents.items()}
        return inverse.get(shown, shown)


def case_space(family_spec, presentation: str = 'symbolic', seed: int = 0,
               phrases: Optional[Mapping[str, str]] = None) -> Tuple[str, ...]:
    """The admissible ABox space Omega as lines a designer can read.

    Required facts, each choice slot (exactly one bundle present) and the
    optional facts, rendered under the same presentation and names as the
    team text; nothing about the target graph is shown.
    """
    if presentation not in PRESENTATIONS:
        raise ValueError('designer presentation must be one of {}'.format(PRESENTATIONS))
    if presentation == 'symbolic':
        show = str
    elif presentation == 'abstract':
        renaming = opaque_renaming(Vocabulary.of_team(family_spec.team, family_spec), seed)
        show = lambda a: str(renaming.atom(a))
    else:
        renderer, _ = discursive_language(Vocabulary.of_team(family_spec.team, family_spec), phrases)
        show = renderer.clause
    bundle = lambda atoms: ' and '.join(show(a) for a in atoms)
    lines = ['Every case contains: ' + ('; '.join(show(a) for a in family_spec.required) or 'nothing fixed')]
    for k, slot in enumerate(family_spec.choices, 1):
        lines.append('Choice {}: exactly one of: '.format(k) + ' | '.join('[' + bundle(o) + ']' for o in slot))
    if family_spec.optional:
        lines.append('Optionally, any subset of: ' + '; '.join(show(a) for a in family_spec.optional))
    lines.append('Nothing else occurs in a case.')
    return tuple(lines)


def team_text(team_spec, family_spec, presentation: str = 'symbolic', seed: int = 0,
              phrases: Optional[Mapping[str, str]] = None) -> TeamText:
    """Skills, data placement and query of a team under one presentation.

    ``symbolic`` reproduces the DL syntax previously used verbatim
    (``exists hasPart.Defective <= AtRisk``); ``abstract`` is the same syntax
    over the opaque names the agents' prompts use; ``discursive`` states each
    axiom as the sentence the agents' prompts use.
    """
    if presentation not in PRESENTATIONS:
        raise ValueError('designer presentation must be one of {}'.format(PRESENTATIONS))
    held: Dict[str, List[str]] = {}
    for predicate, agent in sorted(team_spec.placement.items()):
        held.setdefault(agent, []).append(predicate)
    agents = list(team_spec.agents)
    if presentation == 'symbolic':
        return TeamText({a: a for a in agents},
                        {a: tuple(team_spec.skill_view(a)) for a in agents},
                        {a: tuple(held.get(a, [])) for a in agents},
                        family_spec.query.predicate, family_spec.answering_agent,
                        tuple(agents))
    vocab = Vocabulary.of_team(team_spec, family_spec)
    if presentation == 'abstract':
        renaming = opaque_renaming(vocab, seed)
        names = opaque_agents(agents, seed)
        skills = {a: tuple(sorted(_rename_skill(s, renaming.predicate).render()
                                  for s in team_spec.tbox if team_spec.owner_t[s.axiom_id] == a))
                  for a in agents}
        receives = {a: tuple(sorted(renaming.predicate(p) for p in held.get(a, []))) for a in agents}
        return TeamText(names, skills, receives, renaming.predicate(family_spec.query.predicate),
                        names[family_spec.answering_agent], tuple(sorted(agents, key=names.get)))
    from ..logics.operational_el import patterns
    renderer, _ = discursive_language(vocab, phrases)
    skills = {}
    for a in agents:
        lines = []
        for s in team_spec.tbox:
            if team_spec.owner_t[s.axiom_id] != a:
                continue
            premises, conclusions = patterns(s)
            lines.extend(renderer.rule(premises, c).rstrip('.') for c in conclusions)
        skills[a] = tuple(sorted(lines))
    something = lambda p: renderer.lexicon.phrase(p, vocab.predicates.get(p, 1))
    receives = {a: tuple('something {}{}'.format(something(p), ' something'
                                                  if vocab.predicates.get(p, 1) == 2
                                                  and p not in renderer.lexicon.nouns else '')
                         for p in held.get(a, [])) for a in agents}
    query = 'something ' + something(family_spec.query.predicate)
    return TeamText({a: a for a in agents}, skills, receives, query, family_spec.answering_agent,
                    tuple(sorted(agents)))


def _rename_skill(skill, rename):
    from ..logics.el import And, Exists, Name, Subsumption
    from ..logics.operational_el import RoleInclusion

    def concept(c):
        if isinstance(c, Name):
            return Name(rename(c.name))
        if isinstance(c, And):
            return And(tuple(concept(x) for x in c.conjuncts))
        if isinstance(c, Exists):
            return Exists(rename(c.role), concept(c.filler))
        raise ValueError('unsupported concept')
    if isinstance(skill, RoleInclusion):
        return RoleInclusion(skill.axiom_id, rename(skill.sub), rename(skill.sup))
    return Subsumption(skill.axiom_id, concept(skill.lhs), concept(skill.rhs))
