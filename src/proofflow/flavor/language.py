"""Controlled rendering and parsing, with an enforced invariance contract.

The contract:

    ``parse(render_phi(I)) = rename_phi(I)``

and immediately adds the qualification that matters: formal invariance does not
imply performance invariance.  The ground truth is held fixed *so that*
differences in reasoning, routing and recovery become the measurement.  A
renderer that changed what is derivable would destroy the experiment; a
renderer that changed nothing observable would not be an experiment at all.

Two renderers ship here.  Both are deterministic templates over the logical
form, and both are parsed by the same grammar, so a controlled-English instance
and a domain-language instance differ only in vocabulary unless the caller also
changes the renderer.  That separation is what makes the paired
ablations interpretable.
"""

from __future__ import annotations

import abc
import re
from dataclasses import dataclass, field
from typing import (Dict, FrozenSet, Iterable, List, Mapping, Optional,
                    Sequence, Set, Tuple)

from ..core.terms import Atom, Const, atom
from ..logics.horn import HornFact, HornRule, HornTheory
from .renaming import Renaming


class RenderError(Exception):
    pass


class ParseError(Exception):
    pass


class Renderer(abc.ABC):
    """Turns logical form into text."""

    name = "renderer"
    version = "1"

    @abc.abstractmethod
    def atom(self, a: Atom) -> str:
        """A standalone assertion, ending in a full stop."""

    @abc.abstractmethod
    def clause(self, a: Atom) -> str:
        """The same content as a subordinate clause, with no full stop."""

    @abc.abstractmethod
    def rule(self, premises: Sequence[Atom], conclusion: Atom) -> str:
        ...

    def theory(self, theory: HornTheory) -> str:
        lines = [self.atom(f.atom) for f in theory.facts]
        lines.extend(self.rule(r.premises, r.conclusion) for r in theory.rules)
        return "\n".join(lines)


class Parser(abc.ABC):
    """Recovers logical form from text a matching renderer produced."""

    name = "parser"

    @abc.abstractmethod
    def atom(self, text: str) -> Atom:
        ...

    @abc.abstractmethod
    def rule(self, text: str) -> Tuple[Tuple[Atom, ...], Atom]:
        ...

    def theory(self, text: str, fact_ids: Sequence[str],
               rule_ids: Sequence[str], name: str = "parsed") -> HornTheory:
        facts: List[HornFact] = []
        rules: List[HornRule] = []
        for line in (l.strip() for l in text.splitlines()):
            if not line:
                continue
            if self.is_rule(line):
                premises, conclusion = self.rule(line)
                rules.append(HornRule(rule_ids[len(rules)], premises, conclusion))
            else:
                facts.append(HornFact(fact_ids[len(facts)], self.atom(line)))
        return HornTheory(tuple(facts), tuple(rules), name=name)

    @abc.abstractmethod
    def is_rule(self, line: str) -> bool:
        ...


# -- symbolic -----------------------------------------------------------


class SymbolicRenderer(Renderer):
    """``p(a) & q(a) -> r(a)``.  The abstract end of the flavor axis."""

    name = "symbolic"

    def atom(self, a: Atom) -> str:
        return str(a) + "."

    def clause(self, a: Atom) -> str:
        return str(a)

    def rule(self, premises: Sequence[Atom], conclusion: Atom) -> str:
        return "{} -> {}.".format(" & ".join(str(p) for p in premises), conclusion)


_ATOM_RE = re.compile(r"^([A-Za-z_][A-Za-z0-9_]*)(?:\(([^()]*)\))?$")


class SymbolicParser(Parser):
    name = "symbolic"

    def is_rule(self, line: str) -> bool:
        return "->" in line

    def atom(self, text: str) -> Atom:
        text = text.strip().rstrip(".").strip()
        m = _ATOM_RE.match(text)
        if not m:
            raise ParseError("not an atom: {!r}".format(text))
        predicate, args = m.group(1), m.group(2)
        terms = tuple(Const(t.strip()) for t in args.split(",")) if args else ()
        return Atom(predicate, terms)

    def rule(self, text: str) -> Tuple[Tuple[Atom, ...], Atom]:
        text = text.strip().rstrip(".").strip()
        if "->" not in text:
            raise ParseError("not a rule: {!r}".format(text))
        body, head = text.split("->", 1)
        premises = tuple(self.atom(p) for p in body.split("&"))
        return premises, self.atom(head)


# -- controlled English -------------------------------------------------


@dataclass(frozen=True)
class Grammar:
    """The surface forms, kept in one place so a parser can invert them.

    Changing these strings is a *linguistic rendering* intervention,
    independent of any renaming.
    """

    nullary: str = "the condition {p} holds"
    unary: str = "{c} is {p}"
    binary: str = "{c1} is {p} of {c2}"
    rule_template: str = "If {body}, then {head}."
    conjunction: str = " and "
    fact_suffix: str = "."
    #: Capitalise the first letter of a sentence.  Invertible only while the
    #: vocabulary is lower case, so the renderer refuses rather than produce a
    #: rendering the parser cannot undo.
    capitalise: bool = True

    def reserved_words(self) -> FrozenSet[str]:
        """Words the templates contribute themselves.

        A symbol renamed to one of these makes the rendering ambiguous: a
        predicate called ``and`` turns ``p(x) & q(x)`` into "depot is and and
        depot is ready", which no parser can split correctly. The renderer
        refuses such a vocabulary rather than emit text the contract will later
        fail on.
        """
        words: Set[str] = set()
        for template in (self.nullary, self.unary, self.binary,
                         self.rule_template, self.conjunction):
            for token in re.findall(r"[A-Za-z0-9_]+", re.sub(r"\{[^}]*\}", " ", template)):
                words.add(token.lower())
        return frozenset(words)


DEFAULT_GRAMMAR = Grammar()

#: A second surface grammar with the same content, for length- and
#: order-controlled comparisons.
PASSIVE_GRAMMAR = Grammar(
    nullary="it is established that {p} holds",
    unary="{c} has been found to be {p}",
    binary="{c1} has been found to be {p} of {c2}",
    rule_template="Whenever {body}, it follows that {head}.",
    conjunction=" and also ",
)


class ControlledEnglishRenderer(Renderer):
    """Deterministic templates over the logical form.

    Predicate and constant names are used verbatim as words, so the vocabulary
    is set by the *renaming*, not here.  Nonce vocabulary and familiar domain
    vocabulary therefore share this renderer and differ only in the bijection
    applied first, which is what makes the two conditions comparable.
    """

    name = "controlled-english"

    #: A symbol has to survive the round trip as one token.
    SYMBOL = re.compile(r"^[A-Za-z0-9_]+$")

    def __init__(self, grammar: Grammar = DEFAULT_GRAMMAR) -> None:
        self.grammar = grammar
        self._reserved = grammar.reserved_words()

    def check_symbol(self, symbol: str, role: str) -> None:
        """Refuse a symbol this grammar cannot express or parse back.

        Called on every predicate and constant before it reaches a sentence, so
        a bad vocabulary fails where it was chosen rather than later, as an
        invariance mismatch whose cause is several steps away.
        """
        if not self.SYMBOL.match(symbol):
            raise RenderError(
                "{} {!r} is not a single word; the controlled grammar can only "
                "place symbols matching [A-Za-z0-9_]+ into a sentence and read "
                "them back".format(role, symbol))
        if symbol.lower() in self._reserved:
            raise RenderError(
                "{} {!r} collides with a word this grammar uses itself ({}); "
                "the rendering would be ambiguous. Choose a different "
                "vocabulary or a grammar that does not use that word".format(
                    role, symbol, ", ".join(sorted(self._reserved))))

    def _words(self, a: Atom) -> str:
        g = self.grammar
        self.check_symbol(a.predicate, "predicate")
        names = [t.name for t in a.terms]
        for name in names:
            self.check_symbol(name, "constant")
        if a.arity == 0:
            return g.nullary.format(p=a.predicate)
        if a.arity == 1:
            return g.unary.format(c=names[0], p=a.predicate)
        if a.arity == 2:
            return g.binary.format(c1=names[0], p=a.predicate, c2=names[1])
        raise RenderError(
            "the controlled grammar covers arities 0 to 2; got {}".format(a.arity))

    def _open(self, text: str, template: str) -> str:
        """Capitalise only when the sentence opens with substituted content.

        A template that already starts with a literal word ("If ...") supplies
        its own capital, and capitalising again would be a no-op the parser
        would have to guess at.
        """
        if not self.grammar.capitalise or not text or not template.startswith("{"):
            return text
        if text[0].isupper():
            raise RenderError(
                "sentence-initial capitalisation is not invertible for the "
                "symbol {!r}: it already begins with an upper-case letter. Use "
                "a lower-case vocabulary or set capitalise=False".format(
                    text.split()[0]))
        return text[0].upper() + text[1:]

    def _template_for(self, a: Atom) -> str:
        g = self.grammar
        return (g.nullary, g.unary, g.binary)[a.arity]

    def atom(self, a: Atom) -> str:
        return self._open(self._words(a), self._template_for(a)) + self.grammar.fact_suffix

    def clause(self, a: Atom) -> str:
        return self._words(a)

    def rule(self, premises: Sequence[Atom], conclusion: Atom) -> str:
        body = self.grammar.conjunction.join(self.clause(p) for p in premises)
        return self._open(
            self.grammar.rule_template.format(body=body, head=self.clause(conclusion)),
            self.grammar.rule_template)


def _template_to_regex(template: str, fields: Sequence[str]) -> "re.Pattern":
    pattern = re.escape(template)
    for f in fields:
        pattern = pattern.replace(re.escape("{" + f + "}"),
                                  "(?P<{}>[A-Za-z0-9_]+)".format(f))
    return re.compile("^" + pattern + "$", re.IGNORECASE)


class ControlledEnglishParser(Parser):
    """Inverts :class:`ControlledEnglishRenderer` for the same grammar.

    The parser is strict: anything it cannot match raises rather than guessing.
    A lenient parser would let a rendering bug pass the invariance check, which
    is the one thing this component exists to prevent.
    """

    name = "controlled-english"

    def __init__(self, grammar: Grammar = DEFAULT_GRAMMAR) -> None:
        self.grammar = grammar
        self._nullary = _template_to_regex(grammar.nullary, ("p",))
        self._unary = _template_to_regex(grammar.unary, ("c", "p"))
        self._binary = _template_to_regex(grammar.binary, ("c1", "p", "c2"))
        head, sep, tail = grammar.rule_template.partition("{body}")
        mid, sep2, end = tail.partition("{head}")
        self._rule = re.compile(
            "^" + re.escape(head) + "(?P<body>.+?)" + re.escape(mid)
            + "(?P<head>.+?)" + re.escape(end) + "$", re.IGNORECASE)

    def is_rule(self, line: str) -> bool:
        return self._rule.match(
            self._candidate(line.strip(), self.grammar.rule_template)) is not None

    def _close(self, text: str) -> str:
        """Undo the renderer's sentence-initial capitalisation."""
        if self.grammar.capitalise and text and text[0].isupper():
            return text[0].lower() + text[1:]
        return text

    def _candidate(self, text: str, template: str) -> str:
        """De-capitalise only for templates that open with substituted content.

        Decided from the grammar rather than by trying both spellings: a
        template opening with a literal word supplies its own capital, and
        guessing would silently accept ``Depot is certified`` as the constant
        ``Depot`` in one form and ``depot`` in another.
        """
        return self._close(text) if template.startswith("{") else text

    def atom(self, text: str) -> Atom:
        text = text.strip()
        if text.endswith(self.grammar.fact_suffix) and self.grammar.fact_suffix:
            text = text[: -len(self.grammar.fact_suffix)]
        text = text.strip()
        g = self.grammar
        for regex, template, build in (
            (self._binary, g.binary,
             lambda m: atom(m.group("p"), m.group("c1"), m.group("c2"))),
            (self._unary, g.unary, lambda m: atom(m.group("p"), m.group("c"))),
            (self._nullary, g.nullary, lambda m: atom(m.group("p"))),
        ):
            m = regex.match(self._candidate(text, template))
            if m:
                return build(m)
        raise ParseError("no controlled-grammar form matches {!r}".format(text))

    def rule(self, text: str) -> Tuple[Tuple[Atom, ...], Atom]:
        m = self._rule.match(
            self._candidate(text.strip(), self.grammar.rule_template))
        if not m:
            raise ParseError("not a rule in this grammar: {!r}".format(text))
        body = m.group("body")
        premises = tuple(self.atom(p) for p in body.split(self.grammar.conjunction))
        return premises, self.atom(m.group("head"))


# -- the contract -------------------------------------------------------


@dataclass(frozen=True)
class InvarianceReport:
    """Whether ``parse(render_phi(I)) = rename_phi(I)`` held."""

    holds: bool
    renderer: str
    renaming: str
    mismatches: Tuple[str, ...] = ()
    rendered: str = ""

    def explain(self) -> str:
        if self.holds:
            return ("invariance holds: parsing the {} rendering under renaming "
                    "{} reproduces the renamed theory".format(self.renderer, self.renaming))
        return "invariance FAILS ({} mismatch(es)):\n  {}".format(
            len(self.mismatches), "\n  ".join(self.mismatches))


def check_invariance(theory: HornTheory, renaming: Renaming,
                     renderer: Renderer, parser: Parser) -> InvarianceReport:
    """Render under a renaming, parse it back, and compare with the renaming.

    This is a contract for a *controlled* language.  Unrestricted prose needs semantic review instead, and that generating
    prose from a logical form does not certify equivalence; the check below is
    therefore not applicable to a free-text renderer and
    :mod:`proofflow.flavor.generative` says so where it matters.
    """
    expected = renaming.theory(theory)
    rendered = renderer.theory(expected)
    mismatches: List[str] = []
    try:
        recovered = parser.theory(
            rendered,
            fact_ids=[f.fact_id for f in expected.facts],
            rule_ids=[r.rule_id for r in expected.rules],
            name=expected.name,
        )
    except ParseError as exc:
        return InvarianceReport(False, renderer.name, renaming.name,
                                ("parse failed: {}".format(exc),), rendered)

    exp_facts = {f.fact_id: f.atom for f in expected.facts}
    got_facts = {f.fact_id: f.atom for f in recovered.facts}
    for fid, a in sorted(exp_facts.items()):
        if got_facts.get(fid) != a:
            mismatches.append("fact {}: expected {}, recovered {}".format(
                fid, a, got_facts.get(fid)))
    exp_rules = {r.rule_id: (frozenset(r.premises), r.conclusion) for r in expected.rules}
    got_rules = {r.rule_id: (frozenset(r.premises), r.conclusion) for r in recovered.rules}
    for rid, spec in sorted(exp_rules.items()):
        if got_rules.get(rid) != spec:
            mismatches.append("rule {}: expected {}, recovered {}".format(
                rid, spec, got_rules.get(rid)))
    return InvarianceReport(not mismatches, renderer.name, renaming.name,
                            tuple(mismatches), rendered)
