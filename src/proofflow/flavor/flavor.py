"""A flavor: one configuration of the three presentation variables.

Renaming, linguistic rendering and role framing are
configurable independently.  A :class:`Flavor` is exactly a choice of the
three, plus the parser that inverts its renderer, and :meth:`verify` runs the
round-trip contract before the flavor is used for anything.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ..core.instance import AgentView, Instance
from ..core.terms import Atom
from ..logics.horn import HornTheory
from .framing import RoleFraming, build_directory
from .language import (ControlledEnglishParser, ControlledEnglishRenderer,
                       InvarianceReport, Parser, Renderer, SymbolicParser,
                       SymbolicRenderer, check_invariance)
from .renaming import IDENTITY, Renaming, lexicon_renaming, nonce_renaming, theory_symbols


@dataclass(frozen=True)
class Flavor:
    """Renaming + rendering + framing, with an invertible parser."""

    name: str
    renaming: Renaming = IDENTITY
    renderer: Renderer = field(default_factory=SymbolicRenderer)
    parser: Parser = field(default_factory=SymbolicParser)
    framing: RoleFraming = field(default_factory=RoleFraming)
    #: Set when the vocabulary deliberately contradicts world knowledge, so a
    #: reader of the results knows the rules, not the world, are authoritative.
    counterfactual: bool = False
    #: ``"plain"`` shows agent ids as they are; ``"opaque"`` replaces them by
    #: seeded nonce words (the ``abstract`` presentation), so role names cannot
    #: leak domain meaning either.
    agent_names: str = "plain"
    seed: int = 0

    def agent_map(self, agents: Sequence[str]) -> Dict[str, str]:
        """Base agent id -> the name this flavor shows (injective)."""
        if self.agent_names == "plain":
            return {a: a for a in agents}
        if self.agent_names == "opaque":
            from .presentation import opaque_agents
            return opaque_agents(agents, self.seed)
        raise ValueError("agent_names must be 'plain' or 'opaque'")

    def verify(self, theory: HornTheory) -> InvarianceReport:
        return check_invariance(theory, self.renaming, self.renderer, self.parser)

    def atom(self, a: Atom) -> str:
        return self.renderer.atom(self.renaming.atom(a))

    def clause(self, a: Atom) -> str:
        return self.renderer.clause(self.renaming.atom(a))

    def rule(self, premises: Sequence[Atom], conclusion: Atom) -> str:
        return self.renderer.rule(
            [self.renaming.atom(p) for p in premises], self.renaming.atom(conclusion))

    def describe(self) -> str:
        return "flavor {} [renaming={}, renderer={}, framing={}{}]".format(
            self.name, self.renaming.name, self.renderer.name, self.framing.mode,
            ", counterfactual" if self.counterfactual else "")


@dataclass(frozen=True)
class RenderedView:
    """One agent's prompt material, with everything needed to reproduce it."""

    agent: str
    flavor: str
    renderer_version: str
    query: str
    facts: Tuple[str, ...]
    rules: Tuple[str, ...]
    peers: Tuple[str, ...]
    directory: Optional[Mapping[str, str]]
    text: str
    token_estimate: int

    def describe(self) -> str:  # pragma: no cover - reporting aid
        return self.text


def render_view(instance: Instance, agent: str, flavor: Flavor,
                with_directory: bool = True,
                budget: Optional[int] = None) -> RenderedView:
    """Render one agent's permitted view under a flavor.

    The view comes from :meth:`Instance.public_view`, so the flavor layer
    cannot widen what an agent sees.  It renders; it does not decide access.
    """
    view = instance.public_view(agent, budget=budget)
    shown = flavor.agent_map(instance.agents)
    directory = None
    if with_directory and flavor.framing.mode != "none":
        directory = build_directory(instance.theory, instance.ownership, flavor.framing,
                                    rename=flavor.renaming.predicate)

    facts = tuple(flavor.atom(a) for a in _atoms_of(instance, agent))
    rules = tuple(flavor.rule(p, c) for p, c in _rules_of(instance, agent))
    query = flavor.clause(instance.query)

    lines: List[str] = []
    lines.append("You are {}.".format(shown[agent]))
    if directory and agent in directory:
        lines.append("Your role: {}.".format(directory[agent]))
    lines.append("")
    lines.append("What you know:")
    lines.extend("  " + f for f in facts)
    if rules:
        lines.append("")
        lines.append("What you can establish:")
        lines.extend("  " + r for r in rules)
    lines.append("")
    lines.append("Other participants: {}.".format(", ".join(shown[p] for p in view.peers)))
    if directory:
        for peer in view.peers:
            if peer in directory:
                lines.append("  {}: {}".format(shown[peer], directory[peer]))
    lines.append("")
    lines.append("Question: is it the case that {}?".format(query))
    if view.is_answering_agent:
        lines.append("You are the participant who must answer.")
    if budget is not None:
        lines.append("Message budget: {}.".format(budget))
    text = "\n".join(lines)

    return RenderedView(
        agent=agent,
        flavor=flavor.name,
        renderer_version=flavor.renderer.version,
        query=query,
        facts=facts,
        rules=rules,
        peers=tuple(shown[p] for p in view.peers),
        directory={shown[a]: d for a, d in directory.items()} if directory else None,
        text=text,
        token_estimate=len(text.split()),
    )


def _atoms_of(instance: Instance, agent: str) -> Tuple[Atom, ...]:
    return tuple(sorted(instance.ownership.facts_of(instance.theory, agent), key=str))


def _rules_of(instance: Instance, agent: str):
    out = []
    seen = set()
    for step in instance.local_steps(agent):
        root = instance.theory.root_source(step.source)
        key = (root, step.premises, step.conclusion)
        if key in seen:
            continue
        seen.add(key)
        out.append((tuple(sorted(step.premises, key=str)), step.conclusion))
    return tuple(out)


# -- the standard flavor set -------------------------------------------


#: A small familiar-domain vocabulary and a counterfactual one over the same
#: words, so the two conditions differ in plausibility and not in length.
DOMAIN_VOCABULARY = (
    "surveyed", "calibrated", "sealed", "inspected", "certified", "logged",
    "ready", "cleared", "operational", "released", "archived", "verified",
    "staged", "audited", "commissioned", "approved",
)
ENTITY_VOCABULARY = ("depot", "site", "unit", "batch", "array", "module",
                     "vessel", "channel")


def standard_flavors(theory: HornTheory, seed: int = 0,
                     framing: Optional[RoleFraming] = None) -> Tuple[Flavor, ...]:
    """The four renderings, over one base theory.

    Symbols, controlled English with nonce predicates, familiar domain
    language, and counterfactual domain language.  All four share the same
    formal support; only presentation differs, which is the paired-ablation
    design the section asks for.
    """
    builders = _builders(theory, seed, framing)
    return tuple(builders[name]() for name in ("symbolic", "nonce", "domain", "counterfactual"))


def _builders(theory: HornTheory, seed: int = 0, framing: Optional[RoleFraming] = None, phrases=None):
    """Lazy constructors, so one flavor never fails because another cannot be built."""
    from .presentation import Vocabulary, discursive_language, opaque_renaming
    framing = framing or RoleFraming()
    predicates, constants = theory_symbols(theory)
    english = ControlledEnglishRenderer()
    parser = ControlledEnglishParser()
    reserved = english.grammar.reserved_words()

    def discursive() -> Flavor:
        renderer, reader = discursive_language(Vocabulary.of_theory(theory), phrases)
        return Flavor("discursive", IDENTITY, renderer, reader, framing, seed=seed)

    return {
        # The three first-class presentations (see flavor.presentation).
        "abstract": lambda: Flavor("abstract", opaque_renaming(Vocabulary.of_theory(theory), seed),
                                   SymbolicRenderer(), SymbolicParser(), framing,
                                   agent_names="opaque", seed=seed),
        "symbolic": lambda: Flavor("symbolic", IDENTITY, SymbolicRenderer(), SymbolicParser(), framing),
        "discursive": discursive,
        # Legacy flavors, kept so saved results reproduce.
        "nonce": lambda: Flavor("nonce", nonce_renaming(predicates, constants, seed=seed, name="nonce",
                                                        reserved=reserved), english, parser, framing),
        "domain": lambda: Flavor("domain", lexicon_renaming(
            predicates, DOMAIN_VOCABULARY, constants, ENTITY_VOCABULARY, name="domain",
            renderer=english), english, parser, framing),
        "counterfactual": lambda: Flavor("counterfactual", lexicon_renaming(
            predicates, tuple(reversed(DOMAIN_VOCABULARY)), constants, ENTITY_VOCABULARY,
            name="counterfactual", renderer=english), english, parser, framing, counterfactual=True),
        "english": lambda: Flavor("english", IDENTITY, english, parser, framing),
    }


def flavor_by_name(theory: HornTheory, name: str, seed: int = 0,
                   framing: Optional[RoleFraming] = None, phrases=None) -> Flavor:
    """A presentation (``abstract``, ``symbolic``, ``discursive``) or a legacy flavor.

    The three presentations are the benchmark's named conditions (see
    :mod:`proofflow.flavor.presentation`). The legacy names are those of
    :func:`standard_flavors` plus ``"english"``: ``english`` keeps the theory's own names and renders them in controlled
    English. For hand-built families with meaningful names (the EL catalogue)
    it is the realistic condition; ``domain`` instead substitutes a generic
    vocabulary. ``phrases`` (predicate -> verbalisation) is a dataset's
    hand-written discursive mapping. Every flavor's render/parse round trip
    is checked here.
    """
    builders = _builders(theory, seed, framing, phrases)
    if name not in builders:
        raise ValueError("unknown flavor {!r}; choose from {}".format(name, sorted(builders)))
    flavor = builders[name]()
    report = flavor.verify(theory)
    if not report.holds:
        raise ValueError("flavor {} fails its round trip: {}".format(name, report.explain()))
    return flavor

