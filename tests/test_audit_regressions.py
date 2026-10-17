"""Regressions for defects found by auditing, and the invariants that held.

The property tests at the end are the ones worth keeping: they check the
claims the whole design rests on, against independent implementations rather
than against themselves.
"""

from __future__ import annotations

import itertools
import random

import pytest

from proofflow.bench.baselines import TOPOLOGIES, broadcast_team
from proofflow.bench.metrics import aggregate, evaluate_run, stability
from proofflow.core.terms import atom, var
from proofflow.flavor.language import (DEFAULT_GRAMMAR, PASSIVE_GRAMMAR,
                                       ControlledEnglishParser,
                                       ControlledEnglishRenderer, Grammar,
                                       RenderError, check_invariance)
from proofflow.flavor.renaming import Renaming, lexicon_renaming, nonce_renaming
from proofflow.generation.build import GeneratorSpec, generate
from proofflow.generation.shapes import CATALOGUE
from proofflow.logics.datalog import Clause, DatalogProgram, evaluate
from proofflow.logics.horn import HornFact, HornRule, HornTheory
from proofflow.proof.graph import ProofGraph
from proofflow.proof.proofs import minimal_proofs
from proofflow.runtime.agents import FixedChannelPolicy, OraclePolicy, SendNothing
from proofflow.runtime.engine import RunConfig, run, symbolic_agents
from proofflow.topology.reachability import reachable


# -- regression: the engine names a missing agent -------------------------


def test_missing_agent_policy_is_named(confluence):
    agents = symbolic_agents(confluence, lambda a: SendNothing())
    del agents["B"]
    with pytest.raises(KeyError, match="no policy supplied for agent"):
        run(confluence, agents)


# -- regression: aggregation must not mislabel or silently drop -----------


def test_aggregating_mixed_conditions_is_refused(confluence):
    trace = run(confluence, symbolic_agents(
        confluence, lambda a: OraclePolicy(confluence.requirements().exact())))
    alpha = evaluate_run(confluence, trace, condition="alpha")
    beta = evaluate_run(confluence, trace, condition="beta")
    with pytest.raises(ValueError, match="refusing to aggregate"):
        aggregate([alpha, beta])
    pooled = aggregate([alpha, beta], condition="pooled")
    assert pooled.condition == "pooled"


def test_stability_names_groups_with_no_cost_to_report(confluence):
    solved = evaluate_run(confluence, run(confluence, symbolic_agents(
        confluence, lambda a: OraclePolicy(confluence.requirements().exact()))),
        condition="oracle")
    failed = evaluate_run(confluence, run(confluence, symbolic_agents(
        confluence, lambda a: SendNothing())), condition="silent")
    spread = stability([solved, failed], measure="messages_given_success")
    assert "silent" in spread.undefined
    assert "silent" not in spread.values
    assert "no successful run" in spread.describe()


# -- regression: the grammar refuses vocabulary it cannot express ---------


@pytest.mark.parametrize("bad,reason", [
    ("and", "collides"),
    ("is", "collides"),
    ("then", "collides"),
    ("has been sealed", "not a single word"),
    ("sealed, ready", "not a single word"),
    ("séaled", "not a single word"),
])
def test_unrenderable_vocabulary_is_refused_at_the_boundary(bad, reason):
    theory = HornTheory(
        facts=(HornFact("f1", atom("p", "x")), HornFact("f2", atom("q", "x"))),
        rules=(HornRule("r1", (atom("p", "x"), atom("q", "x")), atom("r", "x")),))
    renaming = Renaming(predicates={"p": bad, "q": "ready", "r": "sealed"},
                        constants={"x": "depot"})
    with pytest.raises(RenderError, match=reason):
        check_invariance(theory, renaming, ControlledEnglishRenderer(),
                         ControlledEnglishParser())


def test_reserved_words_come_from_the_grammar_itself():
    assert "and" in DEFAULT_GRAMMAR.reserved_words()
    assert "then" in DEFAULT_GRAMMAR.reserved_words()
    assert "whenever" in PASSIVE_GRAMMAR.reserved_words()
    assert "then" not in PASSIVE_GRAMMAR.reserved_words()
    # A grammar that uses no bare words reserves none of the vocabulary.
    bare = Grammar(nullary="{p}", unary="{c} {p}", binary="{c1} {p} {c2}",
                   rule_template="{body} => {head}", conjunction=" & ")
    assert bare.reserved_words() == frozenset()


def test_lexicon_renaming_can_check_eagerly():
    with pytest.raises(RenderError, match="collides"):
        lexicon_renaming(["p", "q"], ["and", "ready"],
                         renderer=ControlledEnglishRenderer())


def test_nonce_renaming_avoids_reserved_words():
    reserved = PASSIVE_GRAMMAR.reserved_words()
    renaming = nonce_renaming([f"p{i}" for i in range(40)],
                              [f"c{i}" for i in range(40)],
                              seed=0, reserved=reserved)
    produced = set(renaming.predicates.values()) | set(renaming.constants.values())
    assert not (produced & reserved)


def test_standard_flavors_survive_the_stricter_grammar():
    theory = HornTheory(
        facts=(HornFact("f1", atom("surveyed", "site7")),),
        rules=(HornRule("r1", (atom("surveyed", "site7"),), atom("ready", "site7")),))
    from proofflow.flavor.flavor import standard_flavors
    for flavor in standard_flavors(theory, seed=0):
        assert flavor.verify(theory).holds, flavor.name


# -- property: the provenance fixpoint really is every minimal proof ------


def _brute_force_minimal_proofs(theory, query):
    """Every step subset deriving the query, reduced to an antichain."""
    steps = list(theory.steps)
    minimal = []
    for size in range(len(steps) + 1):
        for combo in itertools.combinations(steps, size):
            ids = frozenset(s.step_id for s in combo)
            if any(k <= ids for k in minimal):
                continue
            held = set(theory.facts)
            changed = True
            while changed:
                changed = False
                for step in combo:
                    if step.conclusion not in held and step.premises <= held:
                        held.add(step.conclusion)
                        changed = True
            if query in held:
                minimal.append(ids)
    return {frozenset(x) for x in minimal}


def test_minimal_proofs_match_brute_force_enumeration():
    """The deepest claim in the package, against an independent implementation."""
    rng = random.Random(0)
    checked = 0
    for _ in range(150):
        names = ["a{}".format(i) for i in range(rng.randint(3, 5))]
        clauses = [Clause("f{}".format(i), atom(name)) for i, name
                   in enumerate(rng.sample(names, rng.randint(1, 2)))]
        for i in range(rng.randint(1, 4)):
            head = rng.choice(names)
            body = rng.sample(names, rng.randint(1, min(2, len(names))))
            if head in body:
                continue
            clauses.append(Clause("r{}".format(i), atom(head),
                                  tuple(atom(b) for b in body)))
        theory = evaluate(DatalogProgram(tuple(clauses)))
        query = atom(rng.choice(names))
        sliced = ProofGraph(theory).slice(query).theory
        if len(sliced.steps) > 10:
            continue
        expected = _brute_force_minimal_proofs(sliced, query)
        if query in theory.facts and not any(s.conclusion == query
                                             for s in sliced.steps):
            expected = {frozenset()}
        assert {p.step_ids for p in minimal_proofs(theory, query)} == expected
        checked += 1
    assert checked > 50, "the property was barely exercised"


# -- property: two models of the same semantics must not disagree ---------


@pytest.mark.parametrize("shape_name", ["chain", "conjunction", "fork", "shared"])
@pytest.mark.parametrize("topology", ["full", "star", "chain", "random"])
def test_engine_and_reachability_agree(shape_name, topology):
    shape = CATALOGUE[shape_name](random.Random(0))
    instance, report = generate(GeneratorSpec(shape=shape, agents=4), seed=0)
    if not report.usable:
        pytest.skip("instance not usable")
    channels = frozenset(TOPOLOGIES[topology](instance, 0))
    trace = run(instance,
                symbolic_agents(instance, lambda a: FixedChannelPolicy(channels)),
                RunConfig(channels=channels, max_rounds=60))
    fixpoint = reachable(instance.theory, instance.ownership, channels)
    for agent in instance.agents:
        assert trace.holdings[agent] == fixpoint.holdings[agent]


@pytest.mark.parametrize("budget", [0, 1, 2, 3, 5])
def test_message_budget_is_never_exceeded(budget):
    from proofflow.runtime.agents import SendEverything
    shape = CATALOGUE["fork"](random.Random(0))
    instance, _ = generate(GeneratorSpec(shape=shape, agents=4), seed=0)
    trace = run(instance, symbolic_agents(instance, lambda a: SendEverything()),
                RunConfig(max_messages=budget, max_rounds=30))
    assert trace.message_count <= budget


# -- property: EL entailments, hand checked -------------------------------


def test_el_agrees_with_hand_checked_entailments():
    from proofflow.logics.el import (EL, ELOntology, Exists, Name, Subsumption,
                                     conj, subsumption_query)
    ontology = ELOntology(
        tbox=(Subsumption("a1", Name("A"), Name("B")),
              Subsumption("a2", Name("B"), Name("C")),
              Subsumption("a3", conj(Name("C"), Name("D")), Name("E")),
              Subsumption("a4", Name("A"), Name("D")),
              Subsumption("a5", Name("E"), Exists("r", Name("F"))),
              Subsumption("a6", Exists("r", Name("F")), Name("G")),
              Subsumption("a7", Name("X"), Exists("r", Name("A"))),
              Subsumption("a8", Exists("r", Name("B")), Name("Y"))),
        name="el-check")
    theory = EL.compile(ontology)
    for sub, sup in [("A", "B"), ("A", "C"), ("A", "D"), ("A", "E"),
                     ("A", "G"), ("E", "G"), ("X", "Y")]:
        assert subsumption_query(sub, sup) in theory.derived, (sub, sup)
    for sub, sup in [("B", "A"), ("C", "D"), ("D", "E"), ("B", "G"),
                     ("Y", "X"), ("F", "G")]:
        assert subsumption_query(sub, sup) not in theory.derived, (sub, sup)
