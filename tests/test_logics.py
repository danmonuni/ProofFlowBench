"""The three backends, and the properties the exact track depends on."""

from __future__ import annotations

import pytest

from proofflow.core.backend import available, get_backend
from proofflow.core.normal import CompilationError
from proofflow.core.terms import Const, atom, var
from proofflow.logics.datalog import Clause, DatalogProgram, evaluate
from proofflow.logics.el import (EL, ConceptAssertion, ELOntology, Exists, Name,
                                 RoleAssertion, Subsumption, conj,
                                 instance_query, subsumption_query)
from proofflow.logics.horn import (HORN, HornFact, HornRule, HornTheory,
                                   atom_ranking, validate)
from proofflow.proof.proofs import minimal_proofs


def test_registry_has_three_logics():
    assert set(available()) == {"horn", "datalog", "el"}
    assert get_backend("horn") is HORN


# -- Horn: the fragment's restrictions ---------------------------------


def test_horn_compiles_confluence(confluence_theory):
    theory = HORN.compile(confluence_theory)
    assert theory.logic == "horn"
    assert len(theory.steps) == 4
    assert atom("q") in theory.derived


def test_horn_rejects_recursion():
    theory = HornTheory(
        facts=(),
        rules=(HornRule("x", (atom("a"),), atom("b")),
               HornRule("y", (atom("b"),), atom("a"))))
    with pytest.raises(CompilationError, match="recursive"):
        validate(theory)


def test_horn_rejects_repeated_premise():
    with pytest.raises(CompilationError, match="repeats a premise"):
        HornRule("r", (atom("a"), atom("a")), atom("b"))


def test_horn_rejects_non_ground():
    theory = HornTheory(facts=(), rules=(HornRule("r", (atom("a", var("X")),), atom("b")),))
    with pytest.raises(CompilationError, match="non-ground"):
        validate(theory)


def test_horn_rejects_double_assertion():
    theory = HornTheory(facts=(HornFact("f1", atom("a")), HornFact("f2", atom("a"))),
                        rules=())
    with pytest.raises(CompilationError, match="asserted twice"):
        validate(theory)


def test_atom_ranking_orders_premises_before_conclusions(confluence_theory):
    rank = atom_ranking(confluence_theory)
    for rule in confluence_theory.rules:
        for premise in rule.premises:
            assert rank[premise] < rank[rule.conclusion]


# -- Datalog: variables, recursion, and redundant firings ---------------


@pytest.fixture
def cyclic_graph_program():
    X, Y, Z = var("X"), var("Y"), var("Z")
    return DatalogProgram((
        Clause("f1", atom("edge", "a", "b")),
        Clause("f2", atom("edge", "b", "c")),
        Clause("f3", atom("edge", "c", "a")),
        Clause("r1", atom("path", X, Y), (atom("edge", X, Y),)),
        Clause("r2", atom("path", X, Z), (atom("edge", X, Y), atom("path", Y, Z))),
    ))


def test_datalog_computes_transitive_closure(cyclic_graph_program):
    theory = evaluate(cyclic_graph_program)
    for a in "abc":
        for b in "abc":
            assert atom("path", a, b) in theory.derived


def test_datalog_records_redundant_firings(cyclic_graph_program):
    """Redundant firings are the OR alternatives; dropping them loses proofs."""
    theory = evaluate(cyclic_graph_program)
    conclusions = [s.conclusion for s in theory.steps]
    assert len(conclusions) > len(set(conclusions))


def test_recursion_does_not_produce_circular_proofs(cyclic_graph_program):
    """The provenance fixpoint excludes support that goes through itself."""
    theory = evaluate(cyclic_graph_program)
    proofs = minimal_proofs(theory, atom("path", "a", "c"))
    assert len(proofs) == 1
    proof = proofs.proofs[0]
    assert proof.size == 2
    proof.topological_order()  # raises if not well founded


def test_datalog_rejects_unsafe_clause():
    X, Y = var("X"), var("Y")
    with pytest.raises(CompilationError, match="unsafe"):
        Clause("bad", atom("p", X, Y), (atom("q", X),))


def test_datalog_rejects_duplicate_clause_ids():
    with pytest.raises(CompilationError, match="duplicate clause id"):
        DatalogProgram((Clause("f", atom("a")), Clause("f", atom("b"))))


# -- EL ----------------------------------------------------------------


@pytest.fixture
def site_ontology():
    """``Surveyed and Calibrated imply Ready``, with the conjuncts split."""
    return ELOntology(
        tbox=(Subsumption("ax_ready", conj(Name("Surveyed"), Name("Calibrated")),
                          Name("Ready")),
              Subsumption("ax_deploy", Name("Ready"),
                          Exists("hasStatus", Name("Deployable"))),
              Subsumption("ax_green", Exists("hasStatus", Name("Deployable")),
                          Name("GreenLight"))),
        abox=(ConceptAssertion("obs_s", "a", Name("Surveyed")),
              ConceptAssertion("obs_c", "a", Name("Calibrated"))),
        name="site")


def test_el_derives_through_conjunction_and_existential(site_ontology):
    theory = EL.compile(site_ontology)
    assert instance_query("Ready", "a") in theory.derived
    assert instance_query("GreenLight", "a") in theory.derived


def test_el_needs_both_conjuncts(site_ontology):
    """Removing one observation must remove the conclusion: open world, not false."""
    reduced = ELOntology(site_ontology.tbox, site_ontology.abox[:1], name="partial")
    theory = EL.compile(reduced)
    assert instance_query("Ready", "a") not in theory.derived


def test_el_justification_names_the_modeller_axioms(site_ontology):
    theory = EL.compile(site_ontology)
    proofs = minimal_proofs(theory, instance_query("GreenLight", "a"))
    assert len(proofs) == 1
    roots = {theory.root_source(s.source) for s in proofs.proofs[0].steps}
    assert {"ax_ready", "ax_deploy", "ax_green", "obs_s", "obs_c"} <= roots


def test_el_normalisation_keeps_one_owner_per_axiom(site_ontology):
    """Generated clauses resolve to the axiom the modeller wrote."""
    theory = EL.compile(site_ontology)
    for sid, item in theory.sources.items():
        if item.parent is not None:
            assert theory.root_source(sid) in {
                a.axiom_id for a in site_ontology.tbox + site_ontology.abox}


def test_el_role_assertion_supports_instance_query():
    onto = ELOntology(
        tbox=(Subsumption("ax", Exists("partOf", Name("Critical")), Name("Escalated")),),
        abox=(RoleAssertion("r1", "partOf", "bolt", "wing"),
              ConceptAssertion("c1", "wing", Name("Critical"))),
        name="parts")
    theory = EL.compile(onto)
    assert instance_query("Escalated", "bolt") in theory.derived


def test_el_subsumption_query():
    onto = ELOntology(
        tbox=(Subsumption("a1", Name("Dog"), Name("Mammal")),
              Subsumption("a2", Name("Mammal"), Name("Animal"))),
        name="taxonomy")
    theory = EL.compile(onto)
    assert subsumption_query("Dog", "Animal") in theory.derived
