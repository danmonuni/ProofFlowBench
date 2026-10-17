"""The minimality proposition, and the distinctions it rests on."""

from __future__ import annotations

import pytest

from proofflow.core.instance import Instance
from proofflow.core.terms import atom
from proofflow.logics.horn import HORN, HornFact, HornRule, HornTheory
from proofflow.partition.ownership import Ownership
from proofflow.proof.proofs import minimal_proofs
from proofflow.proof.provenance import (BooleanSemiring, LineageSemiring,
                                        TropicalSemiring, WhyProvenance, annotate)
from proofflow.topology.audit import audit_instance
from proofflow.topology.reachability import solves
from proofflow.topology.requirements import Transmission


# -- the worked example -------------------------------------------------


def test_confluence_requires_exactly_three_transmissions(confluence):
    """(A,C,u), (B,C,v), (C,D,w) on A -> C <- B, then C -> D."""
    requirement = confluence.requirements().exact()
    assert requirement.transmissions == frozenset({
        Transmission("A", "C", atom("u")),
        Transmission("B", "C", atom("v")),
        Transmission("C", "D", atom("w")),
    })
    assert requirement.message_count == 3
    assert requirement.channels == frozenset({("A", "C"), ("B", "C"), ("C", "D")})


def test_sending_u_to_d_cannot_substitute_for_c_to_d(confluence):
    """D does not own the rule deriving w, so the answer must come from C."""
    assert not solves(confluence.theory, confluence.ownership,
                      {("A", "D"), ("B", "D")}, atom("q"))


def test_every_required_channel_is_necessary(confluence):
    full = confluence.requirements().exact().channels
    for edge in full:
        assert not solves(confluence.theory, confluence.ownership, full - {edge},
                          atom("q"))


def test_irrelevant_channels_do_not_hurt(confluence):
    full = confluence.requirements().exact().channels
    extra = full | {("D", "A"), ("A", "B")}
    assert solves(confluence.theory, confluence.ownership, extra, atom("q"))


def test_shortcut_rule_invalidates_the_planted_requirements(confluence_with_shortcut):
    """A planted-DAG failure mode, caught by re-deriving support."""
    family = confluence_with_shortcut.requirements()
    assert len(family.requirements) == 2
    assert family.min_messages == 0
    assert family.unavoidable_channels == frozenset()
    with pytest.raises(ValueError, match="no unique"):
        family.exact()


def test_audit_battery_passes_on_both_variants(confluence, confluence_with_shortcut):
    for instance in (confluence, confluence_with_shortcut):
        report = audit_instance(instance)
        assert report.passed, str(report)


# -- three distinctions -----------------------------------------------


def test_unique_answer_does_not_imply_unique_proof(confluence_with_shortcut):
    proofs = confluence_with_shortcut.proofs()
    assert len(proofs) == 2
    assert all(p.query == atom("q") for p in proofs)


def test_acyclic_proof_can_project_to_a_cyclic_agent_graph():
    """A derives u, B derives v from u, A derives q from v: A -> B -> A."""
    theory = HornTheory(
        facts=(HornFact("f", atom("p")),),
        rules=(HornRule("r1", (atom("p"),), atom("u")),
               HornRule("r2", (atom("u"),), atom("v")),
               HornRule("r3", (atom("v"),), atom("q"))),
        name="revisit")
    ownership = Ownership(agents=("A", "B"),
                          owner={"f": "A", "r1": "A", "r2": "B", "r3": "A"},
                          answering_agent="A")
    instance = Instance(HORN.compile(theory), ownership, atom("q"))
    requirement = instance.requirements().exact()
    assert requirement.channels == frozenset({("A", "B"), ("B", "A")})
    assert not requirement.agent_graph_is_acyclic(("A", "B"))
    assert audit_instance(instance).passed


def test_zero_communication_instance():
    theory = HornTheory(
        facts=(HornFact("f", atom("p")),),
        rules=(HornRule("r", (atom("p"),), atom("q")),), name="local")
    ownership = Ownership(agents=("A", "B"), owner={"f": "A", "r": "A"},
                          answering_agent="A")
    instance = Instance(HORN.compile(theory), ownership, atom("q"))
    family = instance.requirements()
    assert family.min_messages == 0
    assert family.exact().transmissions == frozenset()
    assert audit_instance(instance).passed


def test_unreachable_query_is_reported_not_guessed():
    theory = HornTheory(facts=(HornFact("f", atom("p")),), rules=(), name="stuck")
    ownership = Ownership(agents=("A",), owner={"f": "A"}, answering_agent="A")
    instance = Instance(HORN.compile(theory), ownership, atom("q"))
    assert not instance.proofs().provable
    assert not instance.requirements().solvable
    report = audit_instance(instance)
    assert not report.passed
    assert "no minimal proof" in str(report)


# -- provenance ---------------------------------------------------------


def test_semirings_agree_with_each_other(confluence):
    theory = confluence.theory
    assert annotate(theory, BooleanSemiring()).get(atom("q")) is True
    assert annotate(theory, TropicalSemiring()).get(atom("q")) == 4.0
    lineage = annotate(theory, LineageSemiring()).get(atom("q"))
    assert lineage == frozenset({"fA", "fB", "fD", "rA", "rB", "rC", "rD"})
    why = annotate(theory, WhyProvenance()).get(atom("q"))
    assert len(why) == 1
    assert len(next(iter(why))) == 4


def test_truncated_enumeration_reports_incompleteness():
    theory = HornTheory(
        facts=tuple(HornFact("f{}".format(i), atom("p{}".format(i))) for i in range(6)),
        rules=tuple(HornRule("r{}".format(i), (atom("p{}".format(i)),), atom("q"))
                    for i in range(6)),
        name="many-proofs")
    normal = HORN.compile(theory)
    proofs = minimal_proofs(normal, atom("q"), cap=2)
    assert not proofs.complete
    assert "not complete ground truth" in proofs.note


def test_minimal_graphs_are_an_antichain(confluence_with_shortcut):
    graphs = confluence_with_shortcut.requirements().minimal_channel_graphs()
    assert graphs == (frozenset(),)


# -- the information boundary -------------------------------------------


def test_public_view_excludes_the_oracle(confluence):
    view = confluence.public_view("C")
    text = view.describe()
    assert "u & v -> w" in text or "w :- u, v" in text
    for secret in ("A -> C", "min_messages", "T*"):
        assert secret not in text
    assert view.facts == ()


def test_oracle_declares_completeness(confluence_with_shortcut):
    oracle = confluence_with_shortcut.oracle()
    assert oracle["minimal_proofs"] == 2
    assert oracle["proofs_complete"] is True
    assert oracle["min_messages"] == 0
