"""Every backend through the whole stack.

The claim the architecture makes is that proof extraction, ownership
projection, topology derivation, auditing and execution are written once and
work for any logic that reports a derivation record.  These tests are what make
that claim falsifiable: they run a description-logic ontology and a recursive
Datalog program through exactly the code path the Horn exact track uses.
"""

from __future__ import annotations

import pytest

import proofflow
from proofflow.core.instance import Instance
from proofflow.core.terms import atom, var
from proofflow.logics.datalog import Clause, DatalogProgram
from proofflow.logics.el import (ConceptAssertion, ELOntology, Exists, Name,
                                 RoleAssertion, Subsumption, conj, instance_query)
from proofflow.partition.ownership import PUBLIC, Ownership, assign
from proofflow.runtime.agents import OraclePolicy, SendEverything, SendNothing
from proofflow.runtime.engine import run, symbolic_agents
from proofflow.topology.audit import audit_instance


def _check_stack(instance: Instance, expected_messages: int) -> None:
    """One instance, the whole pipeline, whatever logic produced it."""
    assert instance.proofs().provable
    report = audit_instance(instance)
    assert report.passed, str(report)

    requirement = instance.requirements().exact()
    assert requirement.message_count == expected_messages

    oracle = run(instance, symbolic_agents(instance, lambda a: OraclePolicy(requirement)))
    assert oracle.solved
    assert oracle.message_count == expected_messages

    silent = run(instance, symbolic_agents(instance, lambda a: SendNothing()))
    assert silent.solved == (expected_messages == 0)

    broadcast = run(instance, symbolic_agents(instance, lambda a: SendEverything()))
    assert broadcast.solved
    assert broadcast.message_count >= expected_messages


def test_description_logic_instance_through_the_whole_stack():
    """Description logic, distributed: two agents observe, a third owns the axiom."""
    ontology = ELOntology(
        tbox=(Subsumption("ax_ready", conj(Name("Surveyed"), Name("Calibrated")),
                          Name("Ready")),),
        abox=(ConceptAssertion("obs_s", "a", Name("Surveyed")),
              ConceptAssertion("obs_c", "a", Name("Calibrated"))),
        name="site")
    theory = proofflow.get_backend("el").compile(ontology)

    owner = {"obs_s": "surveyor", "obs_c": "metrologist", "ax_ready": "planner"}
    owner.update({sid: PUBLIC for sid in theory.ownable_sources()
                  if sid.startswith("__init_")})
    ownership = Ownership(agents=("surveyor", "metrologist", "planner"),
                          owner=owner, answering_agent="planner")
    instance = Instance(theory, ownership, instance_query("Ready", "a"),
                        instance_id="el-site")

    # Both observations must reach the planner: the axiom is a conjunction, so
    # neither observer can substitute for the other.
    _check_stack(instance, expected_messages=2)
    senders = {t.sender for t in instance.requirements().exact().transmissions}
    assert senders == {"surveyor", "metrologist"}


def test_description_logic_calculus_initialisation_needs_no_transmission():
    """Public calculus facts must not appear as communication requirements."""
    ontology = ELOntology(
        tbox=(Subsumption("ax", Name("Dog"), Name("Mammal")),),
        abox=(ConceptAssertion("obs", "rex", Name("Dog")),),
        name="taxonomy")
    theory = proofflow.get_backend("el").compile(ontology)
    owner = {"obs": "vet", "ax": "biologist"}
    owner.update({sid: PUBLIC for sid in theory.ownable_sources()
                  if sid.startswith("__init_")})
    ownership = Ownership(agents=("vet", "biologist"), owner=owner,
                          answering_agent="biologist")
    instance = Instance(theory, ownership, instance_query("Mammal", "rex"))
    requirement = instance.requirements().exact()
    assert all("__init_" not in str(t.atom) for t in requirement.transmissions)
    _check_stack(instance, expected_messages=requirement.message_count)


def test_el_existential_chain_across_three_agents():
    ontology = ELOntology(
        tbox=(Subsumption("ax_part", Exists("partOf", Name("Critical")),
                          Name("Escalated")),
              Subsumption("ax_esc", Name("Escalated"), Name("Reviewed"))),
        abox=(RoleAssertion("r1", "partOf", "bolt", "wing"),
              ConceptAssertion("c1", "wing", Name("Critical"))),
        name="parts")
    theory = proofflow.get_backend("el").compile(ontology)
    owner = {"r1": "assembly", "c1": "safety", "ax_part": "triage", "ax_esc": "triage"}
    owner.update({sid: PUBLIC for sid in theory.ownable_sources()
                  if sid.startswith("__init_")})
    ownership = Ownership(agents=("assembly", "safety", "triage"), owner=owner,
                          answering_agent="triage")
    instance = Instance(theory, ownership, instance_query("Reviewed", "bolt"))
    assert audit_instance(instance).passed
    assert instance.requirements().exact().message_count >= 2


def test_recursive_datalog_instance_through_the_whole_stack():
    """Recursion, alternative proofs, and an agent projection that cycles."""
    X, Y, Z = var("X"), var("Y"), var("Z")
    program = DatalogProgram((
        Clause("e1", atom("edge", "a", "b")),
        Clause("e2", atom("edge", "b", "c")),
        Clause("base", atom("path", X, Y), (atom("edge", X, Y),)),
        Clause("step", atom("path", X, Z), (atom("edge", X, Y), atom("path", Y, Z))),
    ))
    theory = proofflow.get_backend("datalog").compile(program)
    ownership = Ownership(
        agents=("north", "south", "hub"),
        owner={"e1": "north", "e2": "south", "base": "hub", "step": "hub"},
        answering_agent="hub")
    instance = Instance(theory, ownership, atom("path", "a", "c"),
                        instance_id="datalog-path")
    assert instance.proofs().provable
    assert audit_instance(instance).passed
    requirement = instance.requirements().exact()
    assert {t.sender for t in requirement.transmissions} == {"north", "south"}
    trace = run(instance, symbolic_agents(instance, lambda a: OraclePolicy(requirement)))
    assert trace.solved


def test_assign_makes_calculus_items_public_by_default():
    ontology = ELOntology(
        tbox=(Subsumption("ax", Name("Dog"), Name("Mammal")),),
        abox=(ConceptAssertion("obs", "rex", Name("Dog")),), name="t")
    theory = proofflow.get_backend("el").compile(ontology)
    ownership = assign(theory, ("a", "b"), seed=0)
    calculus = [sid for sid in theory.ownable_sources() if sid.startswith("__init_")]
    assert calculus and all(ownership.owner[sid] == PUBLIC for sid in calculus)
    assert all(ownership.owner[sid] in ("a", "b") for sid in ("ax", "obs"))


def test_every_registered_backend_reports_a_derivation_record():
    assert set(proofflow.available()) == {"horn", "datalog", "el"}
    for name in proofflow.available():
        backend = proofflow.get_backend(name)
        assert backend.guarantees, "{} declares no guarantees".format(name)
