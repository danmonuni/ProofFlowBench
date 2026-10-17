"""Tiers and the execution graph X*: one pass iff E* is acyclic."""
import random

import pytest

from proofflow.bench.execution import execution_graph, family_execution_graph
from proofflow.generation.el_catalogue import EL_CATALOGUE
from proofflow.generation.families import FamilyViolation, certify, family_from_shape
from proofflow.generation.shapes import CATALOGUE


def test_el_families_are_single_pass_with_invariant_execution_graph():
    for build in EL_CATALOGUE.values():
        family = certify(build())
        assert family.certificate.single_pass
        x = family_execution_graph(family)
        assert x is not None
        graph = execution_graph(family.compile(family.episodes()[0]))
        assert graph.single_pass
        # One visit per agent: X* is E* over first visits.
        assert {(a.split('#')[0], b.split('#')[0]) for a, b in x} == set(family.certificate.channels)


def test_revisit_family_needs_two_visits_and_is_refused_by_default():
    spec = family_from_shape(CATALOGUE['chain'](random.Random(0)), 0, optional_facts=2, revisit=True)
    with pytest.raises(FamilyViolation):
        certify(spec)
    family = certify(spec, allow_revisits=True)
    assert not family.certificate.single_pass
    graph = execution_graph(family.compile(family.episodes()[0]))
    assert max(graph.visits.values()) >= 2
    assert family_execution_graph(family) is not None
    # Round trip through the document keeps the tier.
    assert type(family).from_document(family.to_document()).certificate.single_pass is False


def test_answer_delivery_counts_as_a_visit():
    """Counterexample from the math review: a cycle closing through the delivery
    of q. A owns L <= X and holds L(c); B owns X <= Q; A answers. E* is cyclic,
    and with accepting q as an act, A visits twice (no single-pass run)."""
    from proofflow.core.terms import atom
    from proofflow.generation.families import FamilySpec
    from proofflow.logics.el import Name, Subsumption
    from proofflow.logics.operational_el import TeamSpec
    tbox = (Subsumption('a_lx', Name('L'), Name('X')), Subsumption('b_xq', Name('X'), Name('Q')))
    team = TeamSpec(('A', 'B'), tbox, {'a_lx': 'A', 'b_xq': 'B'}, {'L': 'A'})
    spec = FamilySpec(team, (atom('L', 'c'),), (), atom('Q', 'c'), 'A', 'answer-cycle')
    family = certify(spec, allow_revisits=True)
    assert family.certificate.channels == frozenset({('A', 'B'), ('B', 'A')})
    assert not family.certificate.single_pass
    graph = execution_graph(family.compile(family.episodes()[0]))
    assert graph.visits == {'A': 2, 'B': 1}
    assert not graph.single_pass
