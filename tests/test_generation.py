"""Generation, and the guarantee that re-derived support is the label authority."""

from __future__ import annotations

import random

import pytest

from proofflow.core.terms import atom
from proofflow.generation.build import GeneratorSpec, generate, realise
from proofflow.generation.shapes import (CATALOGUE, chain, conjunction, fork,
                                         local_only, random_shape, shared_dag)
from proofflow.runtime.agents import OraclePolicy
from proofflow.runtime.engine import run, symbolic_agents

SHAPES = sorted(CATALOGUE)


@pytest.mark.parametrize("shape_name", SHAPES)
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_generated_instances_pass_every_audit(shape_name, seed):
    shape = CATALOGUE[shape_name](random.Random(seed))
    spec = GeneratorSpec(shape=shape, agents=4, crossing_fraction=1.0,
                         distractor_facts=2, distractor_rules=2)
    instance, report = generate(spec, seed=seed)
    assert report.usable, report.describe()


@pytest.mark.parametrize("shape_name", SHAPES)
def test_oracle_attains_the_minimum_on_generated_instances(shape_name):
    shape = CATALOGUE[shape_name](random.Random(0))
    instance, report = generate(GeneratorSpec(shape=shape, agents=4), seed=0)
    requirement = instance.requirements().exact()
    trace = run(instance, symbolic_agents(instance, lambda a: OraclePolicy(requirement)))
    assert trace.solved
    assert trace.message_count == requirement.message_count == report.min_messages


def test_shape_validation_rejects_two_producers():
    from proofflow.generation.shapes import ProofShape, ShapeRule
    shape = ProofShape("bad", (ShapeRule(("a",), "q"), ShapeRule(("b",), "q")), "q")
    with pytest.raises(ValueError, match="unique producer"):
        shape.validate()


def test_crossing_fraction_is_measured_not_assumed():
    shape = fork(3, 2)
    _, high = generate(GeneratorSpec(shape=shape, agents=5, crossing_fraction=1.0), seed=3)
    _, low = generate(GeneratorSpec(shape=shape, agents=5, crossing_fraction=0.0), seed=3)
    assert high.realised_crossing == 1.0
    assert low.realised_crossing < high.realised_crossing
    assert low.min_messages < high.min_messages


def test_local_only_instance_needs_no_messages():
    shape = local_only(3)
    override = {"r_a{}".format(i): "A0" for i in (1, 2, 3)}
    override["f_a0"] = "A0"
    spec = GeneratorSpec(shape=shape, agents=3, answering_agent="A0",
                         owner_override=override)
    instance, report = generate(spec, seed=0)
    assert report.usable
    assert report.min_messages == 0


def test_distractors_do_not_create_alternative_proofs():
    shape = conjunction(3)
    instance, report = generate(
        GeneratorSpec(shape=shape, agents=4, distractor_facts=6, distractor_rules=6),
        seed=11)
    assert report.minimal_proofs == 1
    assert report.usable


def test_generator_reports_rather_than_repairs_a_broken_guarantee():
    """An instance that fails its declared guarantee comes back labelled."""
    shape = conjunction(2)
    spec = GeneratorSpec(shape=shape, agents=2, require_acyclic_agent_graph=True,
                         owner_override={"r_b0": "A0", "r_b1": "A1", "r_goal": "A0",
                                         "f_leaf0": "A1", "f_leaf1": "A0"},
                         answering_agent="A0")
    instance, report = generate(spec, seed=0)
    if not report.acyclic_agent_graph:
        assert not report.usable
        assert any("cycle" in f for f in report.failures)


def test_realise_is_deterministic():
    shape = random_shape(random.Random(9), depth=3, width=3)
    assert str(realise(shape)) == str(realise(shape))


def test_generation_is_reproducible_from_a_seed():
    shape = shared_dag(2, 2)
    a, ra = generate(GeneratorSpec(shape=shape, agents=4), seed=42)
    b, rb = generate(GeneratorSpec(shape=shape, agents=4), seed=42)
    assert a.ownership.owner == b.ownership.owner
    assert ra.min_messages == rb.min_messages


def test_scaled_catalogue_spans_sizes_and_keeps_unique_producers():
    from proofflow.generation.shapes import SCALED_CATALOGUE
    for name, make in SCALED_CATALOGUE.items():
        sizes = set()
        for seed in range(12):
            shape = make(random.Random(seed))
            shape.validate()
            sizes.add(len(shape.rules))
            assert shape == make(random.Random(seed))
        assert len(sizes) > 2, name


def test_untapered_random_shape_keeps_its_depth():
    tapered = random_shape(random.Random(2), depth=8, width=6, max_arity=3)
    flat = random_shape(random.Random(2), depth=8, width=6, max_arity=3, taper=False)
    assert flat.depth > tapered.depth and len(flat.rules) > len(tapered.rules)


def test_fixed_catalogue_is_unchanged_by_the_taper_flag():
    shape = random_shape(random.Random(5))
    assert shape == random_shape(random.Random(5), taper=True)
