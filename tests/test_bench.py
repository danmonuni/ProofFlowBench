"""The evaluation table, tracks, splits and the baseline suite.

These tests are mostly about numbers that must *not* exist: a mean cost not
conditioned on success, an excess for a failed run, a ratio over a zero
denominator, a comparison across different information access, a split that
puts two flavors of one theory on opposite sides.
"""

from __future__ import annotations

import random

import pytest

from proofflow.bench import (ACTIVE, BEHAVIOUR_ONLY, EXACT_TRACK, TOPOLOGIES,
                             Aggregate, Condition, IncomparableTracks,
                             InformationAccess, LeakageError, Split, Track,
                             aggregate, base_theory_key, evaluate_run,
                             held_out_shapes, require_comparable, run_suite,
                             score_graph, split_by_theory, stability,
                             standard_conditions, undo_permutation)
from proofflow.bench.baselines import central_agent_reference, star_topology
from proofflow.bench.tracks import RELAY_TRACK
from proofflow.core.instance import Instance
from proofflow.core.terms import atom
from proofflow.generation.build import GeneratorSpec, generate
from proofflow.generation.shapes import CATALOGUE, conjunction
from proofflow.runtime.agents import OraclePolicy, SendEverything, SendNothing
from proofflow.runtime.engine import run, symbolic_agents


@pytest.fixture
def instances():
    out = []
    for name in ("chain", "conjunction", "fork"):
        for seed in range(2):
            shape = CATALOGUE[name](random.Random(seed))
            instance, report = generate(
                GeneratorSpec(shape=shape, agents=4), seed=seed)
            assert report.usable
            out.append(instance)
    return out


# -- the numbers that must not exist ------------------------------------


def test_aggregate_offers_no_unconditional_mean_cost(confluence):
    """A method that fails while sending nothing is not efficient."""
    solved = evaluate_run(confluence, run(
        confluence, symbolic_agents(confluence, lambda a: OraclePolicy(
            confluence.requirements().exact()))), condition="oracle")
    failed = evaluate_run(confluence, run(
        confluence, symbolic_agents(confluence, lambda a: SendNothing())),
        condition="oracle")
    agg = aggregate([solved, failed])
    assert not hasattr(agg, "mean_messages")
    assert agg.messages_given_success == 3.0   # the failure contributes no cost
    assert agg.success_rate == 0.5
    assert agg.frontier() == (0.5, 3.0)


def test_silent_failure_has_no_cost_to_praise(confluence):
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendNothing()))
    metrics = evaluate_run(confluence, trace, condition="silent")
    assert metrics.communication.messages == 0
    assert metrics.communication.excess_messages is None
    assert aggregate([metrics]).messages_given_success is None


def test_excess_is_undefined_for_a_failed_run(confluence):
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendNothing()))
    metrics = evaluate_run(confluence, trace)
    assert metrics.communication.excess_messages is None
    assert metrics.communication.excess_ratio is None


def test_excess_ratio_needs_a_positive_denominator():
    """A zero-communication instance has no ratio, only a difference."""
    shape = CATALOGUE["local"](random.Random(0))
    override = {"r_a{}".format(i): "A0" for i in (1, 2)}
    override["f_a0"] = "A0"
    instance, report = generate(
        GeneratorSpec(shape=shape, agents=3, answering_agent="A0",
                      owner_override=override), seed=0)
    assert report.min_messages == 0
    trace = run(instance, symbolic_agents(instance, lambda a: SendNothing()))
    metrics = evaluate_run(instance, trace)
    assert metrics.outcome.solved
    assert metrics.communication.excess_messages == 0
    assert metrics.communication.excess_ratio is None


def test_validity_rate_is_none_when_no_claims_were_made():
    """No claims is not perfect validity; it is no evidence either way."""
    from proofflow.bench.metrics import ValidityMetrics
    empty = ValidityMetrics(0, 0, 0, 0)
    assert empty.claims == 0
    assert empty.validity_rate is None
    partial = ValidityMetrics(accepted_inferences=3, rejected_claims=1,
                              missing_premise_rejections=1, unowned_rule_rejections=0)
    assert partial.validity_rate == 0.75


def test_rejections_are_reported_next_to_acceptances(confluence):
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendEverything()))
    metrics = evaluate_run(confluence, trace)
    assert metrics.validity.accepted_inferences > 0
    assert metrics.validity.claims >= metrics.validity.accepted_inferences


def test_graph_density_and_message_count_are_separate(confluence):
    trace = run(confluence, symbolic_agents(confluence, lambda a: SendEverything()))
    metrics = evaluate_run(confluence, trace)
    assert metrics.communication.messages != metrics.communication.realised_channels


def test_critical_path_is_labelled_symbolic_not_observed(confluence):
    trace = run(confluence, symbolic_agents(confluence, lambda a: OraclePolicy(
        confluence.requirements().exact())))
    metrics = evaluate_run(confluence, trace, elapsed_seconds=0.01)
    assert metrics.computation.symbolic_critical_path == 3
    assert metrics.computation.elapsed_seconds == 0.01


# -- structure recovery --------------------------------------------------


def test_exact_recovery_scores_one(confluence):
    reference = confluence.requirements().exact().channels
    score = score_graph(confluence, reference)
    assert score.exact_recovery is True
    assert score.f1 == 1.0
    assert score.symmetric_difference == 0
    assert score.sufficient
    assert score.unavoidable_channel_coverage == 1.0


def test_a_graph_can_resemble_the_oracle_and_still_fail(confluence):
    """Resemblance is not deployment."""
    reference = confluence.requirements().exact().channels
    crippled = frozenset(list(reference)[:2]) | {("A", "B")}
    score = score_graph(confluence, crippled)
    assert score.f1 > 0.5
    assert not score.sufficient


def test_superset_is_sufficient_but_not_exact(confluence):
    reference = confluence.requirements().exact().channels
    score = score_graph(confluence, reference | {("D", "A")})
    assert score.sufficient
    assert score.exact_recovery is False
    assert score.symmetric_difference == 1


def test_alternative_proof_is_credited(confluence_with_shortcut):
    """With two proofs there is no unique reference, but sufficiency still holds."""
    score = score_graph(confluence_with_shortcut, frozenset())
    assert score.precision is None and score.f1 is None
    assert score.sufficient
    assert score.distance_to_nearest_family_member == 0


def test_undo_permutation_is_explicit(confluence):
    reference = confluence.requirements().exact().channels
    # A <-> C, deliberately not a symmetry of this graph: swapping A and B
    # would map the reference onto itself and prove nothing.
    permutation = {"A": "C", "C": "A", "B": "B", "D": "D"}
    permuted = frozenset((permutation[i], permutation[j]) for i, j in reference)
    assert permuted != reference
    assert score_graph(confluence, permuted).exact_recovery is False
    assert score_graph(confluence, permuted, permutation=permutation).exact_recovery


def test_undo_permutation_rejects_a_non_injective_map():
    with pytest.raises(ValueError, match="not injective"):
        undo_permutation([("A", "B")], {"A": "X", "B": "X"})


def test_incomplete_reference_is_flagged_on_the_score():
    """A capped enumeration must not present itself as complete ground truth."""
    from proofflow.core.terms import atom as mk
    from proofflow.logics.horn import HORN, HornFact, HornRule, HornTheory
    from proofflow.partition.ownership import Ownership

    theory = HornTheory(
        facts=tuple(HornFact("f{}".format(i), mk("p{}".format(i))) for i in range(6)),
        rules=tuple(HornRule("r{}".format(i), (mk("p{}".format(i)),), mk("q"))
                    for i in range(6)),
        name="many-proofs")
    owner = {}
    for i in range(6):
        owner["f{}".format(i)] = "A{}".format(i % 3)
        owner["r{}".format(i)] = "A{}".format((i + 1) % 3)
    ownership = Ownership(agents=("A0", "A1", "A2"), owner=owner,
                          answering_agent="A0")
    capped = Instance(HORN.compile(theory), ownership, mk("q"), proof_cap=2)
    score = score_graph(capped, frozenset({("A1", "A0")}))
    assert score.reference_complete is False
    assert "not complete ground truth" in score.note


# -- tracks --------------------------------------------------------------


def test_relaxations_remove_guarantees_they_never_add():
    assert "unique-minimal-channel-set" in EXACT_TRACK.guarantees
    assert "unique-minimal-channel-set" not in RELAY_TRACK.guarantees
    assert set(RELAY_TRACK.guarantees) <= set(EXACT_TRACK.guarantees)
    assert RELAY_TRACK.caveats()


def test_comparing_across_protocols_is_refused():
    with pytest.raises(IncomparableTracks, match="different protocols"):
        require_comparable(EXACT_TRACK, RELAY_TRACK)


def test_comparing_across_information_access_is_refused():
    privileged = Track("privileged", EXACT_TRACK.protocol, ACTIVE)
    with pytest.raises(IncomparableTracks, match="different information access"):
        require_comparable(EXACT_TRACK, privileged)


def test_comparing_unique_and_alternative_proof_tracks_is_refused():
    from proofflow.bench.tracks import comparable
    alternatives = Track("alternatives", EXACT_TRACK.protocol, EXACT_TRACK.access,
                         require_unique_proof=False)
    assert not comparable(EXACT_TRACK, alternatives)
    with pytest.raises(IncomparableTracks, match="different proof guarantees"):
        require_comparable(EXACT_TRACK, alternatives)
    renamed = Track("renamed", EXACT_TRACK.protocol, EXACT_TRACK.access)
    assert comparable(EXACT_TRACK, renamed)
    require_comparable(EXACT_TRACK, renamed)


def test_access_ordering_identifies_the_privileged_method():
    assert BEHAVIOUR_ONLY <= ACTIVE
    assert not (ACTIVE <= BEHAVIOUR_ONLY)
    assert "interventions" in ACTIVE.declared()


def test_suite_refuses_an_incomparable_competitor(instances):
    conditions = [
        Condition("a", lambda i, s: symbolic_agents(i, lambda a: SendNothing())),
        Condition("b", lambda i, s: symbolic_agents(i, lambda a: SendNothing()),
                  track=RELAY_TRACK),
    ]
    with pytest.raises(IncomparableTracks):
        run_suite(instances[:1], conditions)


# -- splits --------------------------------------------------------------


def test_split_keeps_every_flavor_of_one_theory_together(instances):
    """Flavors share a base theory key, so they cannot straddle a split."""
    doubled = []
    for instance in instances:
        doubled.append(instance)
        twin = Instance(instance.theory, instance.ownership, instance.query,
                        instance_id=instance.instance_id + "-flavored",
                        metadata=dict(instance.metadata))
        doubled.append(twin)
    split = split_by_theory(doubled, {"train": 0.5, "test": 0.5}, seed=1)
    split.check()
    assert not (split.keys_in("train") & split.keys_in("test"))
    for instance in instances:
        key = base_theory_key(instance)
        group = "train" if key in split.keys_in("train") else "test"
        twins = [i for i in split[group]
                 if i.instance_id.startswith(instance.instance_id)]
        assert len(twins) == 2


def test_leakage_is_caught(instances):
    key_of = {i.instance_id: base_theory_key(i) for i in instances}
    shared = instances[0]
    bad = Split(groups={"train": (shared,), "test": (shared,)}, key_of=key_of)
    with pytest.raises(LeakageError, match="must stay in a single split"):
        bad.check()


def test_fractions_must_sum_to_one(instances):
    with pytest.raises(ValueError, match="sum to 1.0"):
        split_by_theory(instances, {"train": 0.5, "test": 0.2})


def test_held_out_shapes_generalisation_split(instances):
    split = held_out_shapes(instances, hold_out=("fork",))
    assert all(i.metadata["shape"] == "fork" for i in split["test"])
    assert all(i.metadata["shape"] != "fork" for i in split["train"])


# -- the suite -----------------------------------------------------------


def test_oracle_is_reported_as_a_reference_not_a_competitor(instances):
    suite = run_suite(instances, standard_conditions(), seed=0)
    report = suite.report()
    assert "References (not competitors" in report
    assert "never a method" in report
    head, _, tail = report.partition("References (not competitors")
    assert "oracle" not in head


def test_oracle_attains_the_minimum_across_the_suite(instances):
    suite = run_suite(instances, [standard_conditions()[0]], seed=0)
    for metrics in suite.for_condition("oracle"):
        assert metrics.outcome.solved
        assert metrics.communication.excess_messages == 0


def test_broadcast_pays_for_its_success(instances):
    suite = run_suite(instances, standard_conditions(), seed=0)
    broadcast = aggregate(suite.for_condition("broadcast"))
    oracle = aggregate(suite.for_condition("oracle"))
    assert broadcast.success_rate == 1.0
    assert broadcast.messages_given_success > oracle.messages_given_success


def test_budget_matched_random_has_the_reference_size(instances):
    for instance in instances:
        proposed = TOPOLOGIES["random-budget-matched"](instance, 0)
        reference = min(len(r.channels) for r in instance.requirements().requirements)
        assert len(proposed) == reference


def test_random_dag_topology_is_acyclic(instances):
    for instance in instances:
        edges = TOPOLOGIES["random-dag"](instance, 3)
        order = {}
        for i, j in edges:
            order.setdefault(i, set()).add(j)
        # A DAG over a shuffled linear order can never contain both directions.
        assert all((j, i) not in edges for i, j in edges)


def test_central_agent_reference_carries_its_caveat(instances):
    solvable, caveat = central_agent_reference(instances[0])
    assert solvable
    assert "not comparable" in caveat


def test_stability_reports_spread_across_conditions(instances):
    suite = run_suite(instances, standard_conditions(), seed=0)
    spread = stability(suite.results, grouped_by="condition")
    assert spread.spread == pytest.approx(1.0)
    assert "silent" in spread.values
