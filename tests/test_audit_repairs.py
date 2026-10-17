"""Regression tests for designer information, schedules, verification and execution graphs."""
from __future__ import annotations

import json

import pytest

from proofflow.bench.diagnostics import blocked_obligations, proof_diagnostics, timed_proof_diagnostics
from proofflow.bench.execution import (SCHEDULER, execution_graph, family_execution_graph,
                                       schedule_invariance)
from proofflow.bench.family import _reason_category, direct_team
from proofflow.core.normal import CompilationError
from proofflow.core.terms import atom
from proofflow.flavor.generative import CachingClient, ScriptedClient
from proofflow.generation.families import FamilySpec, certify
from proofflow.logics.el import And, Name, Subsumption
from proofflow.logics.horn import HORN, HornFact, HornRule, HornTheory
from proofflow.logics.operational_el import TeamSpec, compile_episode
from proofflow.proof.provenance import LineageSemiring, TropicalSemiring, annotate, dag_cost
from proofflow.runtime.agents import Agent, AgentAction, Inference
from proofflow.runtime.engine import RunConfig, Verifier, run
from proofflow.serialization.views import trace_document
from proofflow.topology.requirements import RequirementFamily, Transmission, TransmissionSet


def rule(sid, p, q):
    return Subsumption(sid, Name(p), Name(q))


def local_instance():
    team = TeamSpec(('A',), (rule('s', 'P', 'Q'),), {'s': 'A'}, {'P': 'A'})
    return compile_episode(team, [atom('P', 'c')], atom('Q', 'c'), 'A')


# -- worked examples ------------------------------------------------------


def two_path_family():
    rules = (rule('s1', 'L', 'P'), rule('s2', 'P', 'R'), rule('s3', 'R', 'Q'),
             rule('s4', 'U', 'V'), rule('s5', 'V', 'W'), rule('s6', 'W', 'X'),
             rule('s7', 'X', 'Y'), rule('s8', 'Y', 'Q'))
    team = TeamSpec(('A', 'B'), rules,
                    dict(zip([s.axiom_id for s in rules], ['A', 'B', 'A', 'A', 'B', 'A', 'B', 'A'])),
                    {'L': 'A', 'U': 'A'})
    spec = FamilySpec(team, (), (), atom('Q', 'c'), 'A',
                      choices=(((atom('L', 'c'),), (atom('U', 'c'),)),))
    return spec, certify(spec, allow_revisits=True)


def test_channel_invariance_is_not_schedule_invariance():
    spec, family = two_path_family()
    assert family.certificate.channels == frozenset({('A', 'B'), ('B', 'A')})
    assert family_execution_graph(family) is None
    assert execution_graph(family.compile(spec.episode(0))).visits == {'A': 2, 'B': 1}
    assert execution_graph(family.compile(spec.episode(1))).visits == {'A': 3, 'B': 2}
    cert = schedule_invariance(family)
    assert not cert.invariant and cert.graph is None and len(cert.witnesses) == 2
    assert cert.scheduler == SCHEDULER and cert.channels == family.certificate.channels
    assert cert.to_document()['invariant'] is False


def test_bogus_premise_is_accepted_but_flagged_and_strict_mode_rejects():
    instance = local_instance()
    held = frozenset({atom('P', 'c')})
    claim = Inference(atom('Q', 'c'), rule_id=None, premises=(atom('Bogus', 'c'),))
    verifier = Verifier(instance.theory, instance.ownership, instance.licensed_steps)
    verdict = verifier.check_inference('A', claim, held)
    assert verdict.accepted and verdict.premises_match is False
    assert verdict.support == (atom('P', 'c'),)
    good = verifier.check_inference('A', Inference(atom('Q', 'c'), 's', (atom('P', 'c'),)), held)
    assert good.accepted and good.premises_match is True
    strict = Verifier(instance.theory, instance.ownership, instance.licensed_steps, proof_carrying=True)
    assert not strict.check_inference('A', claim, held).accepted
    bogus_named = Inference(atom('Q', 'c'), 's', (atom('Bogus', 'c'),))
    assert not strict.check_inference('A', bogus_named, held).accepted
    assert strict.check_inference('A', Inference(atom('Q', 'c'), 's', (atom('P', 'c'),)), held).accepted


def test_local_proof_keeps_its_node_in_the_complete_document():
    x = execution_graph(local_instance())
    assert x.nodes == frozenset({('A', 1)})
    assert x.labelled() == frozenset()  # compatibility view: edges only
    doc = x.to_document()
    assert doc['nodes'] == ['A#1'] and doc['edges'] == []
    assert doc['acceptance'] == {'agent': 'A', 'visit': 'A#1', 'solved_at_start': False}
    assert doc['actions']['A#1']['fire'] == ['Q(c)']
    assert doc['version'] == 1 and doc['scheduler'] == SCHEDULER
    assert x.complete() == (frozenset({'A#1'}), frozenset())


# -- C1 in the runtime ------------------------------------------------------


class BogusAgent(Agent):
    def act(self, ctx):
        if atom('Q', 'c') in ctx.held:
            return AgentAction()
        return AgentAction((Inference(atom('Q', 'c'), None, (atom('Bogus', 'c'),)),))


def test_trace_records_premise_mismatch_without_changing_the_outcome():
    instance = local_instance()
    trace = run(instance, {'A': BogusAgent()})
    assert trace.solved
    claims = [c for c in trace_document(trace)['claims'] if c['kind'] == 'inferred']
    assert claims and claims[0]['premises_match'] is False
    strict = run(local_instance(), {'A': BogusAgent()}, RunConfig(proof_carrying=True, max_rounds=3))
    assert not strict.solved and strict.rejection_count >= 1


# -- C2 diagnostics -----------------------------------------------------------


def test_premise_arriving_after_the_last_turn_is_no_opportunity():
    team = TeamSpec(('A', 'B'), (rule('s', 'P', 'Q'),), {'s': 'B'}, {'P': 'A'})
    instance = compile_episode(team, [atom('P', 'c')], atom('Q', 'c'), 'B')
    edges = frozenset({('A', 'B')})
    trace = trace_document(run(instance, direct_team(instance, edges),
                               RunConfig(channels=edges, max_rounds=1)))
    assert not trace['solved'] and 'P(c)' in trace['holdings']['B']
    assert proof_diagnostics(instance, trace)['first_failure'] == 'inference'  # unchanged default
    timed = timed_proof_diagnostics(instance, trace)
    assert timed['first_failure'] == 'inference'
    assert timed['timed_first_failure'] == 'no_opportunity'
    received = [m for m in trace['messages'] if m['atom'] == 'P(c)'][0]
    assert received['delivered_round'] == received['sent_round'] + 1


def test_frontier_lists_every_blocked_obligation():
    team = TeamSpec(('A', 'B', 'C', 'D'),
                    (rule('s1', 'P', 'R'), rule('s2', 'U', 'W'),
                     Subsumption('s3', And((Name('R'), Name('W'))), Name('Q'))),
                    {'s1': 'B', 's2': 'C', 's3': 'D'}, {'P': 'A', 'U': 'A'})
    instance = compile_episode(team, [atom('P', 'c'), atom('U', 'c')], atom('Q', 'c'), 'D')
    edges = frozenset({('A', 'B'), ('A', 'C'), ('B', 'D'), ('C', 'D')})
    trace = trace_document(run(instance, direct_team(instance, edges),
                               RunConfig(channels=edges, max_rounds=1)))
    frontier = blocked_obligations(instance, trace)
    assert {(f['step'], f['agent'], f['kind']) for f in frontier} == {
        ('R(c)', 'B', 'no_opportunity'), ('W(c)', 'C', 'no_opportunity')}
    cut = frozenset({('A', 'B'), ('B', 'D'), ('C', 'D')})
    trace = trace_document(run(instance, direct_team(instance, cut), RunConfig(channels=cut)))
    [blocked] = blocked_obligations(instance, trace)
    assert (blocked['kind'], blocked['agent'], blocked['missing']) == ('communication', 'C', 'U(c)')
    assert blocked['cause'] in ('not_sent', 'blocked: channel not permitted')


# -- C3 cache identity --------------------------------------------------------


class ModelClient(ScriptedClient):
    def __init__(self, model, responses):
        super().__init__(responses)
        self.model = model


def test_cache_entries_carry_an_envelope_and_do_not_cross_models(tmp_path):
    path = str(tmp_path / 'cache.json')
    a = CachingClient(ModelClient('m1', ['from m1']), path)
    assert a.complete('x') == 'from m1' and a.last_source == 'miss'
    assert CachingClient(ModelClient('m1', []), path).complete('x') == 'from m1'
    other = ModelClient('m2', ['from m2'])
    b = CachingClient(other, path)
    assert b.complete('x') == 'from m2' and b.misses == 1 and other.calls
    entries = json.load(open(path))
    assert {e['envelope']['model'] for e in entries.values()} == {'m1', 'm2'}
    assert all('api_key' not in e['envelope'] for e in entries.values())


def test_legacy_entries_replay_flagged_and_samples_are_fresh(tmp_path):
    path = tmp_path / 'cache.json'
    path.write_text(json.dumps({CachingClient._key('', 'x', 2048): {'text': 'old', 'usage': None}}))
    c = CachingClient(ModelClient('m1', ['fresh', 'again']), str(path))
    assert c.complete('x') == 'old' and c.legacy_hits == 1 and c.last_source == 'legacy'
    c.sample_id = 1
    assert c.complete('x') == 'fresh' and c.last_source == 'miss'
    assert c.complete('x') == 'fresh' and c.last_source == 'envelope'
    c.sample_id = 2
    assert c.complete('x') == 'again'
    strict = CachingClient(ModelClient('m1', ['live']), str(path), reuse_legacy=False)
    assert strict.complete('x') == 'live' and strict.legacy_hits == 0


# -- C4 execution graph contracts --------------------------------------------


def test_execution_graph_refuses_outside_the_unique_producer_track():
    team = TeamSpec(('A',), (rule('s1', 'P', 'Q'), rule('s2', 'R', 'Q')),
                    {'s1': 'A', 's2': 'A'}, {'P': 'A', 'R': 'A'})
    instance = compile_episode(team, [atom('P', 'c'), atom('R', 'c')], atom('Q', 'c'), 'A')
    assert len(instance.proofs().proofs) == 2
    with pytest.raises(ValueError, match='no proof is selected implicitly'):
        execution_graph(instance)


def test_initially_held_query_is_solved_at_start_with_zero_visits():
    team = TeamSpec(('A', 'B'), (rule('s', 'P', 'Q'),), {'s': 'B'}, {'P': 'A', 'Q': 'A'})
    x = execution_graph(compile_episode(team, [atom('Q', 'c')], atom('Q', 'c'), 'A'))
    assert x.nodes == frozenset() and x.edges == frozenset() and x.visits == {}
    assert x.solved_at_start and x.acceptance is None
    assert x.to_document()['acceptance'] == {'agent': 'A', 'visit': None, 'solved_at_start': True}


def test_delivered_query_has_an_explicit_acceptance_visit():
    team = TeamSpec(('A', 'B'), (rule('s', 'P', 'Q'),), {'s': 'B'}, {'P': 'B'})
    x = execution_graph(compile_episode(team, [atom('P', 'c')], atom('Q', 'c'), 'A'))
    assert x.acceptance == ('A', 1) and (('B', 1), ('A', 1)) in x.edges


# -- requirements, provenance, compiler ------------------------------------


def test_exact_refuses_an_incomplete_singleton_family():
    t = TransmissionSet(atom('q'), frozenset({Transmission('A', 'B', atom('p'))}), 'B')
    assert RequirementFamily(atom('q'), (t,)).exact() is t
    with pytest.raises(ValueError, match='incomplete'):
        RequirementFamily(atom('q'), (t,), complete=False, note='cap').exact()


def test_lineage_zero_annihilates_and_differs_from_empty_lineage():
    s = LineageSemiring()
    assert s.zero != s.one
    assert s.times(s.zero, frozenset({'x'})) == s.zero
    assert s.times(s.one, frozenset({'x'})) == frozenset({'x'})
    assert s.plus(s.zero, frozenset({'x'})) == frozenset({'x'})
    theory = HORN.compile(HornTheory((HornFact('f', atom('p')),),
                                     (HornRule('r', (atom('p'), atom('u')), atom('q')),), name='l'))
    assert annotate(theory, s).get(atom('q')) is None


def test_tropical_is_tree_cost_and_dag_cost_counts_distinct_steps():
    theory = HORN.compile(HornTheory(
        (HornFact('f', atom('P')),),
        (HornRule('r1', (atom('P'),), atom('S')), HornRule('r2', (atom('S'),), atom('A')),
         HornRule('r3', (atom('S'),), atom('B')), HornRule('r4', (atom('A'), atom('B')), atom('Q'))),
        name='shared'))
    assert annotate(theory, TropicalSemiring()).get(atom('Q')) == 5.0
    assert dag_cost(theory, atom('Q')) == (4.0, True)
    assert dag_cost(theory, atom('Z'))[0] == float('inf')


def test_dormant_cycle_in_the_full_ground_program_is_rejected():
    """Implementation restriction: acyclicity of every grounding, fired or not."""
    team = TeamSpec(('A',), (rule('s', 'P', 'Q'), rule('c1', 'X', 'Y'), rule('c2', 'Y', 'X')),
                    {'s': 'A', 'c1': 'A', 'c2': 'A'}, {'P': 'A'})
    with pytest.raises(CompilationError, match='recursive'):
        compile_episode(team, [atom('P', 'c')], atom('Q', 'c'), 'A')


def test_rejection_reasons_lose_rule_handles_without_proof_references():
    assert _reason_category('agent A does not own rule secret_rule') == 'unowned rule'
    assert _reason_category('premises not locally available (1 missing) for Q(c)') == \
        'premises not locally available'
