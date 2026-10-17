"""Acceptance criteria for invariant TBox/ABox families and frozen evaluation."""
from dataclasses import replace
import json
import random
import pytest
from proofflow.bench.family import EpisodeSplit, FamilySession, SessionStateError, active_pruning, split_episodes
from proofflow.bench.explanation import explain_trace
from proofflow.bench.splits import LeakageError
from proofflow.bench.tracks import InformationAccess
from proofflow.core.terms import atom
from proofflow.flavor.flavor import standard_flavors
from proofflow.flavor.generative import ScriptedClient
from proofflow.generation.families import CertifiedFamily, Episode, FamilySpec, FamilyViolation, certify, family_from_shape
from proofflow.generation.shapes import CATALOGUE, conjunction
from proofflow.logics.el import And, Exists, Name, Subsumption
from proofflow.logics.operational_el import RoleInclusion, TeamSpec, compile_episode
from proofflow.runtime.agents import Agent, AgentAction, Send, SendNothing
from proofflow.runtime.engine import run, symbolic_agents
from proofflow.runtime.llm import LLMAgent
from proofflow.topology.reachability import solves


def confluence(optional=()):
    rules = (Subsumption('rA', Name('p'), Name('u')), Subsumption('rB', Name('r'), Name('v')),
             Subsumption('rC', And((Name('u'), Name('v'))), Name('w')),
             Subsumption('rD', And((Name('w'), Name('s'))), Name('q')))
    team = TeamSpec(('A','B','C','D'), rules, {'rA':'A','rB':'B','rC':'C','rD':'D'},
                    {'p':'A','r':'B','s':'D','noise':'A','q':'D'})
    return FamilySpec(team, (atom('p','case'), atom('r','case'), atom('s','case')),
                      tuple(optional), atom('q','case'), 'D', 'confluence')


@pytest.fixture
def family():
    return certify(family_from_shape(conjunction(2), optional_facts=3))


def test_worked_example_invariant_under_data_change():
    spec = confluence((atom('noise','case'),))
    f = certify(spec)
    assert f.certificate.channels == {('A','C'), ('B','C'), ('C','D')}
    assert f.certificate.episodes_checked == 2
    assert f.certificate.min_messages == f.certificate.max_messages == 3
    a, b = [f.compile(spec.episode(m)) for m in range(2)]
    assert a.theory.facts != b.theory.facts
    assert all(a.public_view(i).rules == b.public_view(i).rules for i in a.agents)
    for edge in f.certificate.channels:
        assert not solves(a.theory, a.ownership, f.certificate.channels - {edge}, a.query)


def test_universal_not_sampled(family):
    with pytest.raises(FamilyViolation, match='no sampling'):
        certify(family.spec, max_episodes=family.spec.size-1)
    assert family.certificate.episodes_checked == family.spec.size


def test_shortcuts_are_rejected_not_relabelled():
    with pytest.raises(FamilyViolation):
        certify(confluence((atom('q','case'),)))


def test_episode_mutations_rejected(family):
    e = family.spec.episode(0)
    for mutated in (replace(e, abox=e.abox[1:]), replace(e, abox=e.abox+(e.query,)),
                    replace(e, answering_agent='intruder'), replace(e, family_id='different')):
        with pytest.raises(FamilyViolation):
            family.compile(mutated)
    team = replace(family.spec.team, placement={k: family.spec.team.agents[-1] for k in family.spec.team.placement})
    with pytest.raises(FamilyViolation):
        replace(family.spec, team=team).validate_episode(e)


def test_agent_cycles_rejected():
    team = TeamSpec(('A','B'), (Subsumption('one',Name('p'),Name('u')),
                               Subsumption('two',Name('u'),Name('q'))),
                    {'one':'B','two':'A'}, {'p':'A'})
    with pytest.raises(FamilyViolation, match='cycles'):
        certify(FamilySpec(team,(atom('p','c'),),(),atom('q','c'),'A'))


def test_zero_message_and_unreachable_differ():
    team = TeamSpec(('A',), (), {}, {'q':'A','noise':'A'})
    f = certify(FamilySpec(team,(atom('q','c'),),(atom('noise','c'),),atom('q','c'),'A'))
    assert not f.certificate.channels and f.certificate.min_messages == 0
    with pytest.raises(FamilyViolation):
        certify(FamilySpec(team,(),(atom('noise','c'),),atom('q','c'),'A'))


def test_dormant_capabilities_and_all_groundings_visible():
    team = TeamSpec(('A',),(Subsumption('skill',Name('p'),Name('q')),),{'skill':'A'},{'p':'A'})
    i = compile_episode(team,(atom('p','first'),),atom('q','first'),'A',domain=('first','second'))
    assert len(i.theory.steps) == 1 and len(i.local_steps('A')) == 2
    assert i.public_view('A').rules == ('p <= q',)
    assert all(i.theory.root_source(s.source) == 'skill' for s in i.local_steps('A'))
    agent = LLMAgent(i,'A',standard_flavors(i.source)[0],ScriptedClient([]))
    assert len(agent.codec.rule_text) == 2


def test_exists_lhs_and_role_inclusion():
    team = TeamSpec(('A','B','C'), (RoleInclusion('role_skill','r','s'),
                     Subsumption('join',Exists('s',Name('P')),Name('Q'))),
                    {'role_skill':'A','join':'C'},{'r':'A','P':'B'})
    f = certify(FamilySpec(team,(atom('r','a','b'),atom('P','b')),(),atom('Q','a'),'C'))
    assert f.certificate.channels == {('A','C'),('B','C')}
    assert TeamSpec.from_document(team.to_document()).fingerprint == team.fingerprint


def test_unsupported_and_recursive_dl_rejected():
    with pytest.raises(ValueError, match='no witnesses'):
        TeamSpec(('A',),(Subsumption('s',Name('P'),Exists('r',Name('Q'))),),{'s':'A'},{'P':'A'})
    team=TeamSpec(('A',),(Subsumption('s',Name('P'),Name('P')),),{'s':'A'},{'P':'A'})
    with pytest.raises(ValueError):
        certify(FamilySpec(team,(atom('P','c'),),(),atom('P','c'),'A'))


def test_roundtrip_recertifies_and_detects_tampering(family):
    d=json.loads(json.dumps(family.to_document()))
    assert CertifiedFamily.from_document(d).certificate == family.certificate
    e=family.spec.episode(1)
    assert Episode.from_document(json.loads(json.dumps(e.to_document()))) == e
    d['certificate']['channels']=[]
    with pytest.raises(FamilyViolation, match='certificate'):
        CertifiedFamily.from_document(d)


def test_renamings_and_flavors_cannot_leak(family):
    e=family.spec.episode(0)
    renamed=family.spec.episode(0,{'case':'another'},'nonce')
    assert renamed.semantic_id == e.semantic_id
    split=split_episodes((*family.episodes(),renamed))
    assert sum(any(x.semantic_id==e.semantic_id for x in rows) for rows in split.groups.values())==1
    with pytest.raises(LeakageError):
        EpisodeSplit({'train':(e,),'test':(renamed,)},'within-team',0)
    with pytest.raises(ValueError):
        split_episodes((e,renamed))


def test_symmetric_individuals_are_grouped():
    team=TeamSpec(('A',),(),{},{'q':'A','noise':'A'})
    spec=FamilySpec(team,(atom('q','c'),),(atom('noise','a'),atom('noise','b')),atom('q','c'),'A')
    assert spec.episode(1).semantic_id == spec.episode(2).semantic_id


def test_across_team_split_groups_families():
    es=[e for seed in range(4) for e in certify(family_from_shape(conjunction(2),seed,optional_facts=1)).episodes()]
    split=split_episodes(es,{'train':.5,'test':.5},mode='across-team')
    assert {e.family_id for e in split.groups['train']}.isdisjoint(e.family_id for e in split.groups['test'])


def test_freeze_test_boundary(family):
    s=FamilySession(family,split_episodes(family.episodes()))
    with pytest.raises(SessionStateError): s.evaluate()
    with pytest.raises(SessionStateError): s.learning_view('test')
    with pytest.raises(PermissionError): s.explore([])
    frozen=s.freeze(family.certificate.channels,'fixture-reference')
    with pytest.raises(SessionStateError): s.freeze([],'retuned')
    with pytest.raises(SessionStateError): s.learning_view()
    r=s.evaluate()
    assert r['freeze_id']==frozen.fingerprint and r['summary']['success_rate']==1
    assert all(x['explanation']['channels']==sorted(map(list,family.certificate.channels)) for x in r['runs'])
    assert set(frozen.training_ids).isdisjoint(x['semantic_id'] for x in r['runs'])
    with pytest.raises(SessionStateError): s.evaluate()


def test_active_pruning_no_private_theories_or_oracle(family):
    s=FamilySession(family,split_episodes(family.episodes()),
                    InformationAccess(exploration_rollouts=True,interventions=True,rewards=True),10)
    view=json.dumps(s.learning_view())
    assert all(k not in view for k in ('certificate','channels','tbox','owner_t','min_messages'))
    edges=active_pruning(s)
    assert edges==family.certificate.channels and s.exploration_used<=7
    s.freeze(edges,'active-pruning')
    assert s.evaluate()['summary']['exact_recovery']


def test_failed_graph_has_no_efficiency_credit(family):
    s=FamilySession(family,split_episodes(family.episodes()))
    s.freeze([],'empty')
    r=s.evaluate()
    assert r['summary']['success_rate']==0 and r['summary']['messages_given_success'] is None
    assert all(x['metrics']['communication']['excess_messages'] is None for x in r['runs'])


def test_training_exports_and_reward_budget(family):
    s=FamilySession(family,split_episodes(family.episodes()),
                    InformationAccess(private_theories=True,proof_references=True,rewards=True,interventions=True),2)
    assert all(x['split']=='train' for x in s.supervised_examples())
    assert s.reward(family.certificate.channels)==1 and s.reward([])==0
    with pytest.raises(SessionStateError,match='budget'): s.reward([])
    with pytest.raises(SessionStateError): s.supervised_examples('test')


def test_bad_graphs_not_repaired(family):
    s=FamilySession(family,split_episodes(family.episodes()))
    a,b=s.agents[:2]
    for edges in ([(a,b),(b,a)],[(a,'unknown')],[(a,b),(a,b)]):
        with pytest.raises(ValueError): s.freeze(edges,'bad')
    s.freeze([(a,b),(b,a)],'dense-control',allow_cycles=True)
    assert not s.evaluate()['summary']['acyclic']


def test_trace_audit_rejects_fabricated_success(family):
    i=family.compile(family.spec.episode(0))
    trace=run(i,symbolic_agents(i,lambda _:SendNothing()))
    trace.solved=True
    with pytest.raises(ValueError,match='success'): explain_trace(i,trace)


def test_received_conclusion_cannot_be_relayed_without_derivation():
    team=TeamSpec(('A','B','C'),(Subsumption('cap',Name('p'),Name('q')),),{'cap':'B'},{'q':'A'})
    i=compile_episode(team,(atom('q','c'),),atom('q','c'),'C')
    class Policy(Agent):
        def act(self,ctx):
            if ctx.agent=='A': return AgentAction(sends=(Send('B',atom('q','c')),))
            if ctx.agent=='B' and atom('q','c') in ctx.held:
                return AgentAction(sends=(Send('C',atom('q','c')),))
            return AgentAction()
    trace=run(i,{a:Policy() for a in i.agents})
    assert not trace.solved
    assert any('relaying' in (m.blocked or '') for m in trace.messages)


@pytest.mark.parametrize('shape',sorted(CATALOGUE))
def test_shape_catalogue(shape):
    f=certify(family_from_shape(CATALOGUE[shape](random.Random(0)),optional_facts=1,
                                agents=1 if shape=='local' else None))
    assert f.certificate.episodes_checked==2
