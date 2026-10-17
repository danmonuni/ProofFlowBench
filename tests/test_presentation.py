"""The three named presentations: abstract, symbolic, discursive.

Each must (1) round-trip every theory exactly, (2) let replies be parsed back
to base atoms, (3) be used consistently in agent and designer prompts, and
(4) leave the task solvable from the prompt alone.
"""
import json
import random
import re
from pathlib import Path

import pytest

from proofflow.bench.family import EpisodeSplit, FamilySession, llm_team_factory, split_episodes
from proofflow.core.terms import Atom, Const, Var, atom, var
from proofflow.flavor.flavor import flavor_by_name
from proofflow.flavor.generative import ScriptedClient
from proofflow.flavor.presentation import (ALL_FLAVORS, PRESENTATIONS, Lexicon, Vocabulary,
                                          alpha_equal, discursive_language, normalise,
                                          opaque_agents, opaque_renaming, team_text)
from proofflow.flavor.language import ParseError
from proofflow.generation.el_catalogue import EL_CATALOGUE
from proofflow.generation.families import certify, family_from_shape
from proofflow.generation.shapes import CATALOGUE
from proofflow.logics.operational_el import patterns
from proofflow.runtime.agents import AgentContext
from proofflow.runtime.llm import LLMAgent, SurfaceCodec
from proofflow.runtime.simulated import PromptSolverClient

ROOT = Path(__file__).resolve().parents[1]
EL = sorted(EL_CATALOGUE)


@pytest.fixture(scope='module')
def el_families():
    return {name: certify(EL_CATALOGUE[name]()) for name in EL}


def generated_specs():
    """A sample of generated families: every shape, both data tracks."""
    for shape in ('chain', 'conjunction', 'conjunction3', 'fork', 'shared', 'random'):
        for alternatives in (0, 2):
            yield '{}-{}'.format(shape, alternatives), family_from_shape(
                CATALOGUE[shape](random.Random(0)), 0, optional_facts=4, alternatives=alternatives)


@pytest.fixture(scope='module')
def generated():
    return {name: certify(spec) for name, spec in generated_specs()}


def symbolic_vars(rule):
    """The symbolic parser reads ``?X`` as a constant; treat it as a variable."""
    fix = lambda a: Atom(a.predicate, tuple(Var(t.name[1:]) if isinstance(t, Const) and t.name.startswith('?')
                                            else t for t in a.terms))
    premises, conclusion = rule
    return tuple(map(fix, premises)), fix(conclusion)


# -- round trips ------------------------------------------------------------


@pytest.mark.parametrize('presentation', PRESENTATIONS)
@pytest.mark.parametrize('name', EL)
def test_every_el_episode_round_trips(el_families, name, presentation):
    family = el_families[name]
    for episode in family.episodes():
        theory = family.compile(episode).source
        report = flavor_by_name(theory, presentation).verify(theory)
        assert report.holds, report.explain()


@pytest.mark.parametrize('presentation', PRESENTATIONS)
def test_generated_families_round_trip(generated, presentation):
    for name, family in generated.items():
        for episode in family.episodes()[:3]:
            theory = family.compile(episode).source
            assert flavor_by_name(theory, presentation).verify(theory).holds, name


def _schema_round_trip(spec, theory, presentation):
    flavor = flavor_by_name(theory, presentation)
    for skill in spec.team.tbox:
        premises, conclusions = patterns(skill)
        for conclusion in conclusions:
            text = flavor.rule(premises, conclusion)
            back = flavor.parser.rule(text)
            if presentation != 'discursive':
                back = symbolic_vars(back)
            back = (tuple(flavor.renaming.inverse().atom(p) for p in back[0]),
                    flavor.renaming.inverse().atom(back[1]))
            assert alpha_equal(back, (premises, conclusion)), (presentation, text)


@pytest.mark.parametrize('presentation', PRESENTATIONS)
def test_every_tbox_axiom_round_trips_as_a_schema(el_families, generated, presentation):
    for family in (*el_families.values(), *generated.values()):
        theory = family.compile(family.episodes()[0]).source
        _schema_round_trip(family.spec, theory, presentation)


@pytest.mark.parametrize('presentation', PRESENTATIONS)
@pytest.mark.parametrize('name', EL)
def test_every_fact_parses_back_to_its_base_atom(el_families, name, presentation):
    family = el_families[name]
    instance = family.compile(family.episodes()[-1])
    flavor = flavor_by_name(instance.source, presentation)
    codec = SurfaceCodec(flavor, (), ())
    vocab = Vocabulary.of_theory(instance.source)
    for p, arity in vocab.predicates.items():
        for terms in ([(c,) for c in vocab.constants] if arity == 1
                      else [(a, b) for a in vocab.constants for b in vocab.constants]):
            a = atom(p, *terms)
            assert codec.parse_atom(codec.render_atom(a)) == a
            assert codec.parse_atom(codec.render_atom(a) + '.') == a


# -- discursive -------------------------------------------------------------


@pytest.fixture(scope='module')
def recall_language(el_families):
    family = el_families['el-recall']
    return discursive_language(Vocabulary.of_theory(family.compile(family.episodes()[0]).source))


def test_discursive_reads_like_the_specification(el_families):
    X, Y, Z = var('X'), var('Y'), var('Z')
    family = el_families['el-sanctions']
    renderer, parser = discursive_language(Vocabulary.of_theory(family.compile(family.episodes()[0]).source))
    assert renderer.rule((atom('ownedBy', X, Y),), atom('relatedTo', X, Y)) == \
        'Whenever something is owned by something else, it is related to that thing.'
    nested = (atom('relatedTo', X, Y), atom('holdsAccountAt', Y, Z), atom('Sanctioned', Z))
    assert renderer.rule(nested, atom('Flagged', X)) == \
        'Anything that is related to something that holds account at something sanctioned is flagged.'
    assert renderer.atom(atom('banksWith', 'holder', 'bank')) == 'holder banks with bank.'
    rec, _ = discursive_language(Vocabulary.of_theory(
        el_families['el-recall'].compile(el_families['el-recall'].episodes()[0]).source))
    assert rec.rule((atom('hasPart', X, Y), atom('Defective', Y)), atom('AtRisk', X)) == \
        'Anything that has part something defective is at risk.'
    assert rec.rule((atom('hasDirectPart', X, Y),), atom('hasPart', X, Y)) == \
        'Whenever something has direct part something else, it has part that thing.'
    assert rec.rule((atom('AtRisk', X), atom('Shipped', X)), atom('Recall', X)) == \
        'Anything that is at risk and shipped is subject to recall.'
    assert rec.atom(atom('Cracked', 'valve')) == 'valve is cracked.'
    assert rec.atom(atom('hasPart', 'unit', 'valve')) == 'unit has part valve.'


@pytest.mark.parametrize('text', ['valve is cracked', 'The valve is cracked.', '  Valve   IS  cracked ',
                                  'the valve is Cracked!', '"valve is cracked"'])
def test_discursive_fact_parsing_is_normalised(recall_language, text):
    _, parser = recall_language
    assert parser.atom(text) == atom('Cracked', 'valve')


@pytest.mark.parametrize('text', ['valve is broken', 'Cracked(valve)', 'valve cracked', 'pump is cracked',
                                  'unit has part', ''])
def test_discursive_parser_refuses_what_it_cannot_express(recall_language, text):
    _, parser = recall_language
    with pytest.raises(ParseError):
        parser.atom(text)


def test_ambiguous_sentence_falls_back_to_explicit_conditional():
    vocab = Vocabulary({'r': 2, 's': 2, 't': 2, 'C': 1}, ('a',))
    renderer, parser = discursive_language(vocab)
    X, Y, Z, W = var('X'), var('Y'), var('Z'), var('W')
    premises = (atom('r', X, Y), atom('s', Y, Z), atom('t', X, W))
    text = renderer.rule(premises, atom('C', X))
    assert text.startswith('If '), text  # "Anything that ..." would not say where t attaches
    assert alpha_equal(parser.rule(text), (premises, atom('C', X)))


def test_ground_rules_are_explicit_conditionals(recall_language):
    renderer, parser = recall_language
    rule = ((atom('hasPart', 'unit', 'valve'), atom('Defective', 'valve')), atom('AtRisk', 'unit'))
    text = renderer.rule(*rule)
    assert text == 'If unit has part valve and valve is defective, then unit is at risk.'
    assert parser.rule(text) == rule


def test_verbalisations_must_be_distinct():
    with pytest.raises(Exception, match='collide'):
        Lexicon(Vocabulary({'hasPart': 2, 'HasPart': 2}, ()))


def test_article_named_individual_is_not_dropped():
    renderer, parser = discursive_language(Vocabulary({'Cracked': 1}, ('a', 'b')))
    assert parser.atom(renderer.atom(atom('Cracked', 'a'))) == atom('Cracked', 'a')
    assert normalise('The valve is cracked.') == 'valve is cracked'


# -- abstract ---------------------------------------------------------------


def _words(text):
    return set(re.findall(r'[A-Za-z_][A-Za-z_0-9]*', text))


def test_opaque_names_are_deterministic_and_injective(el_families):
    names = {}
    for family in el_families.values():
        for episode in family.episodes()[::5]:
            vocab = Vocabulary.of_theory(family.compile(episode).source)
            renaming = opaque_renaming(vocab)
            for p, word in renaming.predicates.items():
                assert names.setdefault(p, word) == word  # same word in every episode
                assert word[0].isupper() == (vocab.predicates[p] == 1)  # concepts capitalised, roles not
    assert len(set(names.values())) == len(names)
    agents = opaque_agents(('Lab', 'Registry', 'Analyst'))
    assert agents == opaque_agents(('Analyst', 'Lab', 'Registry'))
    assert len(set(agents.values())) == 3 and all(w[0].isupper() for w in agents.values())
    assert opaque_agents(('Lab',), seed=1) != opaque_agents(('Lab',), seed=0)


@pytest.mark.parametrize('name', EL)
def test_abstract_agent_prompts_hide_every_original_name(el_families, name):
    family = el_families[name]
    instance = family.compile(family.episodes()[0])
    flavor = flavor_by_name(instance.source, 'abstract')
    vocab = Vocabulary.of_team(family.spec.team, family.spec)
    original = {*vocab.predicates, *vocab.constants, *family.spec.team.agents,
                *Vocabulary.of_theory(instance.source).constants}
    channels = family.certificate.channels
    for style in ('compact', 'full'):
        agents = llm_team_factory(family.spec.team, lambda a: ScriptedClient([]), 'm', flavor='abstract',
                                  capabilities='schema', prompt_style=style)(instance, channels)
        for a, agent in agents.items():
            ctx = AgentContext(view=instance.public_view(a), round=1,
                               held=frozenset(instance.ownership.facts_of(instance.theory, a)),
                               inbox=((sorted(instance.agents)[0], instance.query),))
            prompt = agent.build_prompt(ctx)
            assert not (_words(prompt) & original), (a, _words(prompt) & original)
            assert not (_words(agent.system) & original)


def test_legacy_flavors_remain_available(el_families):
    family = el_families['el-recall']
    theory = family.compile(family.episodes()[0]).source
    for name in ALL_FLAVORS:
        assert flavor_by_name(theory, name).name == name


# -- solvability from the prompt alone --------------------------------------


@pytest.mark.parametrize('presentation', PRESENTATIONS)
@pytest.mark.parametrize('name', EL)
def test_prompt_solver_solves_every_held_out_episode(el_families, name, presentation):
    family = el_families[name]
    clients = []

    def team(instance, channels):
        flavor = flavor_by_name(instance.source, presentation)

        def client(agent):
            clients.append(PromptSolverClient(flavor))
            return clients[-1]
        return llm_team_factory(family.spec.team, client, 'prompt-solver', flavor=presentation,
                                capabilities='schema', prompt_style='compact', skip_idle=True)(instance, channels)
    session = FamilySession(family, split_episodes(family.episodes(), seed=0), team_factory=team,
                            policy_name='llm-' + presentation, max_rounds=12, patience=2)
    session.freeze(family.certificate.channels, 'certified')
    result = session.evaluate()
    assert result['summary']['success_rate'] == 1
    assert all(log['parser_coverage'] == 1 for run in result['runs']
               for log in run['llm_logs'].values() if log['parser_coverage'] is not None)
    assert all(run['trace']['rejection_count'] == 0 for run in result['runs'])
    assert not any(c.unreadable for c in clients)
