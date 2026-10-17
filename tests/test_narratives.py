"""The narrative presentation: form checks, and the audit comparison with the logic."""
import pytest

from proofflow import dataset as D
from proofflow.release.narratives import check_draft, compare, verify_narrative
from proofflow.study.execute import presented


@pytest.fixture(scope='module')
def records():
    return D.by_id()


def perfect_audit(r):
    """A reconstruction that equals the logic, written as an auditor would."""
    v = r.view('symbolic')
    a = {'agents': {x['name']: {'rules': list(x['skills']), 'receives': list(x['receives'])} for x in v['agents']},
         'goal': {'agent': v['answering_agent'], 'concept': v['query']}}
    if r.kind == 'instance':
        a['case'] = list(v['case'])
    else:
        spec = presented(r, 'symbolic').spec
        a['always'] = [str(x) for x in spec.required]
        a['optional'] = [str(x) for x in spec.optional]
        a['choices'] = [[[str(x) for x in o] for o in slot] for slot in spec.choices]
    return a


@pytest.mark.parametrize('rid', ['ai-001', 'af-091', 'ci-040', 'cf-001'])
def test_a_perfect_reconstruction_is_accepted(records, rid):
    assert compare(records[rid], perfect_audit(records[rid])) == []


def test_every_kind_of_error_is_found(records):
    r = records['cf-001']
    a = perfect_audit(r)
    name = next(iter(a['agents']))
    a['agents'][name]['rules'] = a['agents'][name]['rules'][1:] + ['Nonsense <= Other']
    a['agents'][name]['receives'] = []
    a['goal']['agent'] = 'Somebody'
    a['optional'] = a['optional'][1:]
    a['choices'] = []
    diffs = compare(r, a)
    for needle in ('rule missing', 'rule not in the record', 'receives', 'goal', 'optional', 'choices'):
        assert any(needle in d for d in diffs), needle


def test_reversed_rule_is_not_accepted(records):
    r = records['ai-001']
    a = perfect_audit(r)
    name = next(n for n, x in a['agents'].items() if x['rules'])
    lhs, rhs = a['agents'][name]['rules'][0].split(' <= ')
    a['agents'][name]['rules'][0] = '{} <= {}'.format(rhs, lhs)
    assert compare(r, a)


def test_conjunct_order_does_not_matter(records):
    r = next(x for x in records.values() if any('(' in s for a in x.view('symbolic')['agents'] for s in a['skills']))
    a = perfect_audit(r)
    for agent in a['agents'].values():
        agent['rules'] = ['({}) <= {}'.format(' and '.join(reversed(s.split(' <= ')[0][1:-1].split(' and '))),
                                              s.split(' <= ')[1]) if s.startswith('(') else s for s in agent['rules']]
    assert compare(r, a) == []


def test_form_check(records):
    r = records['ai-001']
    names = [a['name'] for a in r.view('symbolic')['agents']]
    setting = r.raw['presentations']['setting']
    good = {'team': setting + ' ' + '\n\n'.join('{} decides things.'.format(n) for n in names),
            'goal': '{} must decide.'.format(r.view('symbolic')['answering_agent']), 'cases': 'Facts.'}
    assert check_draft(r, good) == []
    assert any('setting' in p for p in check_draft(r, {**good, 'team': good['team'][len(setting) + 1:]}))
    assert any('lower case' in p for p in check_draft(r, {**good, 'cases': 'Facts. the case is small.'}))
    assert any('template' in p for p in check_draft(r, {**good, 'goal': good['goal'] + ' Anything that is X is Y.'}))
    assert any('forbidden' in p for p in check_draft(r, {**good, 'cases': 'They send a message.'}))
    assert any('not named' in p for p in check_draft(r, {**good, 'team': 'Nobody.'}))
    noise = next(x for x in records.values() if any('noise' in v['discursive']
                 for v in x.raw['presentations']['mapping']['predicates'].values()))
    phrase = next(v['discursive'] for v in noise.raw['presentations']['mapping']['predicates'].values()
                  if 'noise' in v['discursive'])
    names = [a['name'] for a in noise.view('symbolic')['agents']]
    draft = {'team': noise.raw['presentations']['setting'] + ' '
             + '\n\n'.join('{} records it when a site {}.'.format(n, phrase) for n in names),
             'goal': '{} must decide.'.format(noise.view('symbolic')['answering_agent']), 'cases': 'Facts.'}
    assert check_draft(noise, draft) == []   # the record's own word is allowed
    # A forbidden word inside the setting sentence, which team quotes verbatim, is allowed too.
    setting = 'A bank decides whether a payment made through any channel is reported.'
    channel = D.Record({**r.raw, 'presentations': {**r.raw['presentations'], 'setting': setting}})
    draft = {**good, 'team': setting + good['team'][len(r.raw['presentations']['setting']):]}
    assert check_draft(channel, draft) == []
    assert any('forbidden' in p for p in check_draft(channel, {**draft, 'cases': 'Each channel is open.'}))


def test_stored_narratives_verify(records):
    narrated = [r for r in records.values() if r.narrative]
    for r in narrated:
        assert verify_narrative(r) == [], r.id
    if narrated:
        r = narrated[0]
        broken = dict(r.raw, narrative={**r.raw['narrative'], 'reconstruction': {}})
        assert verify_narrative(D.Record(broken))


def test_design_input_and_prompt_in_the_narrative(records):
    from proofflow.study.design import design_prompt
    narrated = [r for r in records.values() if r.narrative]
    if not narrated:
        pytest.skip('no narratives attached yet')
    for r in narrated[:4]:
        for level in r.levels:
            inp = r.design_input('narrative', level)
            assert inp['team'] == r.narrative['team'] and ('cases' in inp) == (level != 'skills')
            _, prompt = design_prompt(r, 'narrative', level)
            assert r.narrative['team'] in prompt and 'Notation' not in prompt
