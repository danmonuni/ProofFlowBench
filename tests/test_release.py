"""The release pipeline: four disjoint datasets, presentations, directives, loader, verify, docs."""
import gzip
import json
import random
import re
import string

import pytest

from proofflow.generation.families import FamilySpec, FamilyViolation, certify, check_case, family_from_shape
from proofflow.logics.operational_el import patterns
from proofflow.generation.shapes import SCALED_CATALOGUE, chain
from proofflow.generation.skins import rename_family
from proofflow.release import build as rb
from proofflow.release.directives import FlavorDirectives
from proofflow.release.presentations import (PresentationCompiler, PresentationError, compile_reply,
                                             concept_identifier, naming_prompt, relation_identifier)
from proofflow.release.structure import description_graph, structure_key

DIRECTIVES = FlavorDirectives.from_document({
    'version': 'flavor-directives-v1',
    'domains': [{'key': 'ward', 'description': 'a hospital ward', 'case': 'patient'},
                {'key': 'depot', 'description': 'a bus depot', 'case': 'bus'}],
    'framing': 'Units of one organisation.', 'agents': 'units', 'register': 'plain',
    'avoid': ['real names'], 'notes': 'Keep it short.'})


def _letters(k):
    out = ''
    k += 1
    while k:
        k, r = divmod(k - 1, 26)
        out = string.ascii_lowercase[r] + out
    return out


def fake_reply(prompt: str) -> str:
    """A systematic, valid naming for any prompt (what a namer must return)."""
    concepts = re.findall(r'^  (C\d+):', prompt, re.M)
    relations = re.findall(r'^  (R\d+)$', prompt, re.M)
    agents = sorted(set(re.findall(r'^  (A\d+):', prompt, re.M)), key=lambda k: int(k[1:]))
    individuals = re.findall(r'\b(I\d+)\b', prompt.split('Cases: individuals', 1)[1].split('\n', 1)[0])
    return json.dumps({
        'domain': 'test', 'setting': 'A test procedure.',
        'concepts': {c: 'has quality ' + _letters(int(c[1:])) for c in concepts},
        'relations': {r: 'links to ' + _letters(int(r[1:])) for r in relations},
        'agents': {a: 'Unit' + _letters(int(a[1:])).capitalize() for a in agents},
        'individuals': {i: 'thing' + _letters(int(i[1:])) for i in dict.fromkeys(individuals)}})


@pytest.fixture(scope='module')
def release(tmp_path_factory):
    root = tmp_path_factory.mktemp('release')
    config = rb.ReleaseConfig(name='test', per_dataset=4, seeds=2, motifs=('chain', 'conjunction', 'fork'),
                              seed_bases={'acyclic-instance': 10, 'acyclic-family': 20,
                                          'cyclic-instance': 30, 'cyclic-family': 40})
    result = rb.build(config, DIRECTIVES)
    rb.write(result, root)
    return root, result


# -- structure ----------------------------------------------------------------


def test_structure_key_is_renaming_invariant():
    spec = family_from_shape(chain(3), seed=1, optional_facts=2)
    preds = sorted(spec.team.placement) + sorted({a.predicate for s in spec.team.tbox
                                                  for side in patterns(s) for a in side})
    rename = {p: 'p{}'.format(k) for k, p in enumerate(dict.fromkeys(preds))}
    agents = {a: 'Z{}'.format(k) for k, a in enumerate(reversed(spec.team.agents))}
    other = rename_family(spec, rename, agents, {x: x for x in spec.domain}, 'renamed')
    assert structure_key(other) == structure_key(spec)
    assert structure_key(family_from_shape(chain(4), seed=1, optional_facts=2)) != structure_key(spec)


def test_description_graph_equals_certified_channels():
    for seed in range(3):
        spec = family_from_shape(SCALED_CATALOGUE['fork'](random.Random(seed)), seed, optional_facts=2,
                                 alternatives=2)
        family = certify(spec)
        assert description_graph(spec) == family.certificate.channels


def test_spread_alternatives_make_cases_differ():
    spec = family_from_shape(chain(4), seed=3, optional_facts=1, alternatives=2, choice_slots=1, spread=True)
    with pytest.raises(FamilyViolation):
        certify(spec, allow_revisits=True)
    channels = set()
    for mask in range(spec.size):
        try:
            req, _, _ = check_case(spec, mask, allow_revisits=True)
            channels.add(frozenset(req.channels))
        except FamilyViolation:
            pass
    assert len(channels) >= 2


def test_spread_off_keeps_the_draws():
    a = family_from_shape(chain(4), seed=5, optional_facts=2, alternatives=2)
    b = family_from_shape(chain(4), seed=5, optional_facts=2, alternatives=2, spread=False)
    assert a == b


# -- directives -------------------------------------------------------------


def test_directives_validate_and_balance():
    ids = ['x{}'.format(k) for k in range(7)]
    assign = DIRECTIVES.assign(ids, 'salt')
    counts = sorted(list(assign.values()).count(k) for k in ('ward', 'depot'))
    assert counts == [3, 4] and assign == DIRECTIVES.assign(ids, 'salt')
    with pytest.raises(ValueError):
        FlavorDirectives.from_document({'version': 'flavor-directives-v1', 'agents': 'robots'})
    with pytest.raises(ValueError):
        FlavorDirectives.from_document({'version': 'flavor-directives-v1', 'tone': 'x'})
    assert FlavorDirectives().assign(['a'])['a'] is None
    assert any('hospital ward' in line for line in DIRECTIVES.instructions('ward'))


# -- the build ----------------------------------------------------------------


def test_build_writes_four_disjoint_datasets(release):
    root, result = release
    rel = json.loads((root / 'release.json').read_text())
    assert rel['disjointness']['disjoint']
    for d in rb.DATASETS:
        rs = rb.read_records(root, d)
        assert 1 <= len(rs) <= 4
        assert all(r['dataset'] == d and r['id'].startswith(rb.PREFIX[d]) for r in rs)
        if d.endswith('family'):
            assert all(r['targets']['description_determined'] for r in rs)
        assert all(r['domain'] in ('ward', 'depot') for r in rs)
        row, _ = rb.parse_dataset(d)
        from proofflow.release.structure import is_acyclic
        assert all(is_acyclic(map(tuple, r['targets']['channels'])) == (row == 'acyclic') for r in rs)


def test_build_is_deterministic(release):
    root, result = release
    again = rb.build(result.config, DIRECTIVES)
    for d in rb.DATASETS:
        assert [r['structure_key'] for r in again.datasets[d]] == [r['structure_key'] for r in result.datasets[d]]


def test_config_rejects_overlapping_seed_blocks():
    with pytest.raises(ValueError):
        rb.ReleaseConfig(seeds=50, seed_bases={'acyclic-instance': 0, 'acyclic-family': 10,
                                               'cyclic-instance': 100, 'cyclic-family': 200})


# -- presentations ----------------------------------------------------------------


def test_identifiers_from_phrases():
    assert concept_identifier('has a cracked seal') == 'HasCrackedSeal'
    assert concept_identifier('is a recall candidate') == 'RecallCandidate'
    assert concept_identifier('is grounded') == 'Grounded'
    assert relation_identifier('is supplied by') == 'isSuppliedBy'


def _named_release(root):
    for d in rb.DATASETS:
        rs = rb.read_records(root, d)
        for r in rs:
            prompt, _ = naming_prompt(FamilySpec.from_document(r['specification']), DIRECTIVES, r['domain'])
            r['presentations'] = compile_reply(r, fake_reply(prompt), 'test-namer', DIRECTIVES)
        rb.write_records(root, d, rs)
    rb.refresh_manifests(root)


def test_reply_checks_and_views(release):
    root, _ = release
    _named_release(root)
    r = rb.read_records(root, 'acyclic-instance')[0]
    block = r['presentations']
    assert set(block['views']) == {'abstract', 'symbolic', 'discursive', 'shuffled'}
    assert 'case' in block['views']['symbolic'] and 'case_space' not in block['views']['symbolic']
    assert all(m['symbolic'].startswith('HasQuality') or m['symbolic'].startswith('linksTo')
               for m in block['mapping']['predicates'].values())
    fam = rb.read_records(root, 'cyclic-family')[0]
    assert 'case_space' in fam['presentations']['views']['discursive']


def test_bad_replies_are_rejected(release):
    root, _ = release
    r = rb.read_records(root, 'acyclic-family')[0]
    prompt, _ = naming_prompt(FamilySpec.from_document(r['specification']), DIRECTIVES, r['domain'])
    good = json.loads(fake_reply(prompt))
    dup = json.loads(json.dumps(good))
    first, second = list(dup['concepts'])[:2]
    dup['concepts'][second] = dup['concepts'][first]
    missing = json.loads(json.dumps(good))
    missing['concepts'].pop(first)
    bad_phrase = json.loads(json.dumps(good))
    bad_phrase['concepts'][first] = 'Cracked Seal!'
    clash = json.loads(json.dumps(good))
    clash['agents'][list(clash['agents'])[0]] = concept_identifier(clash['concepts'][first])
    for reply in (dup, missing, bad_phrase, clash, 'no json here'):
        with pytest.raises(PresentationError):
            compile_reply(r, reply if isinstance(reply, str) else json.dumps(reply), 'x', DIRECTIVES)


def test_noun_relations_take_that_and_round_trip():
    from proofflow.core.terms import Atom, Var, atom
    from proofflow.flavor.presentation import Vocabulary, alpha_equal, discursive_language
    vocab = Vocabulary.of_atoms([atom('hasBoiler', 'premises', 'b1'), atom('Broken', 'b1'),
                                 atom('WaterFailure', 'premises'), atom('storedIn', 'premises', 'b1')])
    renderer, parser = discursive_language(vocab, {'hasBoiler': 'has a boiler', 'Broken': 'is broken',
                                                   'WaterFailure': 'has a water supply failure',
                                                   'storedIn': 'is stored in'})
    x, y = Var('X'), Var('Y')
    cases = {
        'Anything that has a boiler that is broken has a water supply failure.':
            ((Atom('hasBoiler', (x, y)), Atom('Broken', (y,))), Atom('WaterFailure', (x,))),
        'Anything that has a boiler has a water supply failure.':
            ((Atom('hasBoiler', (x, y)),), Atom('WaterFailure', (x,))),
        'Anything that is stored in something broken has a water supply failure.':
            ((Atom('storedIn', (x, y)), Atom('Broken', (y,))), Atom('WaterFailure', (x,))),
    }
    for text, rule in cases.items():
        assert renderer.rule(*rule) == text
        assert alpha_equal(parser.rule(text), rule)


def test_individual_repeating_its_relation_is_rejected(release):
    root, _ = release
    hits = 0
    for r in (r for d in rb.DATASETS for r in rb.read_records(root, d)):
        prompt, ph = naming_prompt(FamilySpec.from_document(r['specification']), DIRECTIVES, r['domain'])
        if len(ph.relations) != 1:
            continue
        for i in ph.individuals:
            reply = json.loads(fake_reply(prompt))
            reply['relations'] = {k: 'has a widget' for k in ph.relations}
            reply['individuals'][i] = 'widget'
            try:
                compile_reply(r, json.dumps(reply), 'x', DIRECTIVES)
            except PresentationError as exc:
                assert 'repeats its relation' in str(exc)
                hits += 1
            reply['individuals'][i] = 'W1'   # a tag is accepted
            compile_reply(r, json.dumps(reply), 'x', DIRECTIVES)
        if hits:
            break
    assert hits


def test_shuffled_control_is_a_derangement_with_the_same_target(release):
    root, _ = release
    from proofflow import dataset as ds
    for name in rb.DATASETS:
        for rec in ds.records(name, root):
            m = rec.raw['presentations']['mapping']
            for kind in ('predicates', 'agents', 'individuals'):
                shuffled = [x['shuffled'] for x in m[kind].values()]
                named = [x['symbolic'] for x in m[kind].values()]
                assert sorted(shuffled) == sorted(named)              # a permutation of the names
            if len(m['agents']) > 1:
                assert all(x['shuffled'] != x['symbolic'] for x in m['agents'].values())
            names = {a: x['shuffled'] for a, x in m['agents'].items()}
            assert rec.shown_channels('shuffled') == {(names[i], names[j]) for i, j in rec.channels}
            assert {a['name'] for a in rec.view('shuffled')['agents']} == set(names.values())


class FakeClient:
    def __init__(self, fail_first=True):
        self.calls = 0
        self.fail_first = fail_first
        self.last_usage = {'cost': 0.0}

    def complete(self, prompt, system=None, max_tokens=None):
        self.calls += 1
        if self.fail_first and self.calls == 1:
            return '{"domain": "x"}'
        return fake_reply(prompt)


def test_api_compiler_retries_with_the_error(release):
    root, _ = release
    r = rb.read_records(root, 'cyclic-instance')[0]
    client = FakeClient()
    block = PresentationCompiler(client, 'fake-model', DIRECTIVES).compile(r)
    assert client.calls == 2 and block['namer'] == 'fake-model'
    with pytest.raises(PresentationError):
        PresentationCompiler(type('Bad', (), {'complete': lambda *a, **k: 'nope', 'last_usage': None})(),
                             'bad', DIRECTIVES, retries=1).compile(r)


# -- loader, verify, docs --------------------------------------------------------------


def test_loader_levels_and_subset(release):
    root, _ = release
    from proofflow import dataset as ds
    fam = ds.records('acyclic-family', root)[0]
    inst = ds.records('acyclic-instance', root)[0]
    assert fam.levels == ('skills', 'case-space') and inst.levels == ('case',)
    assert 'case_space' in fam.design_input('abstract', 'case-space')
    assert 'case_space' not in fam.design_input('abstract', 'skills')
    assert 'case' in inst.design_input('discursive', 'case')
    with pytest.raises(ValueError):
        inst.design_input('symbolic', 'skills')
    assert fam.recertify() == fam.channels and inst.recertify() == inst.channels
    sub = ds.evaluation_subset(per_dataset=2, root=root)
    assert sub == ds.evaluation_subset(per_dataset=2, root=root)
    assert all(len(v) <= 2 for v in sub.values())


def test_verify_and_docs(release, tmp_path):
    root, _ = release
    from proofflow.release.docs import write_docs
    from proofflow.release.verify import verify
    report = verify(root, recertify=True)
    assert report['ok'], report
    paths = write_docs(root, tmp_path / 'docs')
    assert len(paths) == 5 and 'Catalogue' in paths[1].read_text()
    # corrupting a file is caught
    path = rb.records_path(root, 'acyclic-family')
    data = gzip.decompress(path.read_bytes()) + b'\n'
    path.write_bytes(gzip.compress(data))
    assert not verify(root)['ok']
