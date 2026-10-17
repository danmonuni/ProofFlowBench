"""Choice slots: relevant ABox evidence varies while the certified channels do not."""
from dataclasses import replace
import random
import pytest
from proofflow.core.terms import atom
from proofflow.generation.el_catalogue import EL_CATALOGUE, recall
from proofflow.generation.families import (CertifiedFamily, FamilySpec, FamilyViolation,
                                           certify, family_from_shape)
from proofflow.generation.shapes import CATALOGUE, conjunction
from proofflow.logics.operational_el import TeamSpec
from proofflow.runtime.agents import OraclePolicy
from proofflow.runtime.engine import RunConfig, run, symbolic_agents
from proofflow.topology.reachability import solves

EXPECTED = {
    'el-recall': {('Registry', 'Analyst'), ('Lab', 'Analyst'), ('Analyst', 'Compliance')},
    'el-pneumonia': {('Lab', 'Physician'), ('Imaging', 'Radiology'), ('Radiology', 'Physician')},
    'el-sanctions': {('Registry', 'Risk'), ('Banking', 'Risk'), ('KYC', 'Risk'), ('Risk', 'Officer')},
}


@pytest.mark.parametrize('name', sorted(EL_CATALOGUE))
def test_el_catalogue_certifies_with_intended_channels(name):
    family = certify(EL_CATALOGUE[name]())
    assert family.certificate.channels == EXPECTED[name]
    assert family.certificate.episodes_checked == family.spec.size
    assert family.certificate.proof_skill_sets > 1
    assert 'choice-products' in family.certificate.scope


def test_relevant_evidence_changes_the_proof_not_the_channels():
    family = certify(recall())
    spec = family.spec
    a = family.compile(spec.episode(spec.encode(0, (0, 0, 0))))
    b = family.compile(spec.episode(spec.encode(0, (1, 2, 1))))
    proof = lambda i: {i.theory.sources[s.source].parent for s in i.proofs().proofs[0].steps}
    assert proof(a) != proof(b)
    assert a.requirements().exact().channels == b.requirements().exact().channels
    for edge in family.certificate.channels:
        assert not solves(b.theory, b.ownership, family.certificate.channels - {edge}, b.query)


def test_role_assertion_travels_between_agents():
    family = certify(recall())
    instance = family.compile(family.spec.episode(0))
    req = instance.requirements().exact()
    trace = run(instance, symbolic_agents(instance, lambda _: OraclePolicy(req)),
                RunConfig(channels=req.channels))
    assert trace.solved
    roles = [m for m in trace.messages if m.atom.arity == 2]
    assert [(m.sender, m.recipient, m.atom.predicate) for m in roles] == [
        ('Registry', 'Analyst', 'hasPart')]


def test_choice_index_round_trip_and_validation():
    spec = recall()
    seen = set()
    for mask in range(spec.size):
        subset, picks = spec.decode(mask)
        assert spec.encode(subset, picks) == mask
        episode = spec.episode(mask)
        assert spec.validate_episode(episode) == mask
        seen.add(frozenset(episode.abox))
    assert len(seen) == spec.size
    episode = spec.episode(0)
    with pytest.raises(FamilyViolation, match='exactly one complete bundle'):
        spec.validate_episode(replace(episode, abox=episode.abox + (atom('Corroded', 'valve'),)))
    dropped = tuple(a for a in episode.abox if a.predicate != 'Cracked')
    with pytest.raises(FamilyViolation, match='exactly one complete bundle'):
        spec.validate_episode(replace(episode, abox=dropped))


def test_choice_that_moves_evidence_is_rejected_not_unioned():
    spec = recall()
    placement = dict(spec.team.placement, hasComponent='Lab')
    team = TeamSpec(spec.team.agents, spec.team.tbox, spec.team.owner_t, placement)
    with pytest.raises(FamilyViolation, match='unioning is forbidden'):
        certify(replace(spec, team=team))


def test_overlapping_bundles_are_rejected():
    spec = recall()
    with pytest.raises(ValueError, match='distinct and disjoint'):
        replace(spec, optional=spec.optional + (atom('Cracked', 'valve'),))
    with pytest.raises(ValueError, match='at least two'):
        replace(spec, choices=spec.choices + (((atom('Audited', 'other'),),),))


def test_choice_family_documents_recertify():
    family = certify(recall())
    again = CertifiedFamily.from_document(family.to_document())
    assert again.certificate == family.certificate
    tampered = family.to_document()
    tampered['specification']['choices'] = tampered['specification']['choices'][:-1]
    with pytest.raises(FamilyViolation):
        CertifiedFamily.from_document(tampered)


def test_plain_families_keep_v1_documents():
    spec = family_from_shape(conjunction(2), optional_facts=2)
    doc = spec.to_document()
    assert doc['version'] == 'invariant-family-v1' and 'choices' not in doc
    assert 'proof_skill_sets' not in certify(spec).certificate.to_document()
    assert FamilySpec.from_document(doc) == spec


@pytest.mark.parametrize('name', sorted(CATALOGUE))
def test_shape_alternatives_certify_and_vary_proofs(name):
    shape = CATALOGUE[name](random.Random(0))
    plain = certify(family_from_shape(shape, 0, agents=1 if name == 'local' else None,
                                      optional_facts=1))
    varied = certify(family_from_shape(shape, 0, agents=1 if name == 'local' else None,
                                       optional_facts=1, alternatives=2))
    assert varied.certificate.proof_skill_sets > 1
    assert plain.certificate.channels <= varied.certificate.channels
    if name == 'local':
        assert not varied.certificate.channels


def test_random_shapes_do_not_depend_on_hash_seed():
    import os, subprocess, sys
    code = ('import random; from proofflow.generation.shapes import CATALOGUE; '
            'print([CATALOGUE["random"](random.Random(s)).rules for s in range(8)])')
    outputs = {subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, check=True,
                              env={**os.environ, 'PYTHONHASHSEED': str(h)}).stdout for h in (1, 2, 3)}
    assert len(outputs) == 1


@pytest.mark.parametrize('name', sorted(EL_CATALOGUE))
def test_opaque_renaming_preserves_the_certificate(name):
    from proofflow.generation.el_catalogue import opaque
    plain, hidden = certify(EL_CATALOGUE[name]()), certify(opaque(EL_CATALOGUE[name]()))
    assert len(plain.certificate.channels) == len(hidden.certificate.channels)
    assert plain.certificate.episodes_checked == hidden.certificate.episodes_checked
    assert plain.certificate.proof_skill_sets == hidden.certificate.proof_skill_sets
    words = {'Registry', 'Lab', 'Analyst', 'hasPart', 'Defective', 'Risk', 'Sanctioned', 'Physician'}
    text = ' '.join(s for a in hidden.spec.team.agents for s in hidden.spec.team.skill_view(a))
    assert not any(w in text or w in hidden.spec.team.agents for w in words)
