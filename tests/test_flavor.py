"""The invariance contract, the three independent variables, and the gen-AI gate."""

from __future__ import annotations

import random

import pytest

from proofflow.core.terms import atom
from proofflow.generation.build import GeneratorSpec, generate
from proofflow.generation.shapes import CATALOGUE, conjunction
from proofflow.flavor.flavor import Flavor, render_view, standard_flavors
from proofflow.flavor.framing import RoleFraming, build_directory, opaque_labels
from proofflow.flavor.generative import GenerativeFlavor, ScriptedClient
from proofflow.flavor.language import (PASSIVE_GRAMMAR, ControlledEnglishParser,
                                       ControlledEnglishRenderer, Grammar,
                                       ParseError, RenderError, SymbolicParser,
                                       SymbolicRenderer, check_invariance)
from proofflow.flavor.renaming import (IDENTITY, RenamingError, Renaming,
                                       lexicon_renaming, nonce_renaming,
                                       theory_symbols)
from proofflow.logics.horn import HornFact, HornRule, HornTheory
from proofflow.proof.proofs import minimal_proofs
from proofflow.logics.horn import HORN


@pytest.fixture
def site_theory():
    return HornTheory(
        facts=(HornFact("f1", atom("surveyed", "site7")),
               HornFact("f2", atom("calibrated", "site7"))),
        rules=(HornRule("r1", (atom("surveyed", "site7"), atom("calibrated", "site7")),
                        atom("ready", "site7")),),
        name="site")


# -- the round-trip contract -------------------------------------------


@pytest.mark.parametrize("flavor_index", range(4))
def test_every_standard_flavor_satisfies_invariance(site_theory, flavor_index):
    flavor = standard_flavors(site_theory, seed=3)[flavor_index]
    report = flavor.verify(site_theory)
    assert report.holds, report.explain()


def test_invariance_holds_for_a_second_grammar(site_theory):
    predicates, constants = theory_symbols(site_theory)
    renaming = nonce_renaming(predicates, constants, seed=1)
    report = check_invariance(site_theory, renaming,
                              ControlledEnglishRenderer(PASSIVE_GRAMMAR),
                              ControlledEnglishParser(PASSIVE_GRAMMAR))
    assert report.holds, report.explain()


def test_invariance_fails_loudly_when_a_renderer_loses_content(site_theory):
    class Lossy(ControlledEnglishRenderer):
        def rule(self, premises, conclusion):
            return super().rule(premises[:1], conclusion)

    report = check_invariance(site_theory, IDENTITY, Lossy(), ControlledEnglishParser())
    assert not report.holds
    assert any("rule r1" in m for m in report.mismatches)


def test_capitalisation_is_refused_when_it_would_not_invert():
    theory = HornTheory(facts=(HornFact("f", atom("inspected", "Depot")),), rules=())
    with pytest.raises(RenderError, match="not invertible"):
        ControlledEnglishRenderer().theory(theory)


def test_renaming_must_be_injective():
    with pytest.raises(RenamingError, match="not injective"):
        Renaming(predicates={"a": "x", "b": "x"})


def test_renaming_preserves_source_identifiers(site_theory):
    predicates, constants = theory_symbols(site_theory)
    renamed = nonce_renaming(predicates, constants, seed=0).theory(site_theory)
    assert [f.fact_id for f in renamed.facts] == [f.fact_id for f in site_theory.facts]
    assert [r.rule_id for r in renamed.rules] == [r.rule_id for r in site_theory.rules]


def test_renaming_preserves_the_proof_structure(site_theory):
    predicates, constants = theory_symbols(site_theory)
    renaming = nonce_renaming(predicates, constants, seed=0)
    before = minimal_proofs(HORN.compile(site_theory), atom("ready", "site7"))
    after = minimal_proofs(HORN.compile(renaming.theory(site_theory)),
                           renaming.atom(atom("ready", "site7")))
    assert len(before) == len(after) == 1
    assert before.proofs[0].size == after.proofs[0].size


@pytest.mark.parametrize("shape_name", sorted(CATALOGUE))
def test_invariance_across_the_shape_catalogue(shape_name):
    shape = CATALOGUE[shape_name](random.Random(0))
    instance, _ = generate(GeneratorSpec(shape=shape, agents=3, individual="x"), seed=0)
    for flavor in standard_flavors(instance.source, seed=1):
        assert flavor.verify(instance.source).holds, flavor.describe()


def test_strict_parser_rejects_out_of_grammar_text():
    with pytest.raises(ParseError):
        ControlledEnglishParser().atom("the depot might be ready")


# -- the three variables stay separate ----------------------------------


def test_renderer_is_independent_of_renaming(site_theory):
    predicates, constants = theory_symbols(site_theory)
    renaming = lexicon_renaming(predicates, ("alpha", "beta", "gamma"),
                                constants, ("delta",))
    plain = Flavor("a", renaming, ControlledEnglishRenderer(), ControlledEnglishParser())
    passive = Flavor("b", renaming, ControlledEnglishRenderer(PASSIVE_GRAMMAR),
                     ControlledEnglishParser(PASSIVE_GRAMMAR))
    a, b = plain.atom(atom("ready", "site7")), passive.atom(atom("ready", "site7"))
    assert a != b
    assert "beta" in a and "beta" in b   # same vocabulary, different syntax


def test_framing_modes_differ_as_specified():
    instance, _ = generate(GeneratorSpec(shape=conjunction(2), agents=3), seed=1)
    theory, ownership = instance.theory, instance.ownership
    assert build_directory(theory, ownership, RoleFraming("none")) is None
    aligned = build_directory(theory, ownership, RoleFraming("aligned"))
    obscured = build_directory(theory, ownership, RoleFraming("obscured"))
    mismatched = build_directory(theory, ownership, RoleFraming("mismatched"))
    assert set(aligned.values()) == set(mismatched.values())
    assert all(aligned[a] != mismatched[a] for a in ownership.agents)
    assert len(set(obscured.values())) == len(ownership.agents)


def test_directory_uses_the_flavor_vocabulary():
    """A directory in base symbols would leak the vocabulary and break pairing."""
    instance, _ = generate(GeneratorSpec(shape=conjunction(2), agents=3), seed=1)
    flavor = [f for f in standard_flavors(instance.source, seed=0,
                                          framing=RoleFraming("aligned"))
              if f.name == "domain"][0]
    view = render_view(instance, instance.answering_agent, flavor)
    joined = " ".join(view.directory.values())
    assert "goal" not in joined and "leaf" not in joined


def test_opaque_labels_do_not_encode_position():
    agents = tuple("A{}".format(i) for i in range(6))
    labels = opaque_labels(agents, seed=2)
    assert len(set(labels.values())) == len(agents)
    assert [labels[a] for a in agents] != sorted(labels.values())


def test_rendered_view_never_exceeds_the_public_view():
    instance, _ = generate(GeneratorSpec(shape=conjunction(2), agents=3), seed=2)
    flavor = standard_flavors(instance.source, seed=0)[0]
    for agent in instance.agents:
        view = render_view(instance, agent, flavor)
        permitted = instance.public_view(agent)
        assert len(view.facts) == len(permitted.facts)
        assert len(view.rules) == len(permitted.rules)
        assert str(instance.requirements().exact().message_count) not in view.text


# -- the generative layer -----------------------------------------------


@pytest.fixture
def domain_flavor(site_theory):
    return [f for f in standard_flavors(site_theory, seed=0) if f.name == "domain"][0]


def test_faithful_generation_passes_back_translation(site_theory, domain_flavor):
    base = domain_flavor.renderer.theory(domain_flavor.renaming.theory(site_theory))
    client = ScriptedClient(["Some prose that says the same thing.", base])
    rendering = GenerativeFlavor(domain_flavor, client, model="scripted").render_theory(site_theory)
    assert rendering.verified
    assert not rendering.certified, "prose is reviewed, never certified"
    assert "not a certificate" in rendering.status()


def test_lossy_generation_is_caught(site_theory, domain_flavor):
    client = ScriptedClient([
        "The depot has been sealed, so it is calibrated.",
        "Depot is sealed.\nIf depot is sealed, then depot is calibrated."])
    rendering = GenerativeFlavor(domain_flavor, client, model="scripted").render_theory(site_theory)
    assert not rendering.verified
    assert any("did not survive" in m for m in rendering.mismatches)


def test_hallucinated_content_is_caught(site_theory, domain_flavor):
    base = domain_flavor.renderer.theory(domain_flavor.renaming.theory(site_theory))
    client = ScriptedClient(["prose", base + "\nDepot is inspected."])
    rendering = GenerativeFlavor(domain_flavor, client, model="scripted").render_theory(site_theory)
    assert not rendering.verified
    assert any("does not state" in m for m in rendering.mismatches)


def test_unparseable_back_translation_is_a_failure_not_a_pass(site_theory, domain_flavor):
    client = ScriptedClient(["prose", "I think the depot is probably fine."])
    rendering = GenerativeFlavor(domain_flavor, client, model="scripted").render_theory(site_theory)
    assert not rendering.verified
    assert any("did not parse" in m for m in rendering.mismatches)


def test_unchecked_rendering_is_never_mistaken_for_verified(site_theory, domain_flavor):
    client = ScriptedClient(["prose"])
    rendering = GenerativeFlavor(domain_flavor, client, verify=False).render_theory(site_theory)
    assert not rendering.checked and not rendering.verified
    assert "unchecked" in rendering.status()


def test_generation_records_its_prompts(site_theory, domain_flavor):
    base = domain_flavor.renderer.theory(domain_flavor.renaming.theory(site_theory))
    client = ScriptedClient(["prose", base])
    rendering = GenerativeFlavor(domain_flavor, client, model="m").render_theory(site_theory)
    assert rendering.render_prompt and rendering.backtranslate_prompt
    assert rendering.base_text == base
    assert rendering.model == "m"
