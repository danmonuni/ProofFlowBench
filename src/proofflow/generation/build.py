"""From a shape to a verified instance.

The order of operations is the whole point.  A shape is realised into a theory,
ownership is assigned, and then the query's support is re-derived *from the
theory* and checked.  The planted shape is never used as the label: one extra
rule can make the planted requirements wrong while the shape still looks right,
and a generator that trusts its own plan will report ground truth that the
theory does not support.

An instance that fails its declared guarantees is returned with the failures
attached rather than silently repaired, so a generation sweep can report how
often it had to discard rather than quietly changing the distribution.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import (Dict, FrozenSet, Iterable, List, Mapping, Optional,
                    Sequence, Set, Tuple)

from ..core.instance import Instance
from ..core.normal import PUBLIC
from ..core.terms import Atom, Const, atom
from ..logics.horn import HORN, HornFact, HornRule, HornTheory
from ..partition.ownership import AgentId, Ownership
from ..topology.audit import AuditReport, audit_instance
from ..topology.protocol import Protocol
from .shapes import ProofShape, ShapeRule


@dataclass(frozen=True)
class GeneratorSpec:
    """Declared controls for one generated instance.

    ``crossing_fraction`` is a *target*: the realised fraction is measured and
    reported, because rounding and small proofs make an exact hit impossible
    and a generator that claimed otherwise would be lying about its own
    manipulation.
    """

    shape: ProofShape
    agents: int = 3
    crossing_fraction: float = 1.0
    distractor_facts: int = 0
    distractor_rules: int = 0
    answering_agent: Optional[AgentId] = None
    individual: Optional[str] = None
    require_unique_proof: bool = True
    require_acyclic_agent_graph: bool = False
    protocol: Protocol = Protocol()
    owner_override: Mapping[str, AgentId] = field(default_factory=dict)
    #: Seed for the ownership assignment alone.  Holding this fixed while the
    #: content seed varies produces a *task family*: instances that differ in
    #: theory but share who is responsible for what.  The distinction matters,
    #: since a family graph fitted over instances with unrelated
    #: ownership describes no task.
    ownership_seed: Optional[int] = None

    def agent_ids(self) -> Tuple[AgentId, ...]:
        return tuple("A{}".format(i) for i in range(self.agents))


@dataclass(frozen=True)
class GenerationReport:
    """What the generator achieved, and where it fell short."""

    instance_id: str
    shape: str
    requested_crossing: float
    realised_crossing: float
    minimal_proofs: int
    unique_producer: bool
    acyclic_agent_graph: bool
    min_messages: Optional[int]
    audit: AuditReport
    failures: Tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        return not self.failures and self.audit.passed

    def describe(self) -> str:  # pragma: no cover - reporting aid
        lines = ["generated {} from shape {}".format(self.instance_id, self.shape)]
        lines.append("  crossing: requested {:.2f}, realised {:.2f}".format(
            self.requested_crossing, self.realised_crossing))
        lines.append("  minimal proofs: {}; unique producer: {}; acyclic agents: {}".format(
            self.minimal_proofs, self.unique_producer, self.acyclic_agent_graph))
        lines.append("  minimum messages: {}".format(self.min_messages))
        for f in self.failures:
            lines.append("  FAILURE {}".format(f))
        lines.append("  " + str(self.audit).replace("\n", "\n  "))
        return "\n".join(lines)


def _atom_for(name: str, individual: Optional[str]) -> Atom:
    return atom(name, individual) if individual else atom(name)


def realise(shape: ProofShape, individual: Optional[str] = None,
            prefix: str = "") -> HornTheory:
    """Turn a shape into a ground Horn theory, one source item per element."""
    shape.validate()
    facts = tuple(
        HornFact("{}f_{}".format(prefix, leaf), _atom_for(leaf, individual))
        for leaf in shape.leaves)
    rules = tuple(
        HornRule("{}r_{}".format(prefix, r.conclusion),
                 tuple(_atom_for(p, individual) for p in r.premises),
                 _atom_for(r.conclusion, individual))
        for r in shape.rules)
    return HornTheory(facts=facts, rules=rules, name=shape.name)


def add_distractors(theory: HornTheory, shape: ProofShape, rng: random.Random,
                    extra_facts: int = 0, extra_rules: int = 0,
                    individual: Optional[str] = None) -> HornTheory:
    """Add irrelevant material that cannot reach the goal.

    Distractor conclusions are drawn from a disjoint namespace and no
    distractor rule concludes an atom the proof uses, so by construction they
    create neither an alternative proof nor a bypass.  This is checked rather
    than assumed: :func:`generate` re-derives support afterwards and will catch
    a violation regardless.
    """
    facts = list(theory.facts)
    rules = list(theory.rules)
    proof_atoms = set(shape.atoms)
    pool: List[Atom] = [f.atom for f in facts]

    for i in range(extra_facts):
        name = "d_fact_{}".format(i)
        if name in proof_atoms:  # pragma: no cover - namespace is disjoint
            continue
        a = _atom_for(name, individual)
        facts.append(HornFact("f_{}".format(name), a))
        pool.append(a)

    for i in range(extra_rules):
        name = "d_concl_{}".format(i)
        arity = rng.randint(1, 2) if len(pool) > 1 else 1
        premises = tuple(rng.sample(pool, min(arity, len(pool))))
        a = _atom_for(name, individual)
        rules.append(HornRule("r_{}".format(name), premises, a))
        pool.append(a)

    return HornTheory(tuple(facts), tuple(rules), name=theory.name)


def assign_ownership(shape: ProofShape, spec: GeneratorSpec,
                     rng: random.Random, theory: HornTheory) -> Tuple[Ownership, float]:
    """Assign owners, aiming at the requested proof-edge crossing fraction.

    Rule owners are chosen consumer-first: for each rule, with probability
    ``crossing_fraction`` pick an agent that produces none of its premises, and
    otherwise inherit a premise producer's agent.  Leaves follow the rule that
    consumes them where that keeps the fraction on target.
    """
    agents = spec.agent_ids()
    producer_of: Dict[str, str] = {r.conclusion: "r_{}".format(r.conclusion)
                                   for r in shape.rules}
    owner: Dict[str, AgentId] = {}

    # Rules in topological order so a premise's owner is known when needed.
    ordered: List[ShapeRule] = []
    placed: Set[str] = set(shape.leaves)
    remaining = list(shape.rules)
    while remaining:
        ready = [r for r in remaining if all(p in placed for p in r.premises)]
        if not ready:  # pragma: no cover - shapes are validated acyclic
            raise ValueError("shape {} is not well founded".format(shape.name))
        ready.sort(key=lambda r: r.conclusion)
        ordered.extend(ready)
        placed.update(r.conclusion for r in ready)
        remaining = [r for r in remaining if r not in ready]

    for leaf in shape.leaves:
        owner["f_{}".format(leaf)] = rng.choice(agents)

    def owner_of_atom(name: str) -> Optional[AgentId]:
        if name in producer_of:
            return owner.get(producer_of[name])
        return owner.get("f_{}".format(name))

    for r in ordered:
        rid = "r_{}".format(r.conclusion)
        if rid in spec.owner_override:
            owner[rid] = spec.owner_override[rid]
            continue
        premise_owners = {owner_of_atom(p) for p in r.premises}
        premise_owners.discard(None)
        if rng.random() < spec.crossing_fraction:
            candidates = [a for a in agents if a not in premise_owners] or list(agents)
        else:
            candidates = sorted(premise_owners) or list(agents)
        owner[rid] = rng.choice(candidates)

    owner.update(spec.owner_override)

    # Distractor items get owners too, so every ownable source is covered.
    for f in theory.facts:
        owner.setdefault(f.fact_id, rng.choice(agents))
    for r in theory.rules:
        owner.setdefault(r.rule_id, rng.choice(agents))

    crossing = 0
    total = 0
    for r in shape.rules:
        consumer = owner["r_{}".format(r.conclusion)]
        for p in r.premises:
            total += 1
            if owner_of_atom(p) != consumer:
                crossing += 1
    realised = (crossing / total) if total else 0.0

    answering = spec.answering_agent or owner["r_{}".format(shape.goal)]
    return Ownership(agents=agents, owner=owner, answering_agent=answering), realised


def generate(spec: GeneratorSpec, seed: int = 0,
             instance_id: Optional[str] = None) -> Tuple[Instance, GenerationReport]:
    """Realise, partition, compile, re-derive, and check."""
    rng = random.Random(seed)
    shape = spec.shape
    theory = realise(shape, spec.individual)
    if spec.distractor_facts or spec.distractor_rules:
        theory = add_distractors(theory, shape, rng, spec.distractor_facts,
                                 spec.distractor_rules, spec.individual)
    ownership_rng = (random.Random(spec.ownership_seed)
                     if spec.ownership_seed is not None else rng)
    ownership, realised = assign_ownership(shape, spec, ownership_rng, theory)

    normal = HORN.compile(theory)
    query = _atom_for(shape.goal, spec.individual)
    iid = instance_id or "{}-s{}".format(shape.name, seed)
    instance = Instance(normal, ownership, query, protocol=spec.protocol,
                        instance_id=iid, source=theory,
                        metadata={"shape": shape.name, "seed": seed,
                                  "ownership_seed": spec.ownership_seed,
                                  "requested_crossing": spec.crossing_fraction,
                                  "realised_crossing": realised})

    proofs = instance.proofs()
    family = instance.requirements()
    upr = instance.unique_producer_report()
    acyclic = (family.requirements[0].agent_graph_is_acyclic(ownership.agents)
               if family.requirements else True)

    failures: List[str] = []
    if not proofs.provable:
        failures.append("query {} is not derivable from the realised theory".format(query))
    if spec.require_unique_proof and len(proofs) != 1:
        failures.append(
            "requested a unique proof but the realised theory has {}; a "
            "distractor or a shared atom created an alternative".format(len(proofs)))
    if not upr.holds:
        failures.append("unique-producer condition fails: " + upr.explain())
    if spec.require_acyclic_agent_graph and not acyclic:
        failures.append(
            "agent projection contains a cycle; ownership put one agent at "
            "several proof stages")

    report = GenerationReport(
        instance_id=iid,
        shape=shape.name,
        requested_crossing=spec.crossing_fraction,
        realised_crossing=realised,
        minimal_proofs=len(proofs),
        unique_producer=upr.holds,
        acyclic_agent_graph=acyclic,
        min_messages=family.min_messages,
        audit=audit_instance(instance),
        failures=tuple(failures),
    )
    return instance, report
