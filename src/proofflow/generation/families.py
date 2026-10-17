"""Invariant TBox/ABox families with exhaustive, never sampled, certification.

Omega consists of a mandatory ABox, exactly one evidence bundle from each
choice slot, and every subset of a finite optional ABox. All are checked.
Choice slots vary *relevant* evidence: different bundles fire different
skills and yield different proofs, yet certification still demands one
invariant channel set. Bijective individual renamings preserve the certificate
because the supported TBox language contains neither constants nor equality.
The distribution is uniform over subsets; renaming is presentation only.
"""
from __future__ import annotations

import itertools
import random
from dataclasses import dataclass, replace
from typing import Any, FrozenSet, Mapping, Sequence, Tuple

from ..core.instance import Instance
from ..core.normal import CompilationError
from ..core.terms import Atom, atom
from ..logics.el import And, Exists, Name, Subsumption
from ..logics.operational_el import (RoleInclusion, TeamSpec, atom_document, compile_episode,
                                    digest, name_ok, read_atom)
from ..runtime.agents import OraclePolicy
from ..runtime.engine import RunConfig, run, symbolic_agents
from ..topology.audit import (audit_channel_necessity, audit_irrelevant_channels,
                              audit_sufficiency, audit_transmission_necessity)
from ..topology.reachability import Channel
from .shapes import ProofShape, RelationalShape

VERSION = 'invariant-family-v1'
CHOICE_VERSION = 'invariant-family-v2'  # v1 plus choice slots


class FamilyViolation(ValueError):
    """The construction contract failed; relabelling the episode is forbidden."""


def renamed(a: Atom, names: Mapping[str, str]) -> Atom:
    return atom(a.predicate, *(names[t.name] for t in a.terms))


def semantic_key(abox: Sequence[Atom], query: Atom, domain: Sequence[str]) -> str:
    """Canonical modulo individual renaming, including symmetric individuals."""
    domain = tuple(sorted(domain))
    if len(domain) > 7:
        raise ValueError('exact semantic canonicalisation supports at most 7 individuals')
    best = None
    for order in itertools.permutations(domain):
        ids = {name: str(i) for i, name in enumerate(order)}
        key = (tuple(sorted((a.predicate, tuple(ids[t.name] for t in a.terms)) for a in abox)),
               query.predicate, tuple(ids[t.name] for t in query.terms), len(domain))
        if best is None or key < best:
            best = key
    return digest(best)


@dataclass(frozen=True)
class FamilySpec:
    team: TeamSpec
    required: Tuple[Atom, ...]
    optional: Tuple[Atom, ...]
    query: Atom
    answering_agent: str
    name: str = 'family'
    choices: Tuple[Tuple[Tuple[Atom, ...], ...], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, 'required', tuple(sorted(self.required, key=str)))
        object.__setattr__(self, 'optional', tuple(sorted(self.optional, key=str)))
        object.__setattr__(self, 'choices', tuple(
            tuple(tuple(sorted(option, key=str)) for option in slot) for slot in self.choices))
        for slot in self.choices:
            if len(slot) < 2 or any(not option for option in slot):
                raise ValueError('a choice slot needs at least two non-empty bundles')
        facts = self.required + self.optional + tuple(
            a for slot in self.choices for option in slot for a in option)
        if len(facts) != len(set(facts)):
            raise ValueError('required, optional and choice assertions must be distinct and disjoint')
        if self.answering_agent not in self.team.agents:
            raise ValueError('unknown answering agent')
        if len(self.optional) > 12:
            raise ValueError('at most 12 optional assertions; universal certification is bounded')
        if self.size > 1 << 14:
            raise ValueError('at most 16384 admissible ABoxes; universal certification is bounded')
        if not self.query.is_ground or self.query.arity != 1:
            raise ValueError('query must be a ground concept assertion')
        for a in (*facts, self.query):
            if not a.is_ground or a.arity not in (1, 2):
                raise ValueError('ABox must contain ground concept/role assertions')
            for t in a.terms:
                name_ok(t.name)
        if len(self.domain) > 7:
            raise ValueError('at most 7 individuals for exact renaming-invariant split keys')
        if any(a.predicate not in self.team.placement for a in facts):
            raise ValueError('every ABox predicate needs a fixed placement')

    @property
    def domain(self) -> Tuple[str, ...]:
        choice_atoms = (a for slot in self.choices for option in slot for a in option)
        return tuple(sorted({t.name for a in (*self.required, *self.optional, *choice_atoms,
                                              self.query) for t in a.terms}))

    @property
    def size(self) -> int:
        size = 1 << len(self.optional)
        for slot in self.choices:
            size *= len(slot)
        return size

    def to_document(self) -> dict:
        d = {'version': VERSION, 'name': self.name, 'team': self.team.to_document(),
             'required': [atom_document(a) for a in self.required],
             'optional': [atom_document(a) for a in self.optional],
             'query': atom_document(self.query), 'answering_agent': self.answering_agent,
             'distribution': 'uniform-subsets', 'renaming': 'bijective-individuals'}
        if self.choices:
            # Kept out of v1 documents so their fingerprints stay unchanged.
            d.update(version=CHOICE_VERSION, distribution='uniform-choices-times-subsets',
                     choices=[[[atom_document(a) for a in option] for option in slot]
                              for slot in self.choices])
        return d

    @classmethod
    def from_document(cls, d: Mapping[str, Any]) -> 'FamilySpec':
        contract = {VERSION: 'uniform-subsets', CHOICE_VERSION: 'uniform-choices-times-subsets'}
        if (contract.get(d['version']) != d['distribution']
                or d['renaming'] != 'bijective-individuals'):
            raise ValueError('unsupported family contract')
        choices = tuple(tuple(tuple(map(read_atom, option)) for option in slot)
                        for slot in d.get('choices', ()))
        if (d['version'] == CHOICE_VERSION) != bool(choices):
            raise ValueError('choice slots and family version disagree')
        return cls(TeamSpec.from_document(d['team']), tuple(map(read_atom, d['required'])),
                   tuple(map(read_atom, d['optional'])), read_atom(d['query']),
                   d['answering_agent'], d['name'], choices)

    def decode(self, mask: int) -> Tuple[int, Tuple[int, ...]]:
        """Episode index -> (optional-subset bits, chosen bundle per slot)."""
        subset, rest = mask % (1 << len(self.optional)), mask >> len(self.optional)
        picks = []
        for slot in self.choices:
            rest, pick = divmod(rest, len(slot))
            picks.append(pick)
        return subset, tuple(picks)

    def encode(self, subset: int, picks: Sequence[int]) -> int:
        rest = 0
        for slot, pick in reversed(tuple(zip(self.choices, picks))):
            rest = rest * len(slot) + pick
        return (rest << len(self.optional)) | subset

    @property
    def fingerprint(self) -> str:
        d = self.to_document()
        d.pop('name')  # Cosmetic family names cannot circumvent split grouping.
        return digest(d)

    def episode(self, mask: int, names: Mapping[str, str] | None = None,
                presentation: str = 'symbolic') -> 'Episode':
        if isinstance(mask, bool) or not isinstance(mask, int) or not 0 <= mask < self.size:
            raise FamilyViolation('episode mask is outside Omega')
        bindings = dict(names) if names is not None else {x: x for x in self.domain}
        if set(bindings) != set(self.domain) or len(set(bindings.values())) != len(bindings):
            raise FamilyViolation('individual renaming must be a total bijection')
        for name in bindings.values():
            name_ok(name)
        subset, picks = self.decode(mask)
        facts = (self.required
                 + tuple(a for slot, pick in zip(self.choices, picks) for a in slot[pick])
                 + tuple(a for i, a in enumerate(self.optional) if subset & (1 << i)))
        return Episode(self.fingerprint, tuple(sorted((renamed(a, bindings) for a in facts), key=str)),
                       renamed(self.query, bindings), self.answering_agent,
                       tuple(sorted(bindings.items())), presentation)

    def validate_episode(self, episode: 'Episode') -> int:
        if episode.family_id != self.fingerprint or episode.answering_agent != self.answering_agent:
            raise FamilyViolation('episode belongs to a different family or answering policy')
        bindings = dict(episode.bindings)
        if (len(bindings) != len(episode.bindings) or set(bindings) != set(self.domain)
                or len(set(bindings.values())) != len(bindings)):
            raise FamilyViolation('invalid episode grounding bindings')
        inverse = {v: k for k, v in bindings.items()}
        try:
            abox = tuple(renamed(a, inverse) for a in episode.abox)
            query = renamed(episode.query, inverse)
        except KeyError as exc:
            raise FamilyViolation('assertion uses an undeclared individual') from exc
        if len(set(abox)) != len(abox) or query != self.query:
            raise FamilyViolation('duplicate facts or changed task')
        supplied = set(abox)
        picks = []
        for slot in self.choices:
            present = [i for i, option in enumerate(slot) if supplied & set(option)]
            if len(present) != 1 or not set(slot[present[0]]) <= supplied:
                raise FamilyViolation('each choice slot needs exactly one complete bundle; do not relabel')
            picks.append(present[0])
        chosen = {a for slot, pick in zip(self.choices, picks) for a in slot[pick]}
        if (not set(self.required) <= supplied
                or not supplied <= set(self.required + self.optional) | chosen):
            raise FamilyViolation('missing required fact or assertion outside Omega; do not relabel')
        mask = self.encode(sum(1 << i for i, a in enumerate(self.optional) if a in supplied), picks)
        expected = self.episode(mask, bindings, episode.presentation)
        if expected != replace(episode, abox=tuple(sorted(episode.abox, key=str))):
            raise FamilyViolation('episode does not satisfy the family contract')
        return mask


@dataclass(frozen=True)
class Episode:
    family_id: str
    abox: Tuple[Atom, ...]
    query: Atom
    answering_agent: str
    bindings: Tuple[Tuple[str, str], ...]
    presentation: str = 'symbolic'

    def __post_init__(self) -> None:
        object.__setattr__(self, 'abox', tuple(self.abox))
        object.__setattr__(self, 'bindings', tuple(tuple(p) for p in self.bindings))

    @property
    def semantic_id(self) -> str:
        return digest([self.family_id, semantic_key(self.abox, self.query,
                                                    [v for _, v in self.bindings])])

    @property
    def episode_id(self) -> str:
        return digest(self.to_document())[:24]

    def to_document(self) -> dict:
        return {'family_id': self.family_id, 'abox': [atom_document(a) for a in self.abox],
                'query': atom_document(self.query), 'answering_agent': self.answering_agent,
                'bindings': [list(p) for p in self.bindings], 'presentation': self.presentation}

    @classmethod
    def from_document(cls, d: Mapping[str, Any]) -> 'Episode':
        return cls(d['family_id'], tuple(map(read_atom, d['abox'])), read_atom(d['query']),
                   d['answering_agent'], tuple(tuple(p) for p in d['bindings']), d['presentation'])


@dataclass(frozen=True)
class InvarianceCertificate:
    family_id: str
    channels: FrozenSet[Channel]
    episodes_checked: int
    min_messages: int
    max_messages: int
    scope: str = 'exhaustive-optional-subsets-plus-bijective-individual-renaming'
    proof_skill_sets: int = 1
    compiler: str = 'el-forward-v1'
    #: False when E* has a cycle, so some agent must act more than once (tier 3).
    single_pass: bool = True

    def to_document(self) -> dict:
        return {'family_id': self.family_id, 'channels': sorted(map(list, self.channels)),
                'episodes_checked': self.episodes_checked, 'min_messages': self.min_messages,
                'max_messages': self.max_messages, 'scope': self.scope, 'compiler': self.compiler,
                **({'proof_skill_sets': self.proof_skill_sets} if self.proof_skill_sets != 1 else {}),
                **({'single_pass': False} if not self.single_pass else {})}


@dataclass(frozen=True)
class CertifiedFamily:
    spec: FamilySpec
    certificate: InvarianceCertificate

    def compile(self, episode: Episode) -> Instance:
        self.spec.validate_episode(episode)
        instance = _compile(self.spec, episode)
        req = _exact(instance, allow_revisits=not self.certificate.single_pass)
        if self.certificate.family_id != self.spec.fingerprint or req.channels != self.certificate.channels:
            raise FamilyViolation('episode requirements changed; the invariant is mandatory')
        return instance

    def episodes(self, seed: int = 0, count: int | None = None) -> Tuple[Episode, ...]:
        masks = list(range(self.spec.size))
        random.Random(seed).shuffle(masks)
        if count is not None and (count < 1 or count > len(masks)):
            raise ValueError('episode count must be between 1 and the full family size')
        return tuple(self.spec.episode(m) for m in masks[:count])

    def to_document(self) -> dict:
        return {'specification': self.spec.to_document(), 'certificate': self.certificate.to_document()}

    @classmethod
    def from_document(cls, d: Mapping[str, Any], max_episodes: int = 4096) -> 'CertifiedFamily':
        # Certificates in external files are claims: recompute, then compare.
        family = certify(FamilySpec.from_document(d['specification']), max_episodes,
                         allow_revisits=d['certificate'].get('single_pass', True) is False)
        if d['certificate'] != family.certificate.to_document():
            raise FamilyViolation('stored invariance certificate does not match recomputation')
        return family


def _compile(spec: FamilySpec, episode: Episode) -> Instance:
    try:
        return compile_episode(spec.team, episode.abox, episode.query, episode.answering_agent,
                               episode.episode_id, domain=[v for _, v in episode.bindings],
                               metadata={'family_id': spec.fingerprint, 'semantic_id': episode.semantic_id,
                                         'base_theory': episode.semantic_id,
                                         'presentation': episode.presentation})
    except CompilationError as exc:
        raise FamilyViolation('episode violates the exact logical fragment: ' + str(exc)) from exc


def _exact(instance: Instance, allow_revisits: bool = False):
    if not instance.unique_producer_report().holds:
        raise FamilyViolation('query lacks unique producers: ' + instance.unique_producer_report().explain())
    family = instance.requirements()
    if not family.complete or not instance.proofs().complete or len(family.requirements) != 1:
        raise FamilyViolation('a complete unique proof is required')
    req = family.exact()
    if not allow_revisits and not req.agent_graph_is_acyclic(instance.agents):
        raise FamilyViolation('agent projection cycles; do not merge agents or remove edges')
    return req


def check_case(spec: FamilySpec, mask: int, allow_revisits: bool = False):
    """Certify one admissible case on its own: ``(requirements, proof skills, messages)``.

    The per-case part of :func:`certify`: unique producers and one complete
    proof, an acyclic agent projection unless ``allow_revisits``, the four
    reference audits, and an oracle run that attains the transmission bound.
    Raises :class:`FamilyViolation` when any of them fails. Instance datasets
    use it directly, since a single case need not belong to an invariant family.
    """
    instance = _compile(spec, spec.episode(mask))
    req = _exact(instance, allow_revisits)
    # Which TBox axioms the unique proof uses: evidence that the relevant
    # derivation genuinely changes across Omega while the channels do not.
    sources = instance.theory.sources
    used = frozenset(sources[s.source].parent or s.source for s in instance.proofs().proofs[0].steps)
    args = (instance.theory, instance.ownership, instance.query)
    checks = (audit_sufficiency(*args, req),
              audit_channel_necessity(*args, instance.requirements()),
              audit_transmission_necessity(*args, req),
              audit_irrelevant_channels(*args, req))
    if not all(c.passed for c in checks):
        raise FamilyViolation('reference audit failed at subset {}'.format(mask))
    trace = run(instance, symbolic_agents(instance, lambda _: OraclePolicy(req)),
                RunConfig(channels=req.channels,
                          max_rounds=max(1, len(instance.theory.steps) + 2)))
    if not trace.solved or trace.message_count != req.message_count:
        raise FamilyViolation('oracle execution did not attain the transmission bound')
    return req, used, req.message_count


def certify(spec: FamilySpec, max_episodes: int = 4096, allow_revisits: bool = False) -> CertifiedFamily:
    """Exhaust Omega. Refuse an insufficient budget instead of sampling.

    By default E* must be acyclic, so one pass per agent suffices (tier 2).
    With ``allow_revisits`` a cyclic E* is admitted (tier 3); Theorem 1 does
    not need acyclicity, only the generators and the one-pass tier do."""
    if spec.size > max_episodes:
        raise FamilyViolation('universal certification budget is too small; no sampling fallback')
    reference = None
    counts = []
    proofs = set()
    for mask in range(spec.size):
        req, used, messages = check_case(spec, mask, allow_revisits)
        proofs.add(used)
        if reference is not None and req.channels != reference:
            raise FamilyViolation('requirements differ at subset {}; unioning is forbidden'.format(mask))
        reference = req.channels
        counts.append(messages)
    scope = InvarianceCertificate.scope
    if spec.choices:
        scope = 'exhaustive-choice-products-and-optional-subsets-plus-bijective-individual-renaming'
    single = _acyclic(reference or frozenset(), spec.team.agents)
    if not allow_revisits and not single:  # pragma: no cover - _exact already refuses
        raise FamilyViolation('agent projection cycles')
    return CertifiedFamily(spec, InvarianceCertificate(spec.fingerprint, reference or frozenset(),
                                                       spec.size, min(counts), max(counts),
                                                       scope, proof_skill_sets=len(proofs),
                                                       single_pass=single))


def _acyclic(channels, agents) -> bool:
    adjacency = {a: [j for i, j in channels if i == a] for a in agents}
    state = {}

    def visit(a) -> bool:
        state[a] = 1
        for b in adjacency.get(a, ()):
            if state.get(b) == 1 or (state.get(b) is None and not visit(b)):
                return False
        state[a] = 2
        return True
    return all(state.get(a) == 2 or visit(a) for a in agents)


def family_from_shape(shape: ProofShape, seed: int = 0, agents: int | None = None,
                      optional_facts: int = 5, alternatives: int = 0,
                      choice_slots: int = 3, revisit: bool = False,
                      owners: Mapping[str, int] | None = None, spread: bool = False) -> FamilySpec:
    """Monotone owner assignment, fixed TBox, optional disjoint ABox noise.

    With ``alternatives`` k >= 2, up to ``choice_slots`` proof leaves stop being
    case facts. Each becomes a conclusion that a source agent derives from
    exactly one of k evidence bundles; odd-numbered bundles are existential,
    ``rel(case, w), ev(w)`` with skill ``exists rel.ev <= leaf``. The relevant
    ABox and the proof then change across Omega while the channels must not.
    The source agent precedes the leaf's consumer in the owner order, so the
    added edge keeps the agent projection acyclic.

    With ``revisit`` the skills are dealt to fewer agents in round-robin order
    along the proof, so an agent can own steps before and after another agent's
    (a cyclic E*, tier 3); certify such specs with ``allow_revisits=True``.

    With ``owners`` (shape conclusion -> agent index in ``0..agents-1``) the
    assignment is explicit instead: index ``k`` is the ``k``-th agent of the
    seeded order, so the names stay opaque. ``revisit`` is then ignored and
    whether E* is cyclic follows from the map; certify cyclic maps with
    ``allow_revisits=True``.

    Agent and predicate names are opaque permutations, never topological ids.
    With ``spread`` the k bundles of a slot are held by different source
    agents (drawn from the whole team, the consumer included), so which
    channel a case needs depends on which bundle it contains: the
    family is then usually not invariant, and its cases are certified one by
    one (:func:`check_case`). Without it, the random draws are unchanged.

    A :class:`~proofflow.generation.shapes.RelationalShape` adds relations: a
    join rule becomes ``exists rel.P <= C``, the facts below ``P`` are about the
    join's object, and ``rel(case, obj)`` (or ``sub(case, obj)`` with the role
    inclusion ``sub <= rel``) is a required case fact held by an agent that
    neither derives ``P`` nor owns the join, preferably one earlier in the
    owner order. Choice slots are then drawn from the case's own leaves only.
    Other shapes draw exactly as before.

    This constructor is not the label authority: certify() still exhausts Omega.
    """
    shape.validate()
    relational = isinstance(shape, RelationalShape)
    subject = shape.subject() if relational else {}
    joined = {(j.conclusion, j.premise): j for j in shape.joins} if relational else {}
    rel_of = {j.obj: 'rel_' + digest([seed, j.conclusion, j.obj])[:10] for j in joined.values()}
    rng = random.Random(seed)
    n = agents if agents is not None else (max(2, (len(shape.rules) + 1) // 2) if revisit
                                           else max(1, len(shape.rules)))
    if owners is not None:
        conclusions = {r.conclusion for r in shape.rules}
        if set(owners) != conclusions:
            raise ValueError('owners must map every rule conclusion of the shape')
        if any(not isinstance(k, int) or not 0 <= k < n for k in owners.values()):
            raise ValueError('owner indices must lie in 0..agents-1')
    if n < 1 or not 0 <= optional_facts <= 12:
        raise ValueError('positive agent count and 0..12 optional assertions required')
    if alternatives == 1 or alternatives < 0 or not 0 <= choice_slots <= 6:
        raise ValueError('alternatives must be 0 or at least 2; at most 6 choice slots')
    ids = tuple('agent_' + digest([seed, i])[:10] for i in range(n))
    order = list(ids)
    rng.shuffle(order)
    labels = {a: 'c_' + digest([seed, a])[:10] for a in shape.atoms}
    available = set(shape.leaves)
    remaining = list(shape.rules)
    ordered = []
    while remaining:
        ready = sorted((r for r in remaining if set(r.premises) <= available), key=str)
        if not ready:
            raise ValueError('shape is not well founded')
        ordered.extend(ready)
        available.update(r.conclusion for r in ready)
        remaining = [r for r in remaining if r not in ready]
    skill_owner = {}
    tbox = []
    producer = {}
    for i, rule in enumerate(ordered):
        sid = 'skill_' + digest([seed, rule.conclusion])[:12]
        parts = tuple(Exists(rel_of[joined[rule.conclusion, p].obj], Name(labels[p]))
                      if (rule.conclusion, p) in joined else Name(labels[p]) for p in rule.premises)
        tbox.append(Subsumption(sid, parts[0] if len(parts) == 1 else And(parts), Name(labels[rule.conclusion])))
        if owners is not None:
            skill_owner[sid] = order[owners[rule.conclusion]]
        else:
            skill_owner[sid] = order[i % n] if revisit else order[min(n - 1, i * n // max(1, len(ordered)))]
        producer[rule.conclusion] = skill_owner[sid]
    placement = {}
    for leaf in shape.leaves:
        consumers = [producer[r.conclusion] for r in ordered if leaf in r.premises]
        placement[labels[leaf]] = min(consumers, key=order.index) if consumers else order[0]
    choices = []
    choice_leaves = set()
    if alternatives:
        leaves = sorted((l for l in shape.leaves if subject.get(l, 'case') == 'case'), key=str)
        choice_leaves = set(rng.sample(leaves, min(choice_slots, len(leaves))))
    for k, leaf in enumerate(sorted(choice_leaves, key=str)):
        consumer = placement.pop(labels[leaf])
        earlier = order[:order.index(consumer)]
        if spread:
            pool = list(order)
            sources = rng.sample(pool, min(alternatives, len(pool)))
            sources += [rng.choice(pool) for _ in range(alternatives - len(sources))]
        else:
            source = rng.choice(earlier) if earlier else consumer
            sources = [source] * alternatives
        witness = 'w{}'.format(k)
        slot = []
        for j in range(alternatives):
            source = sources[j]
            ev = 'ev_' + digest([seed, leaf, j])[:10]
            sid = 'alt_' + digest([seed, leaf, j])[:10]
            placement[ev] = source
            if j % 2:
                rel = 'rel_' + digest([seed, leaf, j])[:10]
                placement[rel] = source
                tbox.append(Subsumption(sid, Exists(rel, Name(ev)), Name(labels[leaf])))
                slot.append((atom(rel, 'case', witness), atom(ev, witness)))
            else:
                tbox.append(Subsumption(sid, Name(ev), Name(labels[leaf])))
                slot.append((atom(ev, 'case'),))
            skill_owner[sid] = source
        choices.append(tuple(slot))
    optional = []
    for i in range(optional_facts):
        pred = 'noise_' + digest([seed, i])[:10]
        placement[pred] = rng.choice(ids)
        optional.append(atom(pred, 'case'))
        # Fixed dormant capabilities test that agents are not shown an oracle slice.
        sid = 'extra_' + digest([seed, i])[:10]
        tbox.append(Subsumption(sid, Name(pred), Name('result_' + pred)))
        skill_owner[sid] = placement[pred]
    required = tuple(atom(labels[l], subject.get(l, 'case')) for l in shape.leaves if l not in choice_leaves)
    for j in sorted(joined.values(), key=lambda j: j.obj):
        joiner = producer[j.conclusion]
        deriver = producer.get(j.premise, placement.get(labels[j.premise]))
        others = [a for a in order if a not in (joiner, deriver)]
        earlier = [a for a in others if order.index(a) < order.index(joiner)]
        holder = rng.choice(earlier or others or [deriver])
        rel = rel_of[j.obj]
        if j.inclusion:
            sub = 'sub_' + digest([seed, j.conclusion, j.obj])[:10]
            sid = 'role_' + digest([seed, j.conclusion, j.obj])[:10]
            tbox.append(RoleInclusion(sid, sub, rel))
            skill_owner[sid] = holder
            placement[sub] = holder
            required += (atom(sub, 'case', j.obj),)
        else:
            placement[rel] = holder
            required += (atom(rel, 'case', j.obj),)
    return FamilySpec(TeamSpec(tuple(sorted(ids)), tuple(tbox), skill_owner, placement),
                      required, tuple(optional), atom(labels[shape.goal], 'case'),
                      producer.get(shape.goal, placement.get(labels[shape.goal], order[-1])),
                      shape.name, tuple(choices))


def centralised(spec: FamilySpec) -> FamilySpec:
    """The same family with every skill and every ABox assertion held by one agent.

    The control condition for distributed execution: identical TBox, identical
    admissible ABoxes, identical query, but no communication is needed. A team
    that fails distributed but succeeds here fails at coordination, not at the
    reasoning itself. Episodes transfer by mask (``transfer_episode``).
    """
    agent = spec.answering_agent
    team = TeamSpec((agent,), spec.team.tbox, {sid: agent for sid in spec.team.owner_t},
                    {pred: agent for pred in spec.team.placement})
    return replace(spec, team=team, name=spec.name + '-centralised')


def transfer_episode(source: FamilySpec, target: FamilySpec, episode: Episode) -> Episode:
    """The episode of ``target`` with the same ABox choice as ``episode`` in ``source``."""
    if (source.required, source.optional, source.choices, source.query) != \
            (target.required, target.optional, target.choices, target.query):
        raise FamilyViolation('families do not share an admissible ABox space')
    return target.episode(source.validate_episode(episode), dict(episode.bindings), episode.presentation)
