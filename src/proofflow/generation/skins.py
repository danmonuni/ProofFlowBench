"""Domain skins: meaningful names for generated families, chosen by structure.

A generated family is named by hashes (``c_3fa2...``, ``agent_...``), so the
``symbolic`` and ``discursive`` presentations of it carry no meaning, and only
the three hand-written EL families could test whether meaning helps or
misleads. A skin is the inverse of :func:`~proofflow.generation.el_catalogue.opaque`:
a bijective renaming of predicates, agents and individuals into one domain's
vocabulary. It changes no axiom, ownership, placement or case space, so the
certificate is the same up to renaming (:func:`check_skin` recertifies to make
sure, and checks that both named presentations still round-trip).

Names are *typed by structural role*, read off the family itself:

* the query concept is a ``goal`` (``RecallCandidate``);
* a concept that is case evidence is an ``evidence`` finding (``HasDamagedSeal``),
  and an optional fact that no proof uses is ``noise`` (also a finding);
* a role is a ``relation`` (``hasSupplier``);
* a derived concept is an ``assessment`` when it is a direct premise of the
  goal and a ``finding`` deeper down (``QualityIssue`` vs ``SupplierRisk``);
* a derived concept no proof can use is a ``note`` (``StorageRemark``).

The names are plausible for the domain, not true of it: the rules a skin
produces are as arbitrary as the generated structure. That is the point of
the condition -- meaning is present and roughly aligned with each fact's
role, so a model can be helped or misled by it -- and it should be reported
as such, next to the opaque presentations of the same families.
"""
from __future__ import annotations

import hashlib
import itertools
import random
from dataclasses import dataclass, field, replace
from typing import Dict, Mapping, Optional, Sequence, Tuple, Union

from ..core.terms import Atom, atom
from ..logics.el import And, Exists, Name, Subsumption
from ..logics.operational_el import RoleInclusion, TeamSpec, patterns
from .families import FamilySpec


@dataclass(frozen=True)
class Domain:
    """One domain's vocabulary, as word lists that combine into names.

    Findings are ``Has`` + adjective + noun, derived concepts are qualifier +
    noun, agents are unit + function; each product is large enough for the
    biggest generated families, and every name verbalises cleanly under the
    discursive presentation (``has damaged seal``, ``is a quality issue``).
    """

    name: str
    description: str
    case: str
    witness: str
    goals: Tuple[str, ...]
    relations: Tuple[str, ...]
    adjectives: Tuple[str, ...]
    nouns: Tuple[str, ...]
    qualifiers: Tuple[str, ...]
    finding_nouns: Tuple[str, ...]
    assessment_nouns: Tuple[str, ...]
    note_nouns: Tuple[str, ...]
    units: Tuple[str, ...]
    functions: Tuple[str, ...]

    def pools(self) -> Dict[str, Tuple[str, ...]]:
        """Every candidate name per structural role, in a fixed order."""
        product = lambda xs, ys, f: tuple(f(x, y) for x, y in itertools.product(xs, ys))
        return {'goal': self.goals,
                'relation': tuple('has' + r for r in self.relations),
                'evidence': product(self.adjectives, self.nouns, lambda a, n: 'Has' + a + n),
                'finding': product(self.qualifiers, self.finding_nouns, str.__add__),
                'assessment': product(self.qualifiers, self.assessment_nouns, str.__add__),
                'note': product(self.qualifiers, self.note_nouns, str.__add__),
                'agent': product(self.units, self.functions, str.__add__)}


DOMAINS: Dict[str, Domain] = {d.name: d for d in (
    Domain('supply', 'quality control of incoming shipments at a manufacturer',
           'shipment', 'party', ('RecallCandidate', 'QuarantineCase', 'ReturnCandidate'),
           ('Supplier', 'Carrier', 'Broker', 'Inspector', 'Warehouse', 'Consignee', 'Subcontractor', 'Lab'),
           ('Damaged', 'Missing', 'Mislabelled', 'Expired', 'Unsealed', 'Contaminated', 'Unsigned', 'Altered'),
           ('Seal', 'Manifest', 'Pallet', 'Certificate', 'Invoice', 'Label', 'Sample', 'Container'),
           ('Quality', 'Customs', 'Supplier', 'Transport', 'Storage', 'Labelling', 'Safety', 'Traceability'),
           ('Issue', 'Anomaly', 'Discrepancy', 'Flag'), ('Risk', 'Concern', 'Exposure', 'Hold'),
           ('Remark', 'Memo'),
           ('Quality', 'Customs', 'Receiving', 'Audit', 'Logistics', 'Procurement', 'Safety', 'Records'),
           ('Lab', 'Desk', 'Office', 'Team', 'Unit', 'Board')),
    Domain('clinic', 'triage of patients arriving at a hospital emergency department',
           'patient', 'contact', ('AdmissionCandidate', 'IsolationCase', 'ReferralCandidate'),
           ('Contact', 'Carer', 'Prescriber', 'Physician', 'Ward', 'Relative', 'Donor', 'Clinic'),
           ('Raised', 'Low', 'Irregular', 'Abnormal', 'Elevated', 'Reduced', 'Positive', 'Unstable'),
           ('Temperature', 'Pulse', 'Saturation', 'Pressure', 'Glucose', 'Marker', 'Culture', 'Scan'),
           ('Cardiac', 'Renal', 'Respiratory', 'Infection', 'Metabolic', 'Neuro', 'Sepsis', 'Trauma'),
           ('Sign', 'Finding', 'Indication', 'Pattern'), ('Risk', 'Concern', 'Suspicion', 'Alert'),
           ('Remark', 'Memo'),
           ('Triage', 'Radiology', 'Pharmacy', 'Cardiology', 'Laboratory', 'Admissions', 'Nursing', 'Records'),
           ('Desk', 'Unit', 'Team', 'Office', 'Service', 'Board')),
    Domain('compliance', 'screening of payments at a bank for financial-crime controls',
           'payment', 'party', ('BlockCandidate', 'ReportCase', 'ReviewCandidate'),
           ('Beneficiary', 'Sender', 'Intermediary', 'Owner', 'Director', 'Correspondent', 'Agent', 'Guarantor'),
           ('Unusual', 'Missing', 'Mismatched', 'Unverified', 'Flagged', 'Split', 'Repeated', 'Offshore'),
           ('Amount', 'Reference', 'Address', 'Identity', 'Account', 'Route', 'Document', 'Purpose'),
           ('Sanctions', 'Fraud', 'Laundering', 'Identity', 'Jurisdiction', 'Ownership', 'Payment', 'Tax'),
           ('Signal', 'Anomaly', 'Discrepancy', 'Hit'), ('Risk', 'Concern', 'Exposure', 'Suspicion'),
           ('Remark', 'Memo'),
           ('Screening', 'Payments', 'Onboarding', 'Fraud', 'Sanctions', 'Audit', 'Treasury', 'Legal'),
           ('Desk', 'Unit', 'Team', 'Office', 'Service', 'Board')),
    Domain('aviation', 'airworthiness checks of aircraft before release to service',
           'aircraft', 'part', ('GroundingCandidate', 'InspectionCase', 'ReleaseHold'),
           ('Component', 'Engine', 'Operator', 'Supplier', 'Inspector', 'Repairer', 'Assembly', 'Lessor'),
           ('Cracked', 'Worn', 'Corroded', 'Overdue', 'Leaking', 'Loose', 'Overheated', 'Undocumented'),
           ('Blade', 'Bearing', 'Seal', 'Panel', 'Valve', 'Sensor', 'Harness', 'Bolt'),
           ('Structural', 'Engine', 'Hydraulic', 'Avionics', 'Fatigue', 'Fuel', 'Electrical', 'Records'),
           ('Defect', 'Anomaly', 'Discrepancy', 'Finding'), ('Risk', 'Concern', 'Exposure', 'Hold'),
           ('Remark', 'Memo'),
           ('Hangar', 'Engine', 'Avionics', 'Planning', 'Quality', 'Stores', 'Records', 'Structures'),
           ('Shop', 'Desk', 'Team', 'Office', 'Unit', 'Board')),
    Domain('security', 'incident response for alerts on a company network',
           'host', 'actor', ('ContainmentCandidate', 'EscalationCase', 'ForensicsCandidate'),
           ('User', 'Process', 'Peer', 'Domain', 'Service', 'Owner', 'Vendor', 'Session'),
           ('Unsigned', 'Unusual', 'Failed', 'Disabled', 'Exposed', 'Outdated', 'Encrypted', 'Hidden'),
           ('Login', 'Binary', 'Certificate', 'Port', 'Patch', 'Token', 'Script', 'Archive'),
           ('Malware', 'Credential', 'Network', 'Privilege', 'Exfiltration', 'Phishing', 'Persistence',
            'Lateral'),
           ('Indicator', 'Anomaly', 'Signal', 'Trace'), ('Risk', 'Concern', 'Exposure', 'Suspicion'),
           ('Remark', 'Memo'),
           ('Network', 'Endpoint', 'Identity', 'Forensics', 'Threat', 'Cloud', 'Helpdesk', 'Compliance'),
           ('Desk', 'Team', 'Unit', 'Office', 'Cell', 'Board')),
)}


# -- structure ------------------------------------------------------------


def structural_roles(spec: FamilySpec) -> Dict[str, str]:
    """Predicate -> structural role, read off the family (see module docstring)."""
    query = spec.query.predicate
    noise = {a.predicate for a in spec.optional}
    case_facts = [*spec.required, *(a for slot in spec.choices for o in slot for a in o)]
    premises_of: Dict[str, set] = {}
    derived = set()
    roles: Dict[str, str] = {}
    for skill in spec.team.tbox:
        before, after = patterns(skill)
        for c in after:
            derived.add(c.predicate)
            premises_of.setdefault(c.predicate, set()).update(p.predicate for p in before)
        for a in (*before, *after):
            if a.arity == 2:
                roles[a.predicate] = 'relation'
    for a in [*case_facts, *spec.optional]:
        if a.arity == 2:
            roles[a.predicate] = 'relation'
    # What the query can depend on: a derived concept outside it is a note.
    useful, frontier = set(), [query]
    while frontier:
        p = frontier.pop()
        if p not in useful:
            useful.add(p)
            frontier.extend(premises_of.get(p, ()))
    direct = premises_of.get(query, set())
    for a in [*case_facts, *spec.optional]:
        if a.arity == 1:
            roles.setdefault(a.predicate, 'evidence' if a.predicate not in noise else 'noise')
    for p in derived:
        if p in roles:
            continue
        if p == query:
            roles[p] = 'goal'
        elif p not in useful:
            roles[p] = 'note'
        else:
            roles[p] = 'assessment' if p in direct else 'finding'
    for p in spec.team.placement:  # placement-only concepts are evidence too
        roles.setdefault(p, 'evidence')
    return roles


# -- the renaming -----------------------------------------------------------


@dataclass(frozen=True)
class SkinnedFamily:
    spec: FamilySpec
    source_fingerprint: str
    domain: str
    seed: int
    predicates: Mapping[str, str]
    agents: Mapping[str, str]
    individuals: Mapping[str, str]
    roles: Mapping[str, str] = field(default_factory=dict)

    def to_document(self) -> dict:
        return {'domain': self.domain, 'seed': self.seed, 'source_fingerprint': self.source_fingerprint,
                'predicates': dict(sorted(self.predicates.items())), 'agents': dict(sorted(self.agents.items())),
                'individuals': dict(sorted(self.individuals.items())), 'roles': dict(sorted(self.roles.items())),
                'specification': self.spec.to_document()}


def _allocate(pool: Sequence[str], count: int, rng: random.Random, taken: set, what: str) -> list:
    free = [n for n in pool if n not in taken and n.lower() not in {t.lower() for t in taken}]
    if len(free) < count:
        raise ValueError('domain has {} free {} names, the family needs {}'.format(len(free), what, count))
    picked = rng.sample(free, count)
    taken.update(picked)
    return picked


def _agent_names(dom: Domain, count: int, rng: random.Random, taken: set) -> list:
    """Unit + function names, with distinct units while there are enough."""
    units, functions = list(dom.units), list(dom.functions)
    rng.shuffle(units)
    rng.shuffle(functions)
    # i -> (unit i mod U, function (i div U + i mod U) mod F) is injective on 0..U*F-1.
    order = [units[i % len(units)] + functions[(i // len(units) + i % len(units)) % len(functions)]
             for i in range(len(units) * len(functions))]
    free = [n for n in order if n not in taken]
    if len(free) < count:
        raise ValueError('domain has {} free agent names, the family needs {}'.format(len(free), count))
    taken.update(free[:count])
    return free[:count]


def pick_domain(spec: FamilySpec, seed: int = 0) -> str:
    """A domain chosen by the family fingerprint, so a dataset spreads over all."""
    names = sorted(DOMAINS)
    h = int(hashlib.sha256('{}:{}'.format(seed, spec.fingerprint).encode()).hexdigest()[:8], 16)
    return names[h % len(names)]


def skin(spec: FamilySpec, domain: Union[str, Domain, None] = None, seed: int = 0) -> SkinnedFamily:
    """Rename a family into one domain's vocabulary (bijective, seeded)."""
    if domain is None:
        domain = pick_domain(spec, seed)
    dom = DOMAINS[domain] if isinstance(domain, str) else domain
    rng = random.Random('{}:{}:{}'.format(seed, dom.name, spec.fingerprint))
    pools = dom.pools()
    roles = structural_roles(spec)
    by_role: Dict[str, list] = {}
    for p, role in sorted(roles.items()):
        by_role.setdefault(role, []).append(p)
    # Noise findings share the evidence pool: in the domain they are ordinary observations.
    pool_of = {'goal': 'goal', 'relation': 'relation', 'evidence': 'evidence', 'noise': 'evidence',
               'finding': 'finding', 'assessment': 'assessment', 'note': 'note'}
    taken: set = set()
    predicates: Dict[str, str] = {}
    for role in ('goal', 'relation', 'evidence', 'noise', 'assessment', 'finding', 'note'):
        names = by_role.get(role, [])
        for p, new in zip(names, _allocate(pools[pool_of[role]], len(names), rng, taken, role)):
            predicates[p] = new
    agents = dict(zip(spec.team.agents, _agent_names(dom, len(spec.team.agents), rng, taken)))
    witnesses = sorted(x for x in spec.domain if x != 'case')
    individuals = {'case': dom.case} if 'case' in spec.domain else {}
    letters = 'ABCDEFG'
    individuals.update({w: '{}{}'.format(dom.witness, letters[i]) for i, w in enumerate(witnesses)})
    if len(individuals) != len(spec.domain):
        raise ValueError('skins rename the generated individuals case and w0..w6 only')
    return SkinnedFamily(rename_family(spec, predicates, agents, individuals, spec.name + '-' + dom.name),
                         spec.fingerprint, dom.name, seed, predicates, agents, individuals, roles)


def rename_family(spec: FamilySpec, predicates: Mapping[str, str], agents: Mapping[str, str],
                  individuals: Mapping[str, str], name: Optional[str] = None) -> FamilySpec:
    """The same family under bijective predicate, agent and individual renamings."""
    for table in (predicates, agents, individuals):
        if len(set(table.values())) != len(table):
            raise ValueError('a skin must be injective')
    pred = lambda p: predicates.get(p, p)

    def concept(c):
        if isinstance(c, Name):
            return Name(pred(c.name))
        if isinstance(c, And):
            return And(tuple(concept(x) for x in c.conjuncts))
        if isinstance(c, Exists):
            return Exists(pred(c.role), concept(c.filler))
        raise ValueError('unsupported concept')

    tbox = tuple(RoleInclusion(s.axiom_id, pred(s.sub), pred(s.sup)) if isinstance(s, RoleInclusion)
                 else Subsumption(s.axiom_id, concept(s.lhs), concept(s.rhs)) for s in spec.team.tbox)
    team = TeamSpec(tuple(sorted(agents[a] for a in spec.team.agents)), tbox,
                    {k: agents[v] for k, v in spec.team.owner_t.items()},
                    {pred(k): agents[v] for k, v in spec.team.placement.items()})
    rn = lambda a: atom(pred(a.predicate), *(individuals.get(t.name, t.name) for t in a.terms))
    return FamilySpec(team, tuple(map(rn, spec.required)), tuple(map(rn, spec.optional)), rn(spec.query),
                      agents[spec.answering_agent], name or spec.name,
                      tuple(tuple(tuple(map(rn, o)) for o in slot) for slot in spec.choices))


def renamed_mask(spec: FamilySpec, renamed: FamilySpec, mask: int, predicates: Mapping[str, str],
                 individuals: Mapping[str, str]) -> int:
    """The mask of ``renamed`` that denotes the same case as ``mask`` of ``spec``.

    A spec keeps its optional facts sorted by name, so renaming reorders the
    bits of a mask: the same number would select other optional facts. The
    case is carried over by its facts instead."""
    rn = lambda a: atom(predicates.get(a.predicate, a.predicate),
                        *(individuals.get(t.name, t.name) for t in a.terms))
    abox = {rn(a) for a in spec.episode(mask).abox}
    subset = sum(1 << i for i, a in enumerate(renamed.optional) if a in abox)
    picks = [next(i for i, option in enumerate(slot) if set(option) <= abox) for slot in renamed.choices]
    out = renamed.encode(subset, picks)
    if set(renamed.episode(out).abox) != abox:
        raise ValueError('the renamed case is not a case of the renamed family')
    return out


def check_skin(skinned: SkinnedFamily, source_certificate=None, episodes: int = 4) -> None:
    """Raise unless the skin preserved the family and both named presentations work.

    Recertifies the skinned family and compares E* with the source's under
    the agent renaming; builds the designer text under every presentation
    (the discursive lexicon refuses colliding verbalisations); and checks the
    exact render/parse round trip of the ``symbolic`` and ``discursive``
    flavors on a few compiled episodes.
    """
    from ..flavor.flavor import flavor_by_name
    from ..flavor.presentation import PRESENTATIONS, case_space, team_text
    from .families import certify
    family = certify(skinned.spec, allow_revisits=True)
    if source_certificate is not None:
        expected = {(skinned.agents[i], skinned.agents[j]) for i, j in source_certificate.channels}
        if (set(family.certificate.channels) != expected
                or family.certificate.single_pass != source_certificate.single_pass):
            raise ValueError('skin changed the certified channel set')
    for presentation in PRESENTATIONS:
        team_text(skinned.spec.team, skinned.spec, presentation)
        case_space(skinned.spec, presentation)
    for episode in family.episodes(seed=0, count=min(episodes, skinned.spec.size)):
        theory = family.compile(episode).source
        for name in ('symbolic', 'discursive'):
            flavor_by_name(theory, name)
