"""Hand-built EL families whose proofs need genuinely distributed DL reasoning.

The shape generator realises proof skeletons with conjunctions of concept
names. These families instead put the parts of one existential restriction in
different hands: a role assertion is derived through a role inclusion by one
agent, the filler's concept by another, and the restriction ``exists r.C`` is
owned by a third. The binary role assertion itself must travel.

Every family has choice slots, so the relevant evidence (which role, which
finding, which sanction list) changes across Omega and fires different TBox
skills, plus optional distractors (extra role edges to individuals that
satisfy nothing, dormant concepts). certify() remains the label authority;
the docstrings state the intended channels only as a reading aid.

Names are readable on purpose: these are the realistic-domain condition. The
flavor layer renames them for abstract and counterfactual conditions.
"""
from __future__ import annotations

from typing import Callable, Dict

from ..core.terms import atom
from ..logics.el import And, Exists, Name, Subsumption
from ..logics.operational_el import RoleInclusion, TeamSpec
from .families import FamilySpec


def _gci(sid: str, lhs, rhs: str) -> Subsumption:
    return Subsumption(sid, lhs, Name(rhs))


def recall() -> FamilySpec:
    """Product recall. Intended channels: Registry -> Analyst, Lab -> Analyst,
    Analyst -> Compliance.

    Analyst owns ``exists hasPart.Defective <= AtRisk`` but holds neither the
    part relation (Registry derives ``hasPart`` by role inclusion) nor the
    defect (Lab classifies the finding).
    """
    tbox = (RoleInclusion('ri_direct', 'hasDirectPart', 'hasPart'),
            RoleInclusion('ri_component', 'hasComponent', 'hasPart'),
            _gci('lab_crack', Name('Cracked'), 'Defective'),
            _gci('lab_corrosion', Name('Corroded'), 'Defective'),
            _gci('lab_fatigue', Name('FatigueFailure'), 'Defective'),
            _gci('analyst_risk', Exists('hasPart', Name('Defective')), 'AtRisk'),
            _gci('compliance_export', Name('Exported'), 'Shipped'),
            _gci('compliance_recall', And((Name('AtRisk'), Name('Shipped'))), 'Recall'),
            _gci('lab_finish', Name('Polished'), 'Inspected'))
    owners = {'ri_direct': 'Registry', 'ri_component': 'Registry', 'lab_crack': 'Lab',
              'lab_corrosion': 'Lab', 'lab_fatigue': 'Lab', 'analyst_risk': 'Analyst',
              'compliance_export': 'Compliance', 'compliance_recall': 'Compliance',
              'lab_finish': 'Lab'}
    placement = {'hasDirectPart': 'Registry', 'hasComponent': 'Registry', 'Cracked': 'Lab',
                 'Corroded': 'Lab', 'FatigueFailure': 'Lab', 'Polished': 'Lab',
                 'Shipped': 'Compliance', 'Exported': 'Compliance', 'Audited': 'Compliance'}
    team = TeamSpec(('Analyst', 'Compliance', 'Lab', 'Registry'), tbox, owners, placement)
    choices = (
        ((atom('hasDirectPart', 'unit', 'valve'),), (atom('hasComponent', 'unit', 'valve'),)),
        ((atom('Cracked', 'valve'),), (atom('Corroded', 'valve'),), (atom('FatigueFailure', 'valve'),)),
        ((atom('Shipped', 'unit'),), (atom('Exported', 'unit'),)),
    )
    optional = (atom('hasDirectPart', 'unit', 'seal'), atom('Polished', 'seal'),
                atom('Polished', 'valve'), atom('Audited', 'unit'))
    return FamilySpec(team, (), optional, atom('Recall', 'unit'), 'Compliance', 'el-recall', choices)


def pneumonia() -> FamilySpec:
    """Diagnosis. Intended channels: Lab -> Physician, Imaging -> Radiology,
    Radiology -> Physician.

    Radiology owns ``exists hasFinding.Opacity <= PneumoniaSign`` and the
    role inclusion, but the finding's type is established by Imaging.
    """
    tbox = (RoleInclusion('ri_imaging', 'hasImagingFinding', 'hasFinding'),
            _gci('rad_sign', Exists('hasFinding', Name('Opacity')), 'PneumoniaSign'),
            _gci('img_shadow', Name('Shadow'), 'Opacity'),
            _gci('img_patchy', Name('PatchyInfiltrate'), 'Opacity'),
            _gci('lab_crp', Name('HighCRP'), 'Inflamed'),
            _gci('lab_wbc', Name('HighWBC'), 'Inflamed'),
            _gci('phys_dx', And((Name('Inflamed'), Name('PneumoniaSign'))), 'Pneumonia'),
            _gci('triage_smoker', Name('Smoker'), 'RiskFactor'))
    owners = {'ri_imaging': 'Radiology', 'rad_sign': 'Radiology', 'img_shadow': 'Imaging',
              'img_patchy': 'Imaging', 'lab_crp': 'Lab', 'lab_wbc': 'Lab',
              'phys_dx': 'Physician', 'triage_smoker': 'Physician'}
    placement = {'hasImagingFinding': 'Radiology', 'hasFinding': 'Radiology',
                 'Shadow': 'Imaging', 'PatchyInfiltrate': 'Imaging', 'Calcified': 'Imaging',
                 'HighCRP': 'Lab', 'HighWBC': 'Lab', 'Smoker': 'Physician'}
    team = TeamSpec(('Imaging', 'Lab', 'Physician', 'Radiology'), tbox, owners, placement)
    choices = (
        ((atom('hasImagingFinding', 'patient', 'lesion'),), (atom('hasFinding', 'patient', 'lesion'),)),
        ((atom('Shadow', 'lesion'),), (atom('PatchyInfiltrate', 'lesion'),)),
        ((atom('HighCRP', 'patient'),), (atom('HighWBC', 'patient'),)),
    )
    optional = (atom('hasFinding', 'patient', 'nodule'), atom('Calcified', 'nodule'),
                atom('Smoker', 'patient'))
    return FamilySpec(team, (), optional, atom('Pneumonia', 'patient'), 'Physician',
                      'el-pneumonia', choices)


def sanctions() -> FamilySpec:
    """Nested existential across three holders. Intended channels:
    Registry -> Risk, Banking -> Risk, KYC -> Risk, Risk -> Officer.

    Risk owns ``exists relatedTo.(exists holdsAccountAt.Sanctioned) <= Flagged``;
    each of the two role edges and the filler concept comes from another agent.
    """
    tbox = (RoleInclusion('ri_owned', 'ownedBy', 'relatedTo'),
            RoleInclusion('ri_controlled', 'controlledBy', 'relatedTo'),
            RoleInclusion('ri_banks', 'banksWith', 'holdsAccountAt'),
            _gci('kyc_list', Name('OnSanctionsList'), 'Sanctioned'),
            _gci('kyc_frozen', Name('AssetsFrozen'), 'Sanctioned'),
            _gci('risk_flag', Exists('relatedTo', Exists('holdsAccountAt', Name('Sanctioned'))),
                 'Flagged'),
            _gci('officer_reject', And((Name('Flagged'), Name('Applicant'))), 'Reject'))
    owners = {'ri_owned': 'Registry', 'ri_controlled': 'Registry', 'ri_banks': 'Banking',
              'kyc_list': 'KYC', 'kyc_frozen': 'KYC', 'risk_flag': 'Risk',
              'officer_reject': 'Officer'}
    placement = {'ownedBy': 'Registry', 'controlledBy': 'Registry', 'banksWith': 'Banking',
                 'OnSanctionsList': 'KYC', 'AssetsFrozen': 'KYC', 'Applicant': 'Officer',
                 'Licensed': 'KYC'}
    team = TeamSpec(('Banking', 'KYC', 'Officer', 'Registry', 'Risk'), tbox, owners, placement)
    choices = (
        ((atom('ownedBy', 'firm', 'holder'),), (atom('controlledBy', 'firm', 'holder'),)),
        ((atom('OnSanctionsList', 'bank'),), (atom('AssetsFrozen', 'bank'),)),
    )
    optional = (atom('banksWith', 'holder', 'cleanbank'), atom('Licensed', 'cleanbank'),
                atom('controlledBy', 'firm', 'nominee'))
    return FamilySpec(team, (atom('banksWith', 'holder', 'bank'), atom('Applicant', 'firm')),
                      optional, atom('Reject', 'firm'), 'Officer', 'el-sanctions', choices)


EL_CATALOGUE: Dict[str, Callable[[], FamilySpec]] = {
    'el-recall': recall,
    'el-pneumonia': pneumonia,
    'el-sanctions': sanctions,
}


def opaque(spec: FamilySpec, seed: int = 0) -> FamilySpec:
    """The same family with every predicate, agent and axiom id renamed opaquely.

    The logic, ownership, placement and admissible ABoxes are unchanged, so the
    certified topology is identical up to agent renaming; only the meaning a
    reader could infer from names is removed.
    """
    import hashlib
    from dataclasses import replace as _replace
    from ..core.terms import Atom
    tag = lambda kind, name: '{}_{}'.format(kind, hashlib.sha256(f'{seed}:{name}'.encode()).hexdigest()[:8])
    pred = lambda name: tag('p', name)

    def concept(c):
        if isinstance(c, Name):
            return Name(pred(c.name))
        if isinstance(c, And):
            return And(tuple(concept(x) for x in c.conjuncts))
        if isinstance(c, Exists):
            return Exists(pred(c.role), concept(c.filler))
        raise ValueError('unsupported concept')

    agents = {a: tag('agent', a) for a in spec.team.agents}
    axioms = {s.axiom_id: tag('ax', s.axiom_id) for s in spec.team.tbox}
    tbox = tuple(RoleInclusion(axioms[s.axiom_id], pred(s.sub), pred(s.sup)) if isinstance(s, RoleInclusion)
                 else Subsumption(axioms[s.axiom_id], concept(s.lhs), concept(s.rhs)) for s in spec.team.tbox)
    team = TeamSpec(tuple(sorted(agents.values())), tbox,
                    {axioms[k]: agents[v] for k, v in spec.team.owner_t.items()},
                    {pred(k): agents[v] for k, v in spec.team.placement.items()})
    rn = lambda a: atom(pred(a.predicate), *(t.name for t in a.terms))
    return FamilySpec(team, tuple(map(rn, spec.required)), tuple(map(rn, spec.optional)), rn(spec.query),
                      agents[spec.answering_agent], spec.name + '-opaque',
                      tuple(tuple(tuple(map(rn, option)) for option in slot) for slot in spec.choices))
