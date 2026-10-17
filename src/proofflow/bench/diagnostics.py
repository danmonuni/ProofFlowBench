"""Where along the certified proof an executed team got, and why it stopped.

The certificate fixes a unique justification and its required transmissions
T*, so a failed run can be localised instead of only scored. Walking the
proof in dependency order, the first step whose conclusion its owner never
held is the first failure, and it has exactly one of two causes:

*   ``inference``: the owner held every premise and did not derive it;
*   ``communication``: a premise produced by another agent never reached it.

This separates reasoning failures from coordination failures, which the
success rate alone conflates.

These are trace-local classifications, not counterfactual attributions, and
``proof_diagnostics`` reads final holdings only: an ``inference`` label does
not establish that the owner was prompted after its last premise arrived.
:func:`timed_proof_diagnostics` adds that check (``no_opportunity``), causes
for communication failures, and the whole frontier of blocked proof
obligations, of which the first failure is one member chosen by the
topological order of independent branches.
"""
from __future__ import annotations

from typing import Mapping

from ..core.instance import Instance

STEP_KINDS = ('role inclusion', 'atomic subsumption', 'conjunction', 'existential')


def step_kind(instance: Instance, step) -> str:
    """The DL construct a ground proof step instantiates."""
    from ..logics.el import And, Exists, Name
    from ..logics.operational_el import RoleInclusion
    root = instance.theory.root_source(step.source)
    axiom = instance.theory.sources[root].payload

    def has_exists(c) -> bool:
        return isinstance(c, Exists) or (isinstance(c, And) and any(has_exists(x) for x in c.conjuncts))
    if isinstance(axiom, RoleInclusion):
        return 'role inclusion'
    lhs = getattr(axiom, 'lhs', None)
    if lhs is None:
        return 'rule'
    if has_exists(lhs):
        return 'existential'
    return 'atomic subsumption' if isinstance(lhs, Name) else 'conjunction'


def proof_diagnostics(instance: Instance, trace: Mapping) -> dict:
    """``trace`` is a serialised trace (``trace_document``) of one run."""
    holdings = {a: set(atoms) for a, atoms in trace['holdings'].items()}
    requirement = instance.requirements().exact()
    proof = instance.proofs().proofs[0]
    steps = proof.topological_order()
    owner = {s.conclusion: instance.ownership.of_step(instance.theory, s) for s in steps}
    achieved = [s for s in steps if str(s.conclusion) in holdings[owner[s.conclusion]]]
    delivered = {(m['sender'], m['recipient'], m['atom']) for m in trace['messages']
                 if m['delivered_round'] is not None and not m['blocked']}
    required = {(t.sender, t.recipient, str(t.atom)) for t in requirement.transmissions}
    first = {'kind': 'none', 'step': None, 'agent': None, 'missing': None}
    for s in steps:
        agent = owner[s.conclusion]
        if str(s.conclusion) in holdings[agent]:
            continue
        missing = sorted(str(p) for p in s.premises if str(p) not in holdings[agent])
        first = {'kind': 'communication' if missing else 'inference',
                 'step': str(s.conclusion), 'agent': agent,
                 'missing': missing[0] if missing else None}
        break
    if first['kind'] == 'none' and not trace['solved']:
        # Every proof step reached its owner, but the query never reached
        # the answering agent: the last hop is a communication failure.
        first = {'kind': 'communication', 'step': str(instance.query),
                 'agent': instance.ownership.answering_agent, 'missing': str(instance.query)}
    # Per DL construct: steps whose owner ended holding every premise
    # (an opportunity) and, of those, steps the owner actually derived.
    by_kind = {}
    for s in steps:
        agent = owner[s.conclusion]
        kind = step_kind(instance, s).replace(' ', '_')
        opportunity = all(str(p) in holdings[agent] for p in s.premises)
        by_kind['opportunities_' + kind] = by_kind.get('opportunities_' + kind, 0) + opportunity
        by_kind['derived_' + kind] = by_kind.get('derived_' + kind, 0) + (
            opportunity and str(s.conclusion) in holdings[agent])
    return {**{f'{prefix}_{k.replace(" ", "_")}': by_kind.get(f'{prefix}_{k.replace(" ", "_")}', 0)
               for k in STEP_KINDS for prefix in ('opportunities', 'derived')},
            'proof_steps': len(steps), 'proof_progress': len(achieved) / len(steps) if steps else 1.0,
            'required_transmissions': len(required),
            'required_delivered': len(required & delivered) / len(required) if required else 1.0,
            'first_failure': first['kind'], 'first_failure_step': first['step'],
            'first_failure_agent': first['agent'], 'first_failure_missing': first['missing']}


def _first_available(trace: Mapping) -> dict:
    """``(agent, atom) -> first round the agent could act on it``.

    Uses the claim time convention of :class:`~proofflow.runtime.trace.Claim`:
    a received claim is recorded with its sending round and is usable one
    round later; an own inference is usable in its own round; initial facts
    from round 1.
    """
    out = {}
    for c in trace['claims']:
        r = c['round'] + 1 if c['kind'] == 'received' else max(c['round'], 1)
        key = (c['agent'], c['atom'])
        out[key] = min(out.get(key, r), r)
    return out


def blocked_obligations(instance: Instance, trace: Mapping) -> list:
    """Every proof obligation the run left blocked, classified from the trace.

    An obligation is an unfinished step of the certified proof all of whose
    premises were produced somewhere (the frontier), or the final delivery of
    the query when every step finished but the run is unsolved. Kinds:

    *   ``inference``: the owner held every premise and had a turn after the
        last one became available, but did not derive the conclusion
        (``cause`` ``rejected`` if it submitted a rejected claim for it,
        else ``omitted``);
    *   ``no_opportunity``: the owner held every premise, but the last one
        became usable only after its final turn (budget or halt cut-off);
    *   ``communication``: a premise produced elsewhere never reached the owner
        (``cause`` ``blocked: <reason>``, e.g. a missing channel, or
        ``not_sent`` when it was available but never sent).
    """
    holdings = {a: set(atoms) for a, atoms in trace['holdings'].items()}
    proof = instance.proofs().proofs[0]
    steps = proof.topological_order()
    theory, ownership = instance.theory, instance.ownership
    owner = {s.conclusion: ownership.of_step(theory, s) for s in steps}
    available = _first_available(trace)
    rounds = trace['rounds']
    rejected = {(r['agent'], r['atom']) for r in trace.get('rejected', ())}

    def supplier(atom):
        return owner[atom] if atom in owner else ownership.of_fact(theory, atom)

    def produced(atom) -> bool:
        return atom not in owner or str(atom) in holdings[owner[atom]]

    def missing_cause(sender, recipient, atom) -> str:
        blocked = [m['blocked'] for m in trace['messages'] if m['blocked']
                   and (m['sender'], m['recipient'], m['atom']) == (sender, recipient, str(atom))]
        return 'blocked: ' + blocked[0] if blocked else 'not_sent'

    out = []
    for s in steps:
        agent = owner[s.conclusion]
        if str(s.conclusion) in holdings[agent] or not all(produced(p) for p in s.premises):
            continue
        missing = sorted((p for p in s.premises if str(p) not in holdings[agent]), key=str)
        if missing:
            out.append({'kind': 'communication', 'step': str(s.conclusion), 'agent': agent,
                        'missing': str(missing[0]), 'missing_all': [str(p) for p in missing],
                        'cause': missing_cause(supplier(missing[0]), agent, missing[0])})
            continue
        ready = max((available.get((agent, str(p)), 1) for p in s.premises), default=1)
        if ready > rounds:
            out.append({'kind': 'no_opportunity', 'step': str(s.conclusion), 'agent': agent,
                        'missing': None, 'missing_all': [], 'cause': 'premise usable from round '
                        '{} after the last round {}'.format(ready, rounds)})
        else:
            out.append({'kind': 'inference', 'step': str(s.conclusion), 'agent': agent,
                        'missing': None, 'missing_all': [],
                        'cause': 'rejected' if (agent, str(s.conclusion)) in rejected else 'omitted'})
    if not out and not trace['solved']:
        answerer, q = ownership.answering_agent, instance.query
        out.append({'kind': 'communication', 'step': str(q), 'agent': answerer,
                    'missing': str(q), 'missing_all': [str(q)],
                    'cause': missing_cause(supplier(q), answerer, q)})
    return out


def timed_proof_diagnostics(instance: Instance, trace: Mapping) -> dict:
    """:func:`proof_diagnostics` plus time-aware fields; the original keys are unchanged.

    ``timed_first_failure`` reclassifies the same first failing step with
    :func:`blocked_obligations` (so ``inference`` may become
    ``no_opportunity``); ``frontier`` lists every blocked obligation.
    """
    base = proof_diagnostics(instance, trace)
    frontier = blocked_obligations(instance, trace)
    first = next((f for f in frontier if f['step'] == base['first_failure_step']
                  and f['agent'] == base['first_failure_agent']), None)
    return {**base, 'timed_first_failure': first['kind'] if first else 'none',
            'timed_first_failure_cause': first['cause'] if first else None,
            'frontier': frontier, 'frontier_size': len(frontier)}
