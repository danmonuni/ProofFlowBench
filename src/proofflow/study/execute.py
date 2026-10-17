"""Execution: LLM teams on a structure, under the scheduled or the rounds protocol.

A record is executed under a presentation by renaming its specification with
the record's stored mapping (:func:`presented`), so the agents' prompts use
exactly the names and phrases the orchestrator read: the abstract, symbolic
and shuffled presentations show the renamed team in rule notation, the
discursive one shows the symbolic team in its English phrases.

Arms (:data:`ARMS`):

``designed``   the orchestrator's design. Acyclic row: one turn per agent in a
               topological order of the designed channels; a design with a
               cycle has no such order and runs under rounds, flagged.
               Cyclic row: the designed turn list, as written.
``certified``  the certified structure: E* in one pass (acyclic row), the
               turns of X* (cyclic row). The reference for ``designed``.
``full``       every channel, rounds protocol (the "everyone talks" baseline).
``single``     one agent holding every skill and every fact, rounds protocol.

The failure of an unsuccessful run is labelled by :func:`diagnose`:
``inference``, ``communication`` or ``turn``.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..bench.diagnostics import _first_available, blocked_obligations, proof_diagnostics
from ..core.instance import Instance
from ..dataset import Record
from ..generation.families import FamilySpec, _compile, centralised
from ..generation.skins import rename_family, renamed_mask
from ..runtime.engine import RunConfig, run, run_turns
from ..serialization.views import trace_document
from .design import Design, Turn, channels_to_turns, schedule_to_turns, shown_agents

ARMS = ('designed', 'certified', 'full', 'single')
#: Rounds protocol limits (full and single arms, and cyclic channel designs).
MAX_ROUNDS = 12
PATIENCE = 2
#: Share of a family's cases used for training, validation and test.
SPLIT = (('train', .6), ('validation', .2), ('test', .2))


@dataclass(frozen=True)
class Presented:
    """A record's specification under one presentation, ready to compile."""

    spec: FamilySpec
    flavor: str                       # 'symbolic' or 'discursive'
    phrases: Optional[Mapping[str, str]]
    agents: Mapping[str, str]         # base agent id -> agent id in ``spec``
    predicates: Mapping[str, str]
    individuals: Mapping[str, str]


def presented(record: Record, presentation: str) -> Presented:
    """Under the narrative, which has no parser, agents execute in the discursive
    presentation: the same names, and English an agent's reply can be read back in."""
    if presentation == 'narrative':
        presentation = 'discursive'
    m = record.raw['presentations']['mapping']
    key = 'symbolic' if presentation == 'discursive' else presentation
    predicates = {p: v[key] for p, v in m['predicates'].items()}
    agents = {a: v[key] for a, v in m['agents'].items()}
    individuals = {x: v[key] for x, v in m['individuals'].items()}
    spec = rename_family(record.spec, predicates, agents, individuals, record.spec.name + '-' + presentation)
    phrases = ({m['predicates'][p]['symbolic']: v['discursive'] for p, v in m['predicates'].items()}
               if presentation == 'discursive' else None)
    return Presented(spec, 'discursive' if presentation == 'discursive' else 'symbolic', phrases, agents,
                     predicates, individuals)


def flavor_of(p: Presented, instance: Instance):
    from ..flavor.flavor import flavor_by_name
    return flavor_by_name(instance.source, p.flavor, phrases=p.phrases)


def compile_case(spec: FamilySpec, mask: int) -> Instance:
    return _compile(spec, spec.episode(mask))


def case_split(record: Record) -> Dict[str, Tuple[int, ...]]:
    """The 60/20/20 split of a family's cases, by ``sha256(record id : mask)``; every
    part non-empty. An instance record has one case, its own, in ``test``."""
    if record.kind == 'instance':
        return {'train': (), 'validation': (), 'test': (record.raw['case']['mask'],)}
    masks = sorted(range(record.spec.size),
                   key=lambda m: hashlib.sha256('{}:{}'.format(record.id, m).encode()).hexdigest())
    n = len(masks)
    sizes = [max(1, round(n * f)) for _, f in SPLIT]
    sizes[0] = n - sizes[1] - sizes[2]
    out, start = {}, 0
    for (name, _), size in zip(SPLIT, sizes):
        out[name] = tuple(masks[start:start + size])
        start += size
    return out


def held_out(record: Record, cases: int = 2) -> Tuple[int, ...]:
    """The cases a record is executed on: the first ``cases`` test cases of a family,
    the one case of an instance record."""
    return case_split(record)['test'][:cases]


def all_cases(record: Record) -> Tuple[int, ...]:
    """Every case that scores a design: all of Omega (family) or the case (instance)."""
    if record.kind == 'instance':
        return (record.raw['case']['mask'],)
    return tuple(range(record.spec.size))


# -- teams ----------------------------------------------------------------------


#: ``(agent, flavor) -> client``: a fresh client per agent and execution (the
#: prompt-only solver needs the flavor; a model client ignores it).
ClientFactory = Callable[[str, object], object]


def llm_team(instance: Instance, flavor, client_factory: Callable[[str], object], model: str, max_tokens: int,
             recipients: Optional[Mapping[str, Sequence[str]]] = None) -> dict:
    """One compact-prompt LLM agent per team member, each with its own client.
    ``recipients`` fixes what each agent is told it may send to under rounds;
    under the scheduled protocol the engine sets it per turn."""
    from ..runtime.llm import COMPACT_SYSTEM, CompactJsonFormat, LLMAgent
    return {a: LLMAgent(instance, a, flavor, client_factory(a), response_format=CompactJsonFormat(),
                        model=model, prompt_style='compact', max_tokens=max_tokens, system=COMPACT_SYSTEM,
                        with_directory=False, capabilities='schema',
                        recipients=sorted(recipients.get(a, ())) if recipients is not None else None)
            for a in instance.agents}


# -- plans ----------------------------------------------------------------------


@dataclass(frozen=True)
class Plan:
    """What one execution runs: a turn list (scheduled) or channels (rounds)."""

    protocol: str                               # 'scheduled' or 'rounds'
    turns: Optional[Tuple[Turn, ...]] = None
    channels: Optional[frozenset] = None
    flag: Optional[str] = None                  # e.g. 'cyclic channel design: run under rounds'


def plan_for(record: Record, arm: str, design: Optional[Design] = None) -> Optional[Plan]:
    """The plan of one arm in base agent ids; ``None`` for a design that did not parse."""
    agents = list(record.spec.team.agents)
    if arm == 'designed':
        if design is None or not design.parsed:
            return None
        if design.turns is not None:
            return Plan('scheduled', turns=design.turns)
        turns = channels_to_turns(design.channels, agents)
        if turns is None:
            return Plan('rounds', channels=design.channels, flag='cyclic channel design: run under rounds')
        return Plan('scheduled', turns=turns)
    if arm == 'certified':
        if record.cyclic:
            return Plan('scheduled', turns=schedule_to_turns(record.execution_graph))
        return Plan('scheduled', turns=channels_to_turns(record.channels, agents))
    if arm == 'full':
        return Plan('rounds', channels=frozenset((i, j) for i in agents for j in agents if i != j))
    if arm == 'single':
        return Plan('rounds', channels=frozenset())
    raise ValueError('unknown arm {!r}'.format(arm))


def _rename_plan(plan: Plan, agents: Mapping[str, str]) -> Plan:
    if plan.turns is not None:
        return Plan(plan.protocol, turns=tuple((agents[a], tuple(agents[b] for b in r)) for a, r in plan.turns),
                    flag=plan.flag)
    return Plan(plan.protocol, channels=frozenset((agents[i], agents[j]) for i, j in plan.channels),
                flag=plan.flag)


# -- diagnosis ------------------------------------------------------------------


def diagnose(instance: Instance, trace: Mapping, turns: Optional[Sequence[Turn]] = None) -> dict:
    """The first unmet proof obligation and its label.

    Walks the certified proof in a fixed order and takes the first step whose
    owner never held its conclusion (as :func:`proof_diagnostics`), then labels
    it from the trace: ``communication`` if a premise produced elsewhere never
    arrived; ``turn`` if every premise arrived but only after the owner's last
    turn (or last round); ``inference`` if the owner held every premise at a
    turn and did not derive the conclusion. ``none`` for a successful run."""
    if trace['solved']:
        return {'label': 'none', 'step': None, 'agent': None, 'cause': None}
    base = proof_diagnostics(instance, trace)
    frontier = blocked_obligations(instance, trace)
    first = next((f for f in frontier if f['step'] == base['first_failure_step']
                  and f['agent'] == base['first_failure_agent']), frontier[0] if frontier else None)
    if first is None:
        return {'label': base['first_failure'], 'step': base['first_failure_step'],
                'agent': base['first_failure_agent'], 'cause': None}
    label = {'no_opportunity': 'turn'}.get(first['kind'], first['kind'])
    if label == 'inference' and turns is not None:
        # Under the scheduled protocol: did the owner act after its last premise arrived?
        available = _first_available(trace)
        owner = first['agent']
        step = next(s for s in instance.proofs().proofs[0].steps if str(s.conclusion) == first['step'])
        ready = max((available.get((owner, str(p)), 1) for p in step.premises), default=1)
        if not any(a == owner and t >= ready for t, (a, _) in enumerate(turns, 1)):
            label = 'turn'
    return {'label': label, 'step': first['step'], 'agent': first['agent'], 'cause': first['cause']}


# -- one execution --------------------------------------------------------------


def _usage(team: Mapping) -> dict:
    calls = truncated = unparsed = 0
    tokens = {'input': 0, 'output': 0, 'reasoning': 0}
    cost, paid, reported, cached = 0.0, 0.0, True, 0
    for agent in team.values():
        log = getattr(agent, 'log', None)
        if log is None:
            continue
        calls += log.calls
        unparsed += log.replies_with_unparsed
        for u in log.usage:
            if not u:
                reported = False
                continue
            if u.get('from_cache'):
                cached += 1
            tokens['input'] += u.get('input_tokens') or 0
            tokens['output'] += u.get('output_tokens') or 0
            tokens['reasoning'] += u.get('reasoning_tokens') or 0
            truncated += u.get('stop_reason') == 'max_tokens'
            if u.get('cost_usd') is None:
                reported = False
            else:
                cost += float(u['cost_usd'])
                if not u.get('from_cache'):
                    paid += float(u['cost_usd'])
    # ``cost_usd``: what the run's calls cost, replayed ones included; ``paid_usd``: what this run paid.
    return {'calls': calls, 'truncated': truncated, 'unparsed_replies': unparsed, 'cached_calls': cached,
            'tokens': tokens if reported else None, 'cost_usd': cost if reported else None,
            'paid_usd': paid if reported else None}


#: Interventions on the agents' prompts (a graph name ``base+flag+flag``): the plan and
#: its ground truth are those of ``base``; only what the agents are told changes.
INTERVENTIONS = ('facts', 'needs', 'chain', 'decoy')
CHAIN_NOTE = ('Before replying, apply your rules again and again to every fact you hold: the facts you were '
              'given, the facts you received and the facts you derive now, until nothing new follows; list '
              'every step you take in "derive".')


def intervention_notes(instance: Instance, flags, flavor) -> Dict[str, List[str]]:
    """The extra prompt lines of each agent under the given interventions.

    ``facts``: the agent's certified transmissions, "Plan: send F to B" (what the plan
    says to send, not only to whom). ``needs``: for each agent it may write to, the
    kinds of facts that agent's rules use (premise predicates, every rule of it, the
    rules themselves stay private). ``chain``: an instruction to apply its rules to
    a fixed point within the turn."""
    from ..flavor.flavor import flavor_by_name  # noqa: F401  (kept for symmetry with flavor_of)
    notes: Dict[str, List[str]] = {a: [] for a in instance.agents}
    render = lambda atom: str(atom)
    if 'facts' in flags:
        T = instance.requirements().exact().transmissions
        for a in instance.agents:
            mine = sorted('{} to {}'.format(render(t.atom), t.recipient) for t in T if t.sender == a)
            notes[a].append('Plan: send ' + ('; '.join(mine) if mine else 'nothing') + '.')
    if 'decoy' in flags:
        # The control for ``facts``: the same "Plan: send F to B" lines, as many per agent,
        # but every listed fact is one the recipient does not need (another fact the
        # agent holds or can derive, or, failing that, a needed fact sent to an agent
        # that does not need it), chosen by a hash of the agent and line.
        import hashlib as _h
        T = instance.requirements().exact().transmissions
        need = {(t.sender, t.recipient, str(t.atom)) for t in T}
        theory, own = instance.theory, instance.ownership
        for a in instance.agents:
            mine = sorted((t for t in T if t.sender == a), key=lambda t: (str(t.atom), t.recipient))
            pool = sorted({str(x) for x in own.facts_of(theory, a)}
                          | {str(s_.conclusion) for s_ in instance.local_steps(a)})
            lines = []
            for i, t in enumerate(mine):
                cands = [(f, t.recipient) for f in pool if (a, t.recipient, f) not in need]
                if not cands:
                    cands = [(str(t.atom), b) for b in instance.agents if b not in (a, t.recipient)
                             and (a, b, str(t.atom)) not in need]
                if not cands:
                    continue
                k = int(_h.sha256('{}:{}'.format(a, i).encode()).hexdigest(), 16) % len(cands)
                lines.append('{} to {}'.format(*cands[k]))
            notes[a].append('Plan: send ' + ('; '.join(lines) if lines else 'nothing') + '.')
    if 'needs' in flags:
        theory, own = instance.theory, instance.ownership
        uses: Dict[str, set] = {a: set() for a in instance.agents}
        for s in theory.steps:
            o = own.of_step(theory, s)
            if o in uses:
                uses[o] |= {p.predicate for p in s.premises}
        for a in instance.agents:
            others = [b for b in instance.agents if b != a]
            notes[a].append('Colleagues use facts of the kinds: ' + '; '.join(
                '{}: {}'.format(b, ', '.join(sorted(map(str, uses[b]))) or 'none') for b in others) + '.')
    if 'chain' in flags:
        for a in instance.agents:
            notes[a].append(CHAIN_NOTE)
    return notes


def execute(record: Record, presentation: str, arm: str, mask: int, plan: Plan,
            client_factory: ClientFactory, model: str = 'unknown', max_tokens: int = 1000) -> dict:
    """Run one case of one record under one presentation and arm; a JSON-ready row.
    An arm ``base+flag...`` runs ``base`` with the prompt interventions ``flag``."""
    base, *flags = arm.split('+')
    p = presented(record, presentation)
    spec = centralised(p.spec) if base == 'single' else p.spec
    # The same case as ``mask`` of the record (renaming reorders the optional facts).
    instance = compile_case(spec, renamed_mask(record.spec, p.spec, mask, p.predicates, p.individuals))
    flavor = flavor_of(p, instance)
    if base == 'single':
        local = Plan('rounds', channels=frozenset())
    else:
        local = _rename_plan(plan, p.agents)
    make = lambda a: client_factory(a, flavor)
    if local.protocol == 'scheduled':
        team = llm_team(instance, flavor, make, model, max_tokens)
    else:
        out = {a: sorted(j for i, j in local.channels if i == a) for a in instance.agents}
        team = llm_team(instance, flavor, make, model, max_tokens, recipients=out)
    if flags:
        for a, lines in intervention_notes(instance, flags, flavor).items():
            team[a].notes = lines
    if local.protocol == 'scheduled':
        trace = run_turns(instance, team, local.turns)
    else:
        trace = run(instance, team, RunConfig(channels=local.channels, max_rounds=MAX_ROUNDS,
                                              patience=PATIENCE))
    doc = trace_document(trace)
    delivered = sum(1 for m in doc['messages'] if m['delivered_round'] is not None and not m['blocked'])
    goal = (str(instance.query), instance.answering_agent)
    return {'record': record.id, 'dataset': record.dataset, 'agents': record.agents,
            'presentation': presentation, 'arm': arm,
            'case': mask, 'protocol': local.protocol, 'flag': local.flag, 'solved': bool(doc['solved']),
            'steps': doc['rounds'], 'stop_reason': doc['stop_reason'],
            'messages_delivered': delivered, 'messages_blocked': len(doc['messages']) - delivered,
            # Claims the verifier rejected: inferences without locally held premises.
            # On a graph that cannot succeed, a rejected claim of the goal is an
            # attempted proof without support.
            'rejected_claims': len(doc['rejected']),
            'unsupported_goal': any((x['atom'], x['agent']) == goal for x in doc['rejected']),
            'min_messages': record.raw['targets']['min_messages'],
            'diagnosis': diagnose(instance, doc, local.turns if local.protocol == 'scheduled' else None),
            **_usage(team), 'prompt_chars': sum(len(p) + len(getattr(team[a], 'system', ''))
                                                for a in team for _, p, _ in team[a].log.exchanges),
            'reply_chars': sum(len(r) for a in team for _, _, r in team[a].log.exchanges)}
