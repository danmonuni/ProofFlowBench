"""Design: the orchestrator's prompt, its reply, and the score of a design.

An orchestrator reads a record at one information level and one presentation
(:meth:`proofflow.dataset.Record.design_input`) and returns a structure: a set
of channels in the acyclic row, an ordered list of turns in the cyclic row.
Nothing here calls a model; :mod:`proofflow.study.run` does.

A turn list ``[(agent, recipients), ...]`` is the plan of the scheduled
protocol (:func:`proofflow.runtime.engine.run_turns`). It converts to a visit
schedule (:func:`turns_to_schedule`): the ``k``-th occurrence of an agent is
its visit ``agent#k``, consecutive visits of one agent are ordered, and a turn
of ``i`` that lists ``j`` is ordered before the next visit of ``j``. Whether a
design works is decided by replaying it (:func:`replay_turns`), in list order.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Dict, FrozenSet, List, Mapping, Optional, Sequence, Tuple

from ..bench.schedules import Schedule, check_schedule
from ..core.instance import Instance
from ..dataset import Record
from ..runtime.llm import _extract_json

Edge = Tuple[str, str]
Turn = Tuple[str, Tuple[str, ...]]

SYSTEM = ('You design how a team of agents works together. You never solve the task yourself. '
          'Reply only with the JSON object asked for.')

#: How the rule notation reads, for every presentation except the discursive one.
NOTATION = ('Notation: "A <= B" means anything that is A is B; "(A and B) <= C" means anything that is '
            'both A and B is C; "exists r.A <= B" means anything with an r link to something that is A '
            'is B; "r <= s" means every r link is also an s link. A fact is written "A(x)" or "r(x, y)".')

_PROTOCOL = {
    False: ('How the team works: each agent applies only its own rules, to the facts it holds. A fact '
            'travels only along a channel, directly from an agent that holds it to another agent, one '
            'fact per message. An agent cannot pass on a fact it was sent; it can send what it received '
            'as a case fact and what it derived itself. Each agent acts once, after every agent that '
            'has a channel to it.'),
    True: ('How the team works: each agent applies only its own rules, to the facts it holds. The team '
           'works in turns, one agent per turn. At its turn an agent derives what it can and may send '
           'facts to the agents listed for that turn, one fact per message; a fact sent is usable from '
           'the recipient\'s next turn. An agent cannot pass on a fact it was sent; it can send what it '
           'received as a case fact and what it derived itself. An agent can have several turns, and '
           'acts only at the turns the plan gives it.'),
}

_TASK = {
    False: ('Task: give the fewest directed channels with which {who} establishes the goal {when}. '
            'Reply only with JSON: {{"channels": [["from", "to"], ...]}}'),
    True: ('Task: give the shortest sequence of turns with which {who} establishes the goal {when}. '
           'Reply only with JSON: {{"turns": [{{"agent": "name", "send_to": ["name", ...]}}, ...]}}'),
}

_WHEN = {'skills': 'in any case in which the agents receive facts of the kinds listed',
         'case-space': 'in every case that can occur',
         'case': 'in this case'}


class DesignError(ValueError):
    """A reply that is not a well-formed design; it fails every measure."""


def shown_agents(record: Record, presentation: str) -> Dict[str, str]:
    """Base agent id -> the name shown under one presentation (discursive uses the symbolic names)."""
    key = 'symbolic' if presentation in ('discursive', 'narrative') else presentation
    return {a: m[key] for a, m in record.raw['presentations']['mapping']['agents'].items()}


def design_prompt(record: Record, presentation: str, level: str) -> Tuple[str, str]:
    """``(system, prompt)`` of the design call for one record, presentation and level.

    The prompt holds exactly :meth:`Record.design_input`: agents, skills, the
    kinds of facts each receives, the goal and the answering agent, plus the
    case space (``case-space``) or the case (``case``); never a target."""
    view = record.design_input(presentation, level)
    if presentation == 'narrative':
        answerer = shown_agents(record, 'symbolic')[record.spec.answering_agent]
        lines = ['A team of agents handles a case.', '', view['team'], '', 'Goal: ' + view['goal']]
        if 'cases' in view:
            lines += ['', ('The cases that can occur: ' if level == 'case-space' else 'The case: ') + view['cases']]
        lines += ['', _PROTOCOL[record.cyclic], '', _TASK[record.cyclic].format(who=answerer, when=_WHEN[level])]
        return SYSTEM, '\n'.join(lines)
    discursive = presentation == 'discursive'
    lines = ['A team of agents handles a case.']
    if not discursive:
        lines.append(NOTATION)
    lines += ['', 'Agents:']
    for a in view['agents']:
        if discursive:
            lines.append('- {} knows: {}. Receives facts such as: {}.'.format(
                a['name'], '; '.join(a['skills']) or 'nothing', '; '.join(a['receives']) or 'none'))
        else:
            lines.append('- {}. Rules: {}. Receives facts of the kinds: {}.'.format(
                a['name'], '; '.join(a['skills']) or 'none', ', '.join(a['receives']) or 'none'))
    lines.append('')
    if discursive:
        query = view['query'][len('something '):] if view['query'].startswith('something ') else view['query']
        lines.append('Goal: {} must establish, for the subject of the case, that it {}.'.format(
            view['answering_agent'], query))
    else:
        lines.append('Goal: {} must derive {} for the subject of the case.'.format(
            view['answering_agent'], view['query']))
    if 'case_space' in view:
        lines += ['', 'The cases that can occur:'] + ['- ' + x for x in view['case_space']]
    if 'case' in view:
        lines += ['', 'The case: ' + '; '.join(view['case']) + '.']
    lines += ['', _PROTOCOL[record.cyclic], '',
              _TASK[record.cyclic].format(who=view['answering_agent'], when=_WHEN[level])]
    return SYSTEM, '\n'.join(lines)


def prompt_id(system: str, prompt: str) -> str:
    return hashlib.sha256(json.dumps([system, prompt]).encode('utf-8')).hexdigest()[:16]


# -- parsing ------------------------------------------------------------------


def _document(text: str) -> dict:
    block = _extract_json(text or '')
    if block is None:
        raise DesignError('no JSON object in the reply')
    try:
        doc = json.loads(block)
    except json.JSONDecodeError as exc:
        raise DesignError('invalid JSON: {}'.format(exc)) from None
    if not isinstance(doc, dict):
        raise DesignError('the reply is not a JSON object')
    return doc


def _agent(name, names: Mapping[str, str]) -> str:
    if not isinstance(name, str) or name.strip() not in names:
        raise DesignError('unknown agent {!r}'.format(name))
    return names[name.strip()]


def parse_channels(text: str, names: Mapping[str, str]) -> FrozenSet[Edge]:
    """Channels from ``{"channels": [["A", "B"], ...]}``; ``names`` maps shown name -> base id.
    Repeated channels are read once; unknown agents and self-loops are errors."""
    doc = _document(text)
    pairs = doc.get('channels')
    if not isinstance(pairs, list):
        raise DesignError('"channels" must be a list')
    out = set()
    for pair in pairs:
        # The prompt asks for ["from", "to"]; a channel written as {"from": .., "to": ..}
        # says the same thing unambiguously and is read as that pair (a declared rule;
        # the study reports how many replies used it).
        if isinstance(pair, dict) and set(pair) >= {'from', 'to'}:
            pair = [pair['from'], pair['to']]
        if not isinstance(pair, (list, tuple)) or len(pair) != 2:
            raise DesignError('a channel must be a pair of agent names')
        i, j = _agent(pair[0], names), _agent(pair[1], names)
        if i == j:
            raise DesignError('a channel must join two different agents')
        out.add((i, j))
    return frozenset(out)


def parse_turns(text: str, names: Mapping[str, str]) -> Tuple[Turn, ...]:
    """Turns from ``{"turns": [{"agent": "A", "send_to": ["B"]}, ...]}``."""
    doc = _document(text)
    turns = doc.get('turns')
    if not isinstance(turns, list):
        raise DesignError('"turns" must be a list')
    out = []
    for t in turns:
        if not isinstance(t, dict) or 'agent' not in t:
            raise DesignError('a turn must be an object with an "agent"')
        a = _agent(t['agent'], names)
        send = t.get('send_to', [])
        if isinstance(send, str):
            send = [send]
        if not isinstance(send, list):
            raise DesignError('"send_to" must be a list of agent names')
        recipients = []
        for x in send:
            b = _agent(x, names)
            if b == a:
                raise DesignError('an agent cannot send to itself')
            if b not in recipients:
                recipients.append(b)
        out.append((a, tuple(sorted(recipients))))
    return tuple(out)


def render_channels(channels, shown: Mapping[str, str]) -> str:
    return json.dumps({'channels': [[shown[i], shown[j]] for i, j in sorted(channels)]})


def render_turns(turns: Sequence[Turn], shown: Mapping[str, str]) -> str:
    return json.dumps({'turns': [{'agent': shown[a], 'send_to': [shown[b] for b in r]} for a, r in turns]})


# -- conversions --------------------------------------------------------------


def turn_channels(turns: Sequence[Turn]) -> FrozenSet[Edge]:
    return frozenset((a, b) for a, r in turns for b in r)


def turns_to_schedule(turns: Sequence[Turn], answering_agent: Optional[str] = None) -> Schedule:
    """The visit schedule of a turn list (see the module docstring); no acceptance
    visit is declared, so success is judged after the last turn."""
    count: Dict[str, int] = {}
    labels = []
    for a, _ in turns:
        count[a] = count.get(a, 0) + 1
        labels.append('{}#{}'.format(a, count[a]))
    edges = set()
    for t, (a, recipients) in enumerate(turns):
        later = [(s, b) for s, (b, _) in enumerate(turns) if s > t]
        nxt = next((labels[s] for s, b in later if b == a), None)
        if nxt:
            edges.add((labels[t], nxt))
        for j in recipients:
            target = next((labels[s] for s, b in later if b == j), None)
            if target:
                edges.add((labels[t], target))
    return Schedule(frozenset(labels), frozenset(edges), None, answering_agent)


def schedule_to_turns(execution_graph: Mapping) -> Tuple[Turn, ...]:
    """A turn list for a certified execution graph: the visits in the deterministic
    topological order of :mod:`proofflow.bench.schedules`, each sending along its
    outgoing message edges."""
    from ..bench.schedules import _order
    schedule = Schedule.from_document(execution_graph)
    order = _order(schedule)
    if order is None:
        raise ValueError('the execution graph has a cycle')
    out: Dict[Tuple[str, int], set] = {}
    for u, v in schedule.edges:
        (a, k), (b, _) = u.rpartition('#')[::2], v.rpartition('#')[::2]
        if a != b:
            out.setdefault((a, int(k)), set()).add(b)
    return tuple((a, tuple(sorted(out.get((a, k), ())))) for a, k in order)


def channels_to_turns(channels, agents: Sequence[str]) -> Optional[Tuple[Turn, ...]]:
    """One turn per agent in a topological order of ``channels`` (ties by name), each
    sending to its successors; ``None`` when the channels have a cycle."""
    parents = {a: {i for i, j in channels if j == a} for a in agents}
    order: List[str] = []
    while len(order) < len(agents):
        ready = sorted(a for a in agents if a not in order and parents[a] <= set(order))
        if not ready:
            return None
        order.append(ready[0])
    return tuple((a, tuple(sorted(j for i, j in channels if i == a))) for a in order)


def visit_counts(turns: Sequence[Turn]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for a, _ in turns:
        out[a] = out.get(a, 0) + 1
    return out


# -- symbolic replay and scores -----------------------------------------------


def replay_turns(instance: Instance, turns: Sequence[Turn]) -> bool:
    """Run a turn list with exact symbolic agents, in list order (the scheduled
    protocol with agents that derive everything they can and send every fact
    they may send to every listed recipient)."""
    theory, ownership = instance.theory, instance.ownership
    held = {a: set(ownership.facts_of(theory, a)) for a in instance.agents}
    produced = {a: set(ownership.facts_of(theory, a)) for a in instance.agents}
    steps = {a: instance.local_steps(a) for a in instance.agents}
    answerer = instance.answering_agent
    if instance.query in held[answerer]:
        return True
    for agent, recipients in turns:
        changed = True
        while changed:
            changed = False
            for s in steps[agent]:
                if s.conclusion not in held[agent] and s.premises <= held[agent]:
                    held[agent].add(s.conclusion)
                    produced[agent].add(s.conclusion)
                    changed = True
        for b in recipients:
            held[b] |= produced[agent] & held[agent]
        if instance.query in held[answerer]:
            return True
    return False


def score_channels(record: Record, channels: FrozenSet[Edge]) -> dict:
    """Design score in the acyclic row (and the channel diagnostics of any design)."""
    target = record.channels
    hit = len(channels & target)
    return {'exact': channels == target, 'sufficient': target <= channels,
            'missing': len(target - channels), 'extra': len(channels - target),
            'precision': hit / len(channels) if channels else float(not target),
            'recall': hit / len(target) if target else 1.0,
            'acyclic': channels_to_turns(channels, list(record.spec.team.agents)) is not None,
            'over_design': record.case_needed and channels == record.description_graph}


def certified_visits(record: Record) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for label in record.execution_graph['nodes']:
        a = label.rpartition('#')[0]
        out[a] = out.get(a, 0) + 1
    return out


def score_turns(record: Record, turns: Sequence[Turn], instances: Sequence[Instance]) -> dict:
    """Design score in the cyclic row: replays on every given case (all of Omega
    for a family record, the case for an instance record), visit-minimal, and
    channel-exact (a diagnostic)."""
    replays = all(replay_turns(i, turns) for i in instances)
    visits = visit_counts(turns)
    target = certified_visits(record)
    channels = turn_channels(turns)
    valid = check_schedule(instances[0], turns_to_schedule(turns))['valid'] if turns else False
    return {'replays': replays, 'visit_minimal': replays and visits == target,
            'channel_exact': channels == record.channels, 'turns': len(turns),
            'certified_turns': sum(target.values()), 'valid_schedule': valid,
            **{'channels_' + k: v for k, v in score_channels(record, channels).items()}}


@dataclass(frozen=True)
class Design:
    """One parsed design: channels (acyclic row) or turns (cyclic row), or an error."""

    channels: Optional[FrozenSet[Edge]] = None
    turns: Optional[Tuple[Turn, ...]] = None
    error: Optional[str] = None

    @property
    def parsed(self) -> bool:
        return self.error is None

    def key(self) -> Optional[str]:
        """Identity of the structure, to reuse an execution of an identical design."""
        if self.error is not None:
            return None
        if self.turns is not None:
            return json.dumps([[a, list(r)] for a, r in self.turns])
        return json.dumps(sorted(map(list, self.channels)))

    def to_document(self) -> dict:
        return {'channels': sorted(map(list, self.channels)) if self.channels is not None else None,
                'turns': [[a, list(r)] for a, r in self.turns] if self.turns is not None else None,
                'error': self.error}


def read_design(record: Record, presentation: str, reply: str) -> Design:
    names = {v: k for k, v in shown_agents(record, presentation).items()}
    try:
        if record.cyclic:
            return Design(turns=parse_turns(reply, names))
        return Design(channels=parse_channels(reply, names))
    except DesignError as exc:
        return Design(error=str(exc))


def oracle_reply(record: Record, presentation: str) -> str:
    """The certified answer, written as a reply: E* in the acyclic row, the turns of
    X* in the cyclic row. Used by the offline dry run in place of a model; it
    knows the target, so its scores are never results."""
    shown = shown_agents(record, presentation)
    if record.cyclic:
        return render_turns(schedule_to_turns(record.execution_graph), shown)
    return render_channels(record.channels, shown)
