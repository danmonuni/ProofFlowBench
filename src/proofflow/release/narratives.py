"""The narrative presentation: a free-prose, unparsed English description of a record.

The discursive presentation is generated from phrases by templates and has an
exact parser. The narrative is free prose and has no parser. Its fidelity is established
by an independent audit instead: an auditor who sees only the narrative and
the record's vocabulary writes the rules, received kinds, goal and cases back
in rule notation, and :func:`compare` requires that reconstruction to equal the
record's logic exactly. A record stores its narrative together with the
accepted reconstruction, so :func:`verify_narrative` re-checks it at any time.

Fields of ``record['narrative']``: ``version``, ``team`` (one paragraph per
agent), ``goal``, ``cases`` (the case space of a family record, the case of an
instance record), ``rounds`` (writing rounds until acceptance) and ``reconstruction`` (the accepted audit).
"""
from __future__ import annotations

import re
from typing import Mapping

NARRATIVE_VERSION = 'narrative-v1'
FIELDS = ('team', 'goal', 'cases')
FORBIDDEN = re.compile(r'\b(channels?|message|messages|turns?|irrelevant|distractor|noise)\b', re.I)
TEMPLATE = re.compile(r'\banything that\b', re.I)


def check_draft(record, d: Mapping) -> list:
    problems = []
    if not isinstance(d, dict) or set(d) != {'team', 'goal', 'cases'}:
        return ['fields must be exactly team, goal, cases']
    if not all(isinstance(d[k], str) and d[k].strip() for k in d):
        return ['every field must be non-empty text']
    view = record.view('symbolic')
    for a in view['agents']:
        if a['name'] not in d['team']:
            problems.append('agent {} is not named in team'.format(a['name']))
    if view['answering_agent'] not in d['goal']:
        problems.append('the answering agent is not named in goal')
    # A forbidden word is allowed where it belongs to the record's own vocabulary
    # ("has a noise complaint") or to its setting sentence, which team quotes.
    phrases = [v['discursive'] for v in record.raw['presentations']['mapping']['predicates'].values()]
    setting = record.raw['presentations'].get('setting', '')
    for k, text in d.items():
        if TEMPLATE.search(text):
            problems.append('{} uses the template "anything that"'.format(k))
        if setting:
            text = text.replace(setting, ' ')
        for phrase in phrases:
            text = re.sub(re.escape(' '.join(phrase.split()[1:]) or phrase), ' ', text, flags=re.I)
        m = FORBIDDEN.search(text)
        if m:
            problems.append('{} uses the forbidden word "{}"'.format(k, m.group(0)))
    if d['team'].count('\n\n') + 1 < len(view['agents']):
        problems.append('team should have one paragraph per agent')
    if setting and not d['team'].startswith(setting):
        problems.append('team must open with the setting sentence, verbatim')
    for k, text in d.items():
        for sentence in re.split(r'(?<=[.!?:])\s+', text.strip()):
            if sentence and sentence[0].islower():
                problems.append('{}: a sentence starts in lower case: "{}"'.format(k, sentence[:40]))
        m = re.search(r'\b(\w+) named \1\b', text, re.I)
        if m:
            problems.append('{}: "{}" repeats a name'.format(k, m.group(0)))
        m = re.search(r'\b(holds|has|applies|works with|works by) (one|two|three|four|five|six|seven|eight|nine|ten|\d+) rules?\b', text)
        if m:
            problems.append('{}: formulaic rule count "{}"'.format(k, m.group(0)))
    return problems


# -- the logic of a record, in the auditors' notation -----------------------------


def _rule(text: str):
    text = ' '.join(text.split())
    if ' <= ' not in text:
        return None
    lhs, rhs = text.split(' <= ', 1)
    lhs = lhs.strip()
    if lhs.startswith('(') and lhs.endswith(')'):
        lhs = lhs[1:-1]
    parts = frozenset(p.strip().replace(' ', '') for p in re.split(r'\s+and\s+', lhs))
    return parts, rhs.strip()


def _fact(text: str) -> str:
    return re.sub(r'\s+', '', str(text))


def truth(record) -> dict:
    from proofflow.study.execute import presented
    view = record.view('symbolic')
    spec = presented(record, 'symbolic').spec
    out = {'agents': {a['name']: {'rules': {_rule(s) for s in a['skills']}, 'receives': set(a['receives'])}
                      for a in view['agents']},
           'goal': (view['answering_agent'], view['query'])}
    if record.kind == 'instance':
        out['case'] = {_fact(x) for x in view['case']}
    else:
        out['always'] = {_fact(a) for a in spec.required}
        out['choices'] = {frozenset(frozenset(_fact(a) for a in o) for o in slot) for slot in spec.choices}
        out['optional'] = {_fact(a) for a in spec.optional}
    return out


def compare(record, audit) -> list:
    t = truth(record)
    diffs = []
    got_agents = audit.get('agents') or {}
    for name in sorted(set(t['agents']) | set(got_agents)):
        if name not in got_agents:
            diffs.append('agent {} missing'.format(name))
            continue
        if name not in t['agents']:
            diffs.append('unknown agent {}'.format(name))
            continue
        g = got_agents[name]
        rules = {_rule(s) for s in g.get('rules', [])}
        want = t['agents'][name]['rules']
        show = lambda r: '({}) <= {}'.format(' and '.join(sorted(r[0])), r[1]) if r else 'unreadable rule'
        for r in sorted(want - rules, key=str):
            diffs.append('{}: rule missing or changed: {}'.format(name, show(r)))
        for r in sorted(rules - want, key=str):
            diffs.append('{}: rule not in the record: {}'.format(name, show(r)))
        rec = set(g.get('receives', []))
        if rec != t['agents'][name]['receives']:
            diffs.append('{}: receives {} but should receive {}'.format(
                name, sorted(rec), sorted(t['agents'][name]['receives'])))
    goal = audit.get('goal') or {}
    if (goal.get('agent'), goal.get('concept')) != t['goal']:
        diffs.append('goal read as {} / {}, should be {} / {}'.format(goal.get('agent'), goal.get('concept'), *t['goal']))
    if record.kind == 'instance':
        got = {_fact(x) for x in audit.get('case', [])}
        if got != t['case']:
            diffs.append('case: missing {}, extra {}'.format(sorted(t['case'] - got), sorted(got - t['case'])))
    else:
        for key in ('always', 'optional'):
            got = {_fact(x) for x in audit.get(key, [])}
            if got != t[key]:
                diffs.append('{}: missing {}, extra {}'.format(key, sorted(t[key] - got), sorted(got - t[key])))
        got = {frozenset(frozenset(_fact(a) for a in o) for o in slot) for slot in audit.get('choices', [])}
        if got != t['choices']:
            diffs.append('choices differ: read {}, should be {}'.format(
                [sorted(sorted(o) for o in s) for s in got], [sorted(sorted(o) for o in s) for s in t['choices']]))
    return diffs




def verify_narrative(record) -> list:
    """Problems of a stored narrative: its form, and its reconstruction against the logic."""
    n = record.raw.get('narrative') if hasattr(record, 'raw') else None
    if not n:
        return ['no narrative']
    problems = check_draft(record, {k: n.get(k) for k in FIELDS})
    problems += compare(record, n.get('reconstruction') or {})
    return problems
