#!/usr/bin/env python3
"""Why LLM teams fail on a right plan: every execution replayed from the cache, offline.

    .venv/bin/python experiments/analyse_failures.py [--condition exec-deepseek-off-symbolic-certified]

An execution is deterministic given its agents' replies, and every reply is in
the part's cache, so each saved run is replayed with a client that answers only
from the cache (a request not in it is an error, never a network call). The
replay yields the full trace: every message attempted, delivered or blocked,
every claim accepted or rejected, every agent's prompt and reply. For each run
and each certified transmission (i, j, a) of its case, the analysis records
what happened to it:

    delivered          i sent a to j and it arrived
    never_held         i never came to hold a (a derived fact i did not derive)
    held_not_sent      i held a and never tried to send it to j
    sent_elsewhere     i sent a, but not to j
    blocked            i tried to send a to j and the protocol refused it

and for each step of the proof whose owner held every premise at some turn,
whether the owner derived it (an omitted inference). Features of each
transmission (raw case fact or derived conclusion, role or concept assertion,
how many facts the sender held and sent, how many recipients it had) are kept
beside, to see what predicts a drop. Writes
experiments/results/analysis-failures/<condition>.json and prints a summary.
"""
from __future__ import annotations

import argparse
import collections
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from proofflow.dataset import by_id  # noqa: E402
from proofflow.flavor.generative import OpenAICompatibleClient  # noqa: E402
from proofflow.generation.families import centralised  # noqa: E402
from proofflow.generation.skins import renamed_mask  # noqa: E402
from proofflow.runtime.engine import RunConfig, run, run_turns  # noqa: E402
from proofflow.serialization.views import trace_document  # noqa: E402
from proofflow.study.execute import (MAX_ROUNDS, PATIENCE, Plan, _rename_plan, compile_case, flavor_of,  # noqa: E402
                                     llm_team, presented)
from proofflow.study.graphs import graph_plan  # noqa: E402
from proofflow.study.run import JsonlCache, load_config, model, read_cache  # noqa: E402

RESULTS = ROOT / 'experiments' / 'results'
FOLDERS = ('study-2026-10-execution', 'study-2026-10')


class CacheOnly(OpenAICompatibleClient):
    """The paid run's client, with the network removed: the envelope (and so the
    cache key) is identical, and a request missing from the cache raises."""

    def complete(self, prompt, system='', max_tokens=2048):  # pragma: no cover - never called on a hit
        raise LookupError('not in the cache')


class Alternatives:
    """Every reply the cache file holds for each key, in file order. Two identical
    requests sent at once were both answered and both appended; the loader keeps the
    last, but a run may have used the first. ``choice[key]`` picks which one."""

    def __init__(self, path):
        self.by_key = collections.defaultdict(list)
        for line in read_cache(path).splitlines():
            if line.strip():
                e = json.loads(line)
                if not e.get('invalid'):
                    self.by_key[e['key']].append(e)
        self.choice, self.seen = {}, []

    def entry(self, key):
        alts = self.by_key.get(key)
        if not alts:
            return None
        if len(alts) > 1 and key not in self.seen:
            self.seen.append(key)
        return alts[self.choice.get(key, len(alts) - 1)]


class AltView(JsonlCache):
    """A cache view answering from :class:`Alternatives`."""

    def complete(self, prompt, system='', max_tokens=2048):
        e = self.alternatives.entry(self.key(system, prompt, max_tokens))
        if e is None:
            raise LookupError('not in the cache')
        self.last_usage = dict(e['usage'], from_cache=True) if e.get('usage') else None
        return e['text']


def client_maker(config, label, reasoning, folder):
    g = config['generation']
    m = model(config, label)
    extra = ({'reasoning': {'enabled': False}} if reasoning == 'off' else {'reasoning': {'effort': g['effort']}})
    if g.get('ignore_providers'):
        extra['provider'] = {'ignore': list(g['ignore_providers'])}
    inner = lambda: CacheOnly(m['id'], g['base_url'], temperature=g['temperature'], seed=g['seed'], extra=extra)
    path = RESULTS / folder / 'cache.{}.jsonl'.format(label)
    alternatives = Alternatives(path)

    def make():
        v = object.__new__(AltView)
        v.inner, v.path, v.sample_id, v.entries = inner(), path, None, {}
        v.hits = v.misses = 0
        v.last_usage = None
        v.alternatives = alternatives
        return v
    make.alternatives = alternatives
    return make, m


def signature(instance, doc, team):
    """Every field of a saved execution row that the trace determines."""
    goal = (str(instance.query), instance.answering_agent)
    delivered = sum(1 for m_ in doc['messages'] if m_['delivered_round'] is not None and not m_['blocked'])
    return (bool(doc['solved']), sum(team[a].log.calls for a in team), delivered, len(doc['messages']) - delivered,
            doc['rounds'], doc['stop_reason'], len(doc['rejected']),
            any((y['atom'], y['agent']) == goal for y in doc['rejected']),
            sum(team[a].log.replies_with_unparsed for a in team),
            sum(sum(u.get('stop_reason') == 'max_tokens' for u in team[a].log.usage if u) for a in team))


def saved_signature(row):
    return (row['solved'], row['calls'], row.get('messages_delivered'), row.get('messages_blocked'), row.get('steps'),
            row.get('stop_reason'), row.get('rejected_claims'), row.get('unsupported_goal'),
            row.get('unparsed_replies'), row.get('truncated'))


def replay_matching(record, presentation, graph, saved, make, model_id, max_tokens, limit=512):
    """Replay a saved run, choosing among duplicate cache replies until the replay
    reproduces every field of the saved row that the trace determines (success,
    calls, delivered and blocked messages, steps, stop reason, rejected claims,
    unsupported goal claims, unparsed and truncated replies). Returns the replay
    and how many duplicate choices it needed, or raises LookupError: a run with no
    exact reconstruction is left out, never approximated."""
    alts = make.alternatives
    alts.choice, alts.seen = {}, []
    want = saved_signature(saved)
    tried, frontier = 0, [{}]
    while frontier and tried < limit:
        choice = frontier.pop(0)
        alts.choice, alts.seen = dict(choice), []
        tried += 1
        try:
            out = replay(record, presentation, graph, saved['case'], make, model_id, max_tokens)
            if signature(out[0], out[1], out[2]) == want:
                return out, len(choice)
        except LookupError:
            pass
        # branch on the duplicated keys met in this attempt that are not fixed yet
        for k in alts.seen:
            if k not in choice:
                for i in range(len(alts.by_key[k]) - 1):
                    frontier.append(dict(choice, **{k: i}))
    raise LookupError('no consistent replay')


def replay(record, presentation, graph, mask, make, model_id, max_tokens):
    """execute() again from the cache, returning the trace document and the team. A
    graph ``base+flag...`` replays the prompt interventions too."""
    graph, *flags = graph.split('+')
    p = presented(record, presentation)
    spec = centralised(p.spec) if graph == 'single' else p.spec
    instance = compile_case(spec, renamed_mask(record.spec, p.spec, mask, p.predicates, p.individuals))
    flavor = flavor_of(p, instance)
    plan = graph_plan(record, graph)
    local = Plan('rounds', channels=frozenset()) if graph == 'single' else _rename_plan(plan, p.agents)
    factory = lambda a: make()
    if local.protocol == 'scheduled':
        team = llm_team(instance, flavor, factory, model_id, max_tokens)
    else:
        out = {a: sorted(j for i, j in local.channels if i == a) for a in instance.agents}
        team = llm_team(instance, flavor, factory, model_id, max_tokens, recipients=out)
    if flags:
        from proofflow.study.execute import intervention_notes
        for a, lines in intervention_notes(instance, flags, flavor).items():
            team[a].notes = lines
    if local.protocol == 'scheduled':
        trace = run_turns(instance, team, local.turns)
    else:
        trace = run(instance, team, RunConfig(channels=local.channels, max_rounds=MAX_ROUNDS, patience=PATIENCE))
    return instance, trace_document(trace), team, local


def analyse_run(instance, doc, team, local):
    placed = {a: {str(x) for x in instance.ownership.facts_of(instance.theory, a)} for a in instance.agents}
    raw = set().union(*placed.values())
    T = instance.requirements().exact().transmissions
    held_at_end = {a: set(v) for a, v in doc['holdings'].items()}
    msgs = doc['messages']
    sent = collections.defaultdict(list)
    for m in msgs:
        sent[(m['sender'], m['atom'])].append(m)
    out = []
    for t in T:
        i, j, a = t.sender, t.recipient, str(t.atom)
        ms = sent.get((i, a), [])
        to_j = [m for m in ms if m['recipient'] == j]
        if any(m['delivered_round'] is not None and not m['blocked'] for m in to_j):
            status = 'delivered'
        elif to_j:
            status = 'blocked'
        elif ms:
            status = 'sent_elsewhere'
        elif a in held_at_end.get(i, set()):
            status = 'held_not_sent'
        else:
            status = 'never_held'
        n_sent = sum(1 for m in msgs if m['sender'] == i)
        out.append({'from': i, 'to': j, 'fact': a, 'status': status, 'raw': a in raw,
                    'role': a.count(',') > 0, 'sender_sent': n_sent,
                    'sender_held': len(held_at_end.get(i, ())),
                    'sender_needed_out': sum(1 for u in T if u.sender == i)})
    # inference omissions: proof steps whose owner ended holding every premise but not the conclusion
    proof = instance.proofs().proofs[0]
    owner = lambda s: instance.ownership.of_step(instance.theory, s)
    omitted = []
    for s in proof.steps:
        o = owner(s)
        h = held_at_end.get(o, set())
        if all(str(p) in h for p in s.premises) and str(s.conclusion) not in h:
            omitted.append({'agent': o, 'conclusion': str(s.conclusion), 'premises': len(s.premises),
                            'existential': any(str(p).count(',') for p in s.premises)})
    blocked = collections.Counter('relay' if 'relaying is disabled' in m['blocked'] else
                                  ('not held' if 'does not hold' in m['blocked'] else m['blocked'])
                                  for m in msgs if m['blocked'])
    relays = sum(1 for m in msgs if m['blocked'] and 'relaying is disabled' in m['blocked'])
    return out, omitted, blocked, relays


def root_causes(run):
    """The root failures of a run: what went wrong where every input was there. A
    transmission whose sender never held the fact, and an omission downstream of
    one, are consequences, not roots."""
    roots = []
    for t in run['transmissions']:
        if t['status'] == 'held_not_sent':
            roots.append('raw fact not forwarded' if t['raw'] else 'conclusion not forwarded')
        elif t['status'] == 'sent_elsewhere':
            roots.append('sent to another agent')
        elif t['status'] == 'blocked':
            roots.append('blocked')
    for o in run['omitted']:
        roots.append('inference omitted' + (' (existential)' if o['existential'] else
                                            ' (conjunction)' if o['premises'] > 1 else ''))
    return roots


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--condition', default='exec-deepseek-off-symbolic-certified')
    ap.add_argument('--limit', type=int, default=None)
    a = ap.parse_args()
    config = load_config(ROOT / 'configs' / 'study' / 'proofflowbench-study.toml')
    _, executor, reasoning, presentation, graph = a.condition.split('-', 4)
    folder = next(f for f in FOLDERS if (RESULTS / f / 'executions.{}.jsonl.gz'.format(a.condition)).exists())
    rows = [json.loads(l) for l in gzip.open(RESULTS / folder / 'executions.{}.jsonl.gz'.format(a.condition), 'rt')]
    make, m = client_maker(config, executor, reasoning, folder)
    cap = config['generation']['agent_max_tokens'][reasoning]
    records = by_id()
    per_run, misses = [], 0
    for r in rows[:a.limit]:
        if not r.get('executed'):
            continue
        R = records[r['record']]
        try:
            instance, doc, team, local = replay(R, presentation, graph, r['case'], make, m['id'], cap)
        except LookupError:
            misses += 1
            continue
        tr, om, bl, relays = analyse_run(instance, doc, team, local)
        per_run.append({'record': r['record'], 'dataset': r['dataset'], 'case': r['case'], 'agents': R.agents,
                        'solved': bool(doc['solved']), 'saved_solved': r['solved'], 'transmissions': tr,
                        'omitted': om, 'blocked': dict(bl), 'relay_attempts': relays,
                        'messages': len(doc['messages']), 'rejected_claims': len(doc['rejected']),
                        'unparsed': sum(team[x].log.replies_with_unparsed for x in team),
                        'calls': sum(team[x].log.calls for x in team)})
    out = RESULTS / 'analysis-failures'
    out.mkdir(parents=True, exist_ok=True)
    (out / '{}.json'.format(a.condition)).write_text(json.dumps(per_run) + '\n')
    agree = sum(x['solved'] == x['saved_solved'] for x in per_run)
    print('{}: {} runs replayed ({} not in cache), replay agrees with the saved outcome on {}'.format(
        a.condition, len(per_run), misses, agree))
    st = collections.Counter(t['status'] for x in per_run for t in x['transmissions'])
    print('transmissions:', dict(st))
    for key in ('raw', 'role'):
        for v in (True, False):
            ts = [t for x in per_run for t in x['transmissions'] if t[key] == v]
            if ts:
                c = collections.Counter(t['status'] for t in ts)
                print('  {}={}: n={} delivered {:.0%} held_not_sent {:.0%} never_held {:.0%} sent_elsewhere {:.0%} '
                      'blocked {:.0%}'.format(key, v, len(ts), *(c[s] / len(ts) for s in
                                                                ('delivered', 'held_not_sent', 'never_held',
                                                                 'sent_elsewhere', 'blocked'))))
    om = [o for x in per_run for o in x['omitted']]
    print('omitted inferences:', len(om), 'existential', sum(o['existential'] for o in om),
          'conjunction', sum(o['premises'] > 1 for o in om))
    print('blocked messages:', dict(sum((collections.Counter(x['blocked']) for x in per_run), collections.Counter())))
    fails = [x for x in per_run if not x['solved']]
    print('failed runs:', len(fails), 'of', len(per_run))
    rc = collections.Counter()
    for x in fails:
        roots = set(root_causes(x))
        for k in roots:
            rc[k] += 1
        if not roots:
            rc['(no root found)'] += 1
    print('root causes (share of failed runs with at least one):')
    for k, v in rc.most_common():
        print('   {:34s} {:4d}  {:.0%}'.format(k, v, v / max(1, len(fails))))
    single = collections.Counter(tuple(sorted(set(root_causes(x)))) for x in fails)
    print('most common root-cause combinations:', single.most_common(5))
    for lab, sel in (('relay attempts per run, solved', [x for x in per_run if x['solved']]), ('... failed', fails)):
        print('  {}: {:.2f}'.format(lab, sum(x['relay_attempts'] for x in sel) / max(1, len(sel))))
    print('  unparsed replies per run, solved {:.2f}, failed {:.2f}'.format(
        sum(x['unparsed'] for x in per_run if x['solved']) / max(1, len(per_run) - len(fails)),
        sum(x['unparsed'] for x in fails) / max(1, len(fails))))


if __name__ == '__main__':
    main()
