#!/usr/bin/env python3
"""Failure mechanisms across conditions, from the replayed traces (offline, free).

    .venv/bin/python experiments/analyse_mechanisms.py

For each condition: how often a proof step is omitted although its owner held every
premise, by where the premises came from (own case facts, received, derived in the
same turn); which share of produced facts agents send at all; and the root causes
of failed runs (experiments/analyse_failures.py). Writes
experiments/results/analysis-failures/mechanisms.json and prints a summary.
"""
from __future__ import annotations

import collections
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'experiments'))
from analyse_failures import RESULTS, analyse_run, client_maker, replay_matching, root_causes  # noqa: E402
from proofflow.dataset import by_id  # noqa: E402
from proofflow.study.run import load_config  # noqa: E402

#: (condition, executor, reasoning, graph, reply cap)
CONDITIONS = [('exec-deepseek-off-symbolic-certified', 'deepseek', 'off', 'certified', 1000),
              ('exec-deepseek-on-symbolic-certified', 'deepseek', 'on', 'certified', 8000),
              ('exec-deepseek-off-symbolic-certified-rounds', 'deepseek', 'off', 'certified-rounds', 1000),
              ('exec-qwen-off-symbolic-certified', 'qwen', 'off', 'certified', 1000),
              ('exec-gemma-off-symbolic-certified', 'gemma', 'off', 'certified', 1000),
              ('exec-deepseek-off-symbolic-certified+facts', 'deepseek', 'off', 'certified+facts', 1000),
              ('exec-deepseek-off-symbolic-certified+needs', 'deepseek', 'off', 'certified+needs', 1000),
              ('exec-deepseek-off-symbolic-certified+chain', 'deepseek', 'off', 'certified+chain', 1000),
              ('exec-deepseek-off-symbolic-certified+facts+chain', 'deepseek', 'off', 'certified+facts+chain', 1000),
              ('exec-deepseek-off-symbolic-certified+decoy', 'deepseek', 'off', 'certified+decoy', 1000),
              ('exec-qwen-off-symbolic-certified+facts', 'qwen', 'off', 'certified+facts', 1000),
              ('exec-gemma-off-symbolic-certified+facts', 'gemma', 'off', 'certified+facts', 1000),
              ('exec-deepseek-on-symbolic-certified+facts', 'deepseek', 'on', 'certified+facts', 8000)]


def mechanisms(config, records, condition, executor, reasoning, graph, folder, cap) -> dict:
    rows = [json.loads(line) for line in gzip.open(RESULTS / folder / 'executions.{}.jsonl.gz'.format(condition), 'rt')]
    make, m = client_maker(config, executor, reasoning, folder)
    omitted = collections.defaultdict(lambda: [0, 0])     # premise source -> [steps, omitted]
    sends = collections.defaultdict(lambda: [0, 0])       # raw/derived -> [facts, sent to someone]
    needed = collections.defaultdict(lambda: [0, 0])      # raw/derived -> [required, delivered]
    status = collections.Counter()
    causes = collections.Counter()
    replayed = failed = missing = relays = 0
    for r in rows:
        if not r.get('executed'):
            continue
        try:
            (inst, doc, team, local), _ = replay_matching(records[r['record']], 'symbolic', graph, r, make, m['id'], cap)
        except LookupError:
            missing += 1
            continue
        replayed += 1
        proof = inst.proofs().proofs[0]
        placed = {a: {str(x) for x in inst.ownership.facts_of(inst.theory, a)} for a in inst.agents}
        held = {a: set(v) for a, v in doc['holdings'].items()}
        received = {a: {x['atom'] for x in doc['messages']
                        if x['recipient'] == a and x['delivered_round'] is not None and not x['blocked']}
                    for a in inst.agents}
        derived = {a: {c['atom'] for c in doc['claims'] if c['agent'] == a and c['kind'] == 'inferred'}
                   for a in inst.agents}
        for s in proof.steps:
            o = inst.ownership.of_step(inst.theory, s)
            h = held.get(o, set())
            if not all(str(p) in h for p in s.premises):
                continue
            if all(str(p) in placed[o] for p in s.premises):
                source = 'own'
            elif all(str(p) in placed[o] or str(p) in received[o] for p in s.premises):
                source = 'received'
            else:
                source = 'chained'
            omitted[source][0] += 1
            omitted[source][1] += str(s.conclusion) not in h
        for a in inst.agents:
            sent = {x['atom'] for x in doc['messages'] if x['sender'] == a}
            for f in placed[a] | derived[a]:
                k = 'raw' if f in placed[a] else 'derived'
                sends[k][0] += 1
                sends[k][1] += f in sent
        transmissions, omissions, _, relay = analyse_run(inst, doc, team, local)
        relays += relay
        for t in transmissions:
            k = 'raw' if t['raw'] else 'derived'
            needed[k][0] += 1
            needed[k][1] += t['status'] == 'delivered'
            status[(k, t['status'])] += 1
        if not doc['solved']:
            failed += 1
            for k in set(root_causes({'transmissions': transmissions, 'omitted': omissions})):
                causes[k] += 1
    print('\n== %s: %d replayed (%d not replayable), %d failed, relay attempts/run %.2f'
          % (condition, replayed, missing, failed, relays / max(1, replayed)))
    print('  omission | premises held:', {k: '%.0f%% of %d' % (100 * v[1] / v[0], v[0]) for k, v in omitted.items()})
    print('  facts sent to someone:', {k: '%.0f%% of %d' % (100 * v[1] / v[0], v[0]) for k, v in sends.items()})
    print('  root causes in failed runs:', {k: '%.0f%%' % (100 * v / max(1, failed)) for k, v in causes.most_common()})
    return {'replayed': replayed, 'not_replayable': missing, 'failed': failed,
            'relay_attempts_per_run': relays / max(1, replayed),
            'omission': {k: v[1] / v[0] for k, v in omitted.items()},
            'omission_n': {k: v[0] for k, v in omitted.items()},
            'sent_share': {k: v[1] / v[0] for k, v in sends.items()},
            'required_delivered': {k: v[1] / v[0] for k, v in needed.items()},
            'required_status': {'{}:{}'.format(*k): v / max(1, needed[k[0]][0]) for k, v in status.items()},
            'root_causes': {k: v / max(1, failed) for k, v in causes.items()}}


def main() -> None:
    config = load_config(ROOT / 'configs' / 'study' / 'proofflowbench-study.toml')
    records = by_id()
    summary = {}
    for condition, executor, reasoning, graph, cap in CONDITIONS:
        hits = sorted(RESULTS.glob('study-2026-10*/executions.{}.jsonl.gz'.format(condition)))
        if not hits:
            print('skip', condition)
            continue
        summary[condition] = mechanisms(config, records, condition, executor, reasoning, graph,
                                        hits[0].parent.name, cap)
    (RESULTS / 'analysis-failures' / 'mechanisms.json').write_text(json.dumps(summary, indent=1) + '\n')


if __name__ == '__main__':
    main()
