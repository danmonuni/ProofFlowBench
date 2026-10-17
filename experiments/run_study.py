#!/usr/bin/env python3
"""The ProofFlowBench study on the release: dry run, REINFORCE baseline, paid parts.

    .venv/bin/python experiments/run_study.py dry-run      # offline, free
    .venv/bin/python experiments/run_study.py reinforce    # offline, free (CPU only)
    .venv/bin/python experiments/run_study.py go --part pilot --budget 2   # PAID: sends API requests

The configuration is configs/study/proofflowbench-study.toml. Every output
directory gets a manifest (configuration, release and source hashes, the
subset), the rows as gzipped JSON lines, a summary and a README.

``dry-run`` runs every design call and every execution of one condition per
presentation with the oracle designer and the prompt-only solver, checks that
every certified run and every oracle design succeeds, and estimates the cost
of the grid from the measured prompt sizes. ``reinforce`` runs the outcome-only
learner on the family units. ``go`` sends real requests through an
append-only cache and a hard cap; it refuses to start without ``--budget`` and
an OpenRouter key, and it is never run by the dry run or the tests.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import statistics as st
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from proofflow.dataset import DATASETS, ROOT as RELEASE, by_id  # noqa: E402
from proofflow.study import reinforce as R  # noqa: E402
from proofflow.study.run import (CheckCondition, DesignCondition, ExecutionCondition, best_planner,  # noqa: E402
                                 dry_checks, dry_run, estimate, load_config, model, read_cache, run_design,
                                 run_design_check, run_execution, study_conditions, units)

CONFIG = ROOT / 'configs' / 'study' / 'proofflowbench-study.toml'
RESULTS = ROOT / 'experiments' / 'results'


def manifest(config_path: Path, unit_records, extra=None) -> dict:
    sources = sorted((ROOT / 'src').rglob('*.py'))
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain', 'src', 'configs'], cwd=ROOT,
                                capture_output=True, text=True).stdout.strip())
    return {'generated_at': datetime.now(timezone.utc).isoformat(), 'python': sys.version.split()[0],
            'git_commit': commit, 'source_tree_dirty': dirty,
            'config': str(config_path.relative_to(ROOT)),
            'config_sha256': hashlib.sha256(config_path.read_bytes()).hexdigest(),
            'release_manifests': {d: json.loads((RELEASE / d / 'manifest.json').read_text())['sha256']
                                  for d in DATASETS},
            'subset': {d: [r.id for r in rs] for d, rs in unit_records.items()},
            'source_sha256': hashlib.sha256(b''.join(p.read_bytes() for p in sources)).hexdigest(),
            **(extra or {})}


def write_rows(path: Path, rows) -> None:
    with gzip.open(path, 'wt', encoding='utf-8') as f:
        for r in rows:
            f.write(json.dumps(r, sort_keys=True) + '\n')


def cmd_dry_run(args) -> None:
    config = load_config(args.config)
    unit_records = units(config)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    dry = dry_run(config, unit_records, log=print if args.verbose else (lambda s: None))
    checks = dry_checks(dry)
    summary = {'checks': checks, 'estimate': estimate(config, dry),
               'pilot_estimate': estimate(config, dry, cap=config['parts']['pilot'].get('units')),
               'design_prompt_chars': {p: st.mean(d['prompt_chars'] for d in dry['designs'] if d['presentation'] == p)
                                       for p in sorted({d['presentation'] for d in dry['designs']})},
               'agent_prompt_chars': {p: sum(x['prompt_chars'] for x in dry['executions'] if x['presentation'] == p)
                                      / max(1, sum(x['calls'] for x in dry['executions'] if x['presentation'] == p))
                                      for p in sorted({x['presentation'] for x in dry['executions']})},
               'graphs': graph_table(dry['executions'])}
    write_rows(out / 'designs.jsonl.gz', dry['designs'])
    write_rows(out / 'executions.jsonl.gz', dry['executions'])
    write_rows(out / 'checks.jsonl.gz', dry['checks'])
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    (out / 'manifest.json').write_text(json.dumps(manifest(Path(args.config), unit_records,
                                                           {'model_calls': 0, 'designer': 'oracle (knows the target)',
                                                            'agents': 'prompt-only solver'}), indent=1) + '\n')
    (out / 'README.md').write_text(dry_readme(summary))
    print(dry_readme(summary))
    if any(checks.values()):
        sys.exit('dry run found failures; see summary.json')


def graph_table(executions) -> dict:
    """Per dataset and graph (default presentation rows only): records, runs, solvable runs."""
    out = {}
    for x in executions:
        if x['presentation'] != 'symbolic':
            continue
        v = out.setdefault(x['dataset'], {}).setdefault(x['graph'], {'records': set(), 'runs': 0, 'solvable': 0})
        v['records'].add(x['record'])
        v['runs'] += 1
        v['solvable'] += x['solvable']
    return {d: {g: {'records': len(v['records']), 'runs': v['runs'], 'solvable': v['solvable']}
                for g, v in gs.items()} for d, gs in out.items()}


def dry_readme(s) -> str:
    c, e = s['checks'], s['estimate']
    lines = ['# Offline dry run of the study', '',
             'No model was called. The designer is an oracle that writes the certified answer; the agents are '
             'the prompt-only solver, which reads only the text an agent is shown. These are checks and counts, '
             'never results.', '',
             'Checks: {oracle_designs_not_correct} incorrect oracle designs; {solver_disagrees_with_ground_truth} '
             'executions where the solver disagrees with the symbolic ground truth of the graph; '
             '{certified_runs_unsolved} unsolved certified runs; {check_runs_unsolved} unsolved E4 runs; '
             '{unreadable_prompt_lines} prompt lines the solver could not read.'.format(**c), '',
             '| Block | Conditions | Calls | Paid calls (cache) | Estimate ($) | Worst case ($) |',
             '|---|---:|---:|---:|---:|---:|']
    for b, v in e['blocks'].items():
        lines.append('| {} | {} | {} | {} | {:.2f} | {:.2f} |'.format(b, len(v['conditions']), v['calls'],
                                                                     v['paid_calls'], v['cost_usd'], v['worst_usd']))
    lines.append('| **Total** | | {} | {} | **{:.2f}** | **{:.2f}** |'.format(
        sum(v['calls'] for v in e['blocks'].values()), sum(v['paid_calls'] for v in e['blocks'].values()),
        e['cost_usd'], e['worst_usd']))
    pe = s['pilot_estimate']
    lines += ['', 'Pilot (the same blocks on {} units per dataset): estimate ${:.2f}, worst case ${:.2f}.'.format(
        '2', pe['cost_usd'], pe['worst_usd']),
        '', 'D2 and E4 are priced with `{}` as the best planner until D1 names it. Worst case: every design reply '
        'at its cap, no agent call reused through the cache, every rounds run to its last round.'.format(
            e['assumptions'].get('best_assumed')), '',
        '| Dataset | Graph | Records | Runs | Solvable |', '|---|---|---:|---:|---:|']
    for d, gs in s['graphs'].items():
        for g, v in gs.items():
            lines.append('| {} | {} | {} | {} | {} |'.format(d, g, v['records'], v['runs'], v['solvable']))
    lines += ['', 'Reproduce: `.venv/bin/python experiments/run_study.py dry-run`.']
    return '\n'.join(lines) + '\n'


def _reinforce_job(rid):
    return R.record_rows(by_id()[rid])


def cmd_reinforce(args) -> None:
    config = load_config(args.config)
    unit_records = units(config, config['reinforce']['per_dataset'])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [r.id for d in ('acyclic-family', 'cyclic-family') for r in unit_records[d]]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for rows in pool.map(_reinforce_job, ids, chunksize=1) for row in rows]
    write_rows(out / 'rows.jsonl.gz', rows)
    locked, grid = R.select(rows)
    per_budget = {b: R.select(rows, b)[0] for b in R.BUDGETS}
    main = [R.aggregate(rows, locked, b, d) for d in (None, 'acyclic-family', 'cyclic-family') for b in R.BUDGETS]
    first = R.first_exact_budget(rows, locked)
    same = sum(r['validation_success'] == r['test_success'] for r in rows) / len(rows)
    summary = {'locked_setting': dict(zip(('init', 'lr', 'penalty'), locked)),
               'selection_rule': 'at budget {}: highest mean validation success over the {} family units, ties '
                                 'broken by the smallest mean learned-channel share; no target or test case is '
                                 'used'.format(max(R.BUDGETS), len(ids)),
               'selection_per_budget': {str(b): dict(zip(('init', 'lr', 'penalty'), s)) for b, s in per_budget.items()},
               'validation_equals_test_share': same, 'main': main, 'first_exact_budget': first,
               'never_exact': sum(v is None for v in first.values()), 'grid_at_max_budget': grid}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    (out / 'manifest.json').write_text(json.dumps(manifest(Path(args.config), {
        d: unit_records[d] for d in ('acyclic-family', 'cyclic-family')},
        {'model_calls': 0, 'grid': R.GRID, 'budgets': R.BUDGETS, 'batch': 4,
         'estimator': 'leave-one-out baseline, one update per batch', 'executor': 'symbolic, rounds protocol'}),
        indent=1) + '\n')
    pc = lambda x: '{:.0f}%'.format(100 * x)
    lines = ['# REINFORCE on the release (outcome-only baseline)', '',
             'Symbolic agents, rounds protocol, no model calls. {} family units of the evaluation subset. '
             'Locked setting (init, lr, penalty) = {}, by: {}. Validation and test success coincide on {} of '
             'unit-trials.'.format(len(ids), locked, summary['selection_rule'], pc(same)), '',
             '| Dataset | Budget | Exact | Precision | Recall | Held-out success |', '|---|---:|---:|---:|---:|---:|']
    lines += ['| {} | {} | {} | {} | {} | {} |'.format(r['dataset'], r['budget'], pc(r['exact']), pc(r['precision']),
                                                     pc(r['recall']), pc(r['test_success'])) for r in main]
    lines += ['', 'First budget with exact recovery: ' + ', '.join('{} {}'.format(k, v) for k, v in first.items()),
              '', 'Reproduce: `.venv/bin/python experiments/run_study.py reinforce`.']
    (out / 'README.md').write_text('\n'.join(lines) + '\n')
    print('\n'.join(lines))


def read_rows(path: Path) -> list:
    return [json.loads(l) for l in gzip.open(path, 'rt', encoding='utf-8') if l.strip()]


def cmd_go(args) -> None:  # pragma: no cover - sends paid requests
    import os
    from proofflow.flavor.generative import BudgetExceeded, OpenAICompatibleClient, load_env
    from proofflow.study.run import Budgeted, FreeFirst, JsonlCache, SharedBudget, required_for_best
    if args.budget is None or args.budget <= 0:
        sys.exit('a paid part needs --budget (USD, a hard cap for this part)')
    config = load_config(args.config)
    part = config['parts'][args.part]
    if args.budget > part.get('budget_usd', float('inf')):
        sys.exit('--budget exceeds the cap configured for this part')
    if (ROOT / '.env').exists():
        load_env(str(ROOT / '.env'))
    if not os.environ.get('OPENROUTER_API_KEY'):
        sys.exit('OPENROUTER_API_KEY is not set')
    out = RESULTS / part.get('out', 'study')
    out.mkdir(parents=True, exist_ok=True)
    best = args.best
    best_file = RESULTS / part.get('best_from', part.get('out', 'study')) / 'best.json'
    if best is None and best_file.exists():
        from proofflow.study.run import second_planner
        best = second_planner(config, json.loads(best_file.read_text()))
    designs_dir = RESULTS / part.get('designs_from', part.get('out', 'study'))
    unit_records = units(config)
    g = config['generation']
    budget = SharedBudget(args.budget)
    caches = {}

    def maker(label, reasoning, draw=0):
        """A function returning a fresh client stack for one thread: endpoint, shared
        cache, free endpoint first where there is one, shared budget."""
        m = model(config, label)
        extra = ({'reasoning': {'enabled': False}} if reasoning == 'off'
                 else {'reasoning': {'effort': g['effort']}})
        if g.get('ignore_providers'):
            extra['provider'] = {'ignore': list(g['ignore_providers'])}
        routing = ({'provider': {'ignore': list(g['avoid_providers'])}} if g.get('avoid_providers') else None)
        endpoint = lambda mid, retries=4, timeout=900.0: OpenAICompatibleClient(
            mid, g['base_url'], temperature=g['temperature'], seed=g['seed'], extra=extra, retries=retries,
            timeout=timeout, routing=routing)
        state = {}
        path = out / 'cache.{}.jsonl'.format(label)
        for mid in filter(None, (m['id'], m.get('free_id'))):
            if (mid, reasoning, draw) not in caches:
                caches[(mid, reasoning, draw)] = JsonlCache(endpoint(mid), path, sample_id=draw or None)

        def make():
            paid = caches[(m['id'], reasoning, draw)].view(endpoint(m['id']))
            if m.get('free_id'):
                served = FreeFirst(caches[(m['free_id'], reasoning, draw)].view(endpoint(m['free_id'], 1, 180.0)),
                                   paid, state)
            else:
                served = paid
            return Budgeted(served, budget, tuple(m['prices']))
        return make, m
    blocks = study_conditions(config, part['blocks'], best, cap=part.get('units'))
    if args.only:
        # Run only the conditions whose name contains one of the given strings, so that
        # conditions of one part can run as parallel processes (each writing other files).
        keep = [x for x in args.only.split(',') if x]
        match = lambda name, k: name == k[1:] if k.startswith('=') else k in name   # '=name' matches exactly
        blocks = {b: [c for c in cs if any(match(c.name, k) for k in keep)] for b, cs in blocks.items()}
    if args.out:
        out = RESULTS / args.out
        out.mkdir(parents=True, exist_ok=True)
    stopped = False
    for block, conds in blocks.items():
        for c in conds:
            kind = 'designs' if isinstance(c, DesignCondition) else 'executions'
            path = out / '{}.{}.jsonl.gz'.format(kind, c.name)
            if path.exists():
                errors = sum(1 for r in read_rows(path) if r.get('api_error'))
                if not errors:
                    print('{}: saved, skipped'.format(c.name), flush=True)
                    continue
                # Re-run: every call already paid is replayed from the cache at no cost,
                # only the calls that failed are sent again.
                print('{}: {} rows with a provider error; repairing from the cache'.format(c.name, errors),
                      flush=True)
            before = budget.spent_usd
            try:
                if isinstance(c, DesignCondition):
                    make, m = maker(c.planner, c.reasoning, c.draw)
                    cap = g['max_tokens'][c.reasoning]

                    def designer(r, p, system, prompt, make=make, cap=cap):
                        cl = make()
                        return cl.complete(prompt, system=system, max_tokens=cap), cl.last_usage
                    rows = run_design(c, unit_records, designer, workers=args.workers)
                else:
                    make, m = maker(c.executor, c.reasoning)
                    cap = g['agent_max_tokens'][c.reasoning]
                    if isinstance(c, ExecutionCondition):
                        rows = run_execution(config, c, unit_records, lambda a, f, make=make: make(), m['id'], cap,
                                             workers=args.workers)
                    else:
                        src = designs_dir / 'designs.{}.jsonl.gz'.format(c.design.name)
                        if not src.exists():
                            print('{}: needs {} first, skipped'.format(c.name, c.design.name), flush=True)
                            continue
                        rows = run_design_check(config, c, read_rows(src), unit_records,
                                                lambda a, f, make=make: make(), m['id'], cap)
            except BudgetExceeded as exc:
                print('cap reached in {}: {}; the cache keeps every paid call'.format(c.name, exc), flush=True)
                stopped = True
                break
            except RuntimeError as exc:
                # An endpoint that refuses (a free model at its rate limit, a provider error
                # left after retries): the condition is not saved; a rerun resumes from the cache.
                print('{}: not completed ({}); rerun the part to resume from the cache'.format(
                    c.name, str(exc)[:200]), flush=True)
                continue
            write_rows(path, rows)
            errors = sum(1 for r in rows if r.get('api_error'))
            print('{}: ${:.4f} (part total ${:.4f}){}'.format(
                c.name, budget.spent_usd - before, budget.spent_usd,
                '; {} rows with a provider error, rerun to repair'.format(errors) if errors else ''), flush=True)
        if stopped:
            break
    d1 = study_conditions(config, ['D1'], cap=part.get('units'))['D1']
    need = required_for_best(config, d1)
    saved = [c for c in d1 if (out / 'designs.{}.jsonl.gz'.format(c.name)).exists()]
    if 'D1' in part['blocks'] and all(c in saved for c in need) and not (out / 'best.json').exists():
        rows = [r for c in saved for r in read_rows(out / 'designs.{}.jsonl.gz'.format(c.name))]
        (out / 'best.json').write_text(json.dumps(best_planner(config, rows), indent=1) + '\n')
    prior = json.loads((out / 'manifest.json').read_text()) if (out / 'manifest.json').exists() else {}
    runs = prior.get('runs', []) + [{'part': args.part, 'budget_usd': args.budget, 'spent_usd': budget.spent_usd,
                                     'stopped_at_cap': stopped, 'workers': args.workers,
                                     'at': datetime.now(timezone.utc).isoformat()}]
    (out / 'manifest.json').write_text(json.dumps(manifest(Path(args.config), unit_records, {
        'units_cap': part.get('units'), 'runs': runs,
        'conditions': {b: [c.name for c in cs] for b, cs in blocks.items()}}), indent=1) + '\n')
    report_part(config, out)


def report_part(config, out: Path) -> dict:
    """The D3/D10/D12 checks of a part folder, from its saved rows (also offline, after the fact)."""
    from proofflow.study.run import part_report
    designs = [r for f in sorted(out.glob('designs.*.jsonl.gz')) for r in read_rows(f)]
    executions = [r for f in sorted(out.glob('executions.*.jsonl.gz')) for r in read_rows(f)]
    dry = None
    d = RESULTS / 'study-dry-run'
    if (d / 'designs.jsonl.gz').exists():
        dry = {k: read_rows(d / '{}.jsonl.gz'.format(k)) for k in ('designs', 'executions', 'checks')}
    report = part_report(config, designs, executions, dry)
    (out / 'report.json').write_text(json.dumps(report, indent=1) + '\n')
    print('\n'.join(report['flags']) or 'no check flagged')
    if 'estimate_usd' in report:
        print('re-estimated study: ${:.2f} (worst ${:.2f}); proposed ceiling ${:.2f}'.format(
            report['estimate_usd'], report['estimate_worst_usd'], report['ceiling_usd']))
    return report


def _reinforce_locked(job):
    rid, setting, budgets, seed = job
    from proofflow.study import reinforce as R
    record = by_id()[rid]
    family, split = R.family_of(record)
    return [R.trial(record, family, split, *setting, b, seed) for b in budgets]


def cmd_reinforce_scale(args) -> None:
    """The REINFORCE learner at scale: the setting locked by the validation-only
    selection of ``reinforce`` (its summary.json), run on every family record of the
    release, at budgets up to 4,096 executions, with several seeds. CPU only."""
    config = load_config(args.config)
    locked = json.loads((RESULTS / 'study-reinforce' / 'summary.json').read_text())['locked_setting']
    setting = (locked['init'], locked['lr'], locked['penalty'])
    budgets = tuple(int(b) for b in args.budgets.split(','))
    seeds = tuple(range(args.seeds))
    recs = [r.id for d in ('acyclic-family', 'cyclic-family') for r in units(config, 120)[d]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(rid, setting, budgets, s) for s in seeds for rid in recs]
    # largest teams first, so the pool does not end on one long job
    jobs.sort(key=lambda j: -by_id()[j[0]].agents)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(_reinforce_locked, jobs, chunksize=1)):
            rows += [dict(r, seed=j) for r, j in zip(part, [jobs[i][3]] * len(part))]
            if (i + 1) % 40 == 0:
                print('{} of {} record-seeds'.format(i + 1, len(jobs)), flush=True)
    write_rows(out / 'rows.jsonl.gz', rows)
    (out / 'manifest.json').write_text(json.dumps(manifest(Path(args.config), {
        d: units(config, 120)[d] for d in ('acyclic-family', 'cyclic-family')},
        {'model_calls': 0, 'setting': dict(zip(('init', 'lr', 'penalty'), setting)),
         'setting_from': 'experiments/results/study-reinforce/summary.json (validation-only selection)',
         'budgets': budgets, 'seeds': seeds, 'executor': 'symbolic, rounds protocol'}), indent=1) + '\n')
    print('wrote', len(rows), 'rows to', out)


def _agentprune_job(rid):
    from proofflow.study import agentprune_study as A
    return A.record_rows(by_id()[rid])


def _agentprune_locked(job):
    rid, setting, budgets, seed = job
    from proofflow.study import agentprune_study as A
    from proofflow.study import reinforce as R
    record = by_id()[rid]
    family, split = R.family_of(record)
    return [A.trial(record, family, split, *setting, b, seed) for b in budgets]


def cmd_agentprune(args) -> None:
    """The AgentPrune-style learner, selected exactly as REINFORCE was: every grid
    setting at budgets 16-256 on the same family units, the setting locked by
    validation success alone. CPU only."""
    from proofflow.study import agentprune_study as A
    config = load_config(args.config)
    unit_records = units(config, config['reinforce']['per_dataset'])
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ids = [r.id for d in ('acyclic-family', 'cyclic-family') for r in unit_records[d]]
    ids.sort(key=lambda i: -by_id()[i].agents)
    with ProcessPoolExecutor(args.workers) as pool:
        rows = [row for rows in pool.map(_agentprune_job, ids, chunksize=1) for row in rows]
    write_rows(out / 'rows.jsonl.gz', rows)
    locked, grid = A.select(rows)
    summary = {'locked_setting': dict(zip(('lr', 'l2', 'ratio'), locked)), 'init': A.INIT, 'rank': A.RANK,
               'selection_rule': 'at budget {}: highest mean validation success over the {} family units, ties '
                                 'broken by the smallest mean learned-channel share; no target or test case is '
                                 'used'.format(max(A.BUDGETS), len(ids)),
               'main': [A.aggregate(rows, locked, b, d) for d in (None, 'acyclic-family', 'cyclic-family')
                        for b in A.BUDGETS], 'grid_at_max_budget': grid}
    (out / 'summary.json').write_text(json.dumps(summary, indent=1) + '\n')
    (out / 'manifest.json').write_text(json.dumps(manifest(Path(args.config), {
        d: unit_records[d] for d in ('acyclic-family', 'cyclic-family')},
        {'model_calls': 0, 'grid': A.GRID, 'budgets': A.BUDGETS, 'batch': 4, 'init': A.INIT, 'rank': A.RANK,
         'executor': 'symbolic, rounds protocol'}), indent=1) + '\n')
    print('locked', locked, 'wrote', len(rows), 'rows to', out)


def cmd_agentprune_scale(args) -> None:
    """The AgentPrune-style learner at scale, with the setting locked by ``agentprune``,
    on every family record at the budgets and seeds of ``reinforce-scale``. CPU only."""
    config = load_config(args.config)
    locked = json.loads((RESULTS / 'study-agentprune' / 'summary.json').read_text())['locked_setting']
    setting = (locked['lr'], locked['l2'], locked['ratio'])
    budgets = tuple(int(b) for b in args.budgets.split(','))
    seeds = tuple(range(args.seeds))
    recs = [r.id for d in ('acyclic-family', 'cyclic-family') for r in units(config, 120)[d]]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(rid, setting, budgets, s) for s in seeds for rid in recs]
    jobs.sort(key=lambda j: -by_id()[j[0]].agents)
    rows = []
    with ProcessPoolExecutor(args.workers) as pool:
        for i, part in enumerate(pool.map(_agentprune_locked, jobs, chunksize=1)):
            rows += [dict(r, seed=jobs[i][3]) for r in part]
            if (i + 1) % 40 == 0:
                print('{} of {} record-seeds'.format(i + 1, len(jobs)), flush=True)
    write_rows(out / 'rows.jsonl.gz', rows)
    (out / 'manifest.json').write_text(json.dumps(manifest(Path(args.config), {
        d: units(config, 120)[d] for d in ('acyclic-family', 'cyclic-family')},
        {'model_calls': 0, 'setting': locked,
         'setting_from': 'experiments/results/study-agentprune/summary.json (validation-only selection)',
         'budgets': budgets, 'seeds': seeds, 'executor': 'symbolic, rounds protocol'}), indent=1) + '\n')
    print('wrote', len(rows), 'rows to', out)


def cmd_seed(args) -> None:
    """Copy every paid call of earlier run folders into a part's caches, so an identical
    request (same prompt, cap and request settings) is replayed, never paid again.
    Entries are appended unchanged (their usage and envelope stay those of the call);
    a cache file ``cache.<label>.jsonl`` or ``cache.probe-<label>.jsonl`` goes to the
    target's ``cache.<label>.jsonl``. Nothing is sent."""
    config = load_config(args.config)
    target = RESULTS / config['parts'][args.part].get('out', 'study')
    target.mkdir(parents=True, exist_ok=True)
    labels = {m['label'] for m in config['models']}
    for src in args.sources:
        for f in sorted({p.with_name(p.name.removesuffix('.gz')) for p in (RESULTS / src).glob('cache.*.jsonl*')}):
            label = f.name[len('cache.'):-len('.jsonl')]
            label = label[len('probe-'):] if label.startswith('probe-') else label
            if label not in labels:
                continue
            dest = target / 'cache.{}.jsonl'.format(label)
            have = {json.loads(l)['key'] for l in read_cache(dest).splitlines() if l.strip()}
            new = [l for l in read_cache(f).splitlines() if l.strip() and json.loads(l)['key'] not in have]
            with dest.open('a', encoding='utf-8') as out:
                for l in new:
                    out.write(l + '\n')
            print('{} -> {}: {} entries added'.format(f.relative_to(RESULTS), dest.relative_to(RESULTS), len(new)))


def cmd_models(args) -> None:
    """D10: check the configured models against OpenRouter's public model list (free, no key)."""
    import urllib.request
    from proofflow.study.run import check_models
    config = load_config(args.config)
    with urllib.request.urlopen('https://openrouter.ai/api/v1/models', timeout=60) as r:
        listing = json.loads(r.read().decode('utf-8'))['data']
    result = check_models(config, listing)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / 'models.json').write_text(json.dumps({'read_at': datetime.now(timezone.utc).isoformat(),
                                                 'source': 'https://openrouter.ai/api/v1/models',
                                                 'check': result}, indent=1) + '\n')
    for label, row in result.items():
        print(label, 'ok' if row['ok'] else 'CHECK', row)
    if not all(r['ok'] for r in result.values()):
        sys.exit('some configured model does not match the provider list')


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--config', default=str(CONFIG))
    sub = p.add_subparsers(dest='command', required=True)
    d = sub.add_parser('dry-run')
    d.add_argument('--out', default=str(RESULTS / 'study-dry-run'))
    d.add_argument('--verbose', action='store_true')
    r = sub.add_parser('reinforce')
    r.add_argument('--out', default=str(RESULTS / 'study-reinforce'))
    r.add_argument('--workers', type=int, default=None)
    g = sub.add_parser('go')
    g.add_argument('--part', required=True)
    g.add_argument('--budget', type=float)
    g.add_argument('--best', help='the best planner of D1, if not read from best.json')
    g.add_argument('--workers', type=int, default=16, help='calls in flight at once')
    g.add_argument('--only', help='comma-separated substrings: run only the conditions whose name contains one')
    g.add_argument('--out', help='another folder under experiments/results/ (its own caches), for a parallel process')
    rs = sub.add_parser('reinforce-scale')
    rs.add_argument('--out', default=str(RESULTS / 'study-reinforce-scale'))
    rs.add_argument('--budgets', default='16,64,256,1024,4096')
    rs.add_argument('--seeds', type=int, default=3)
    rs.add_argument('--workers', type=int, default=None)
    ap_ = sub.add_parser('agentprune')
    ap_.add_argument('--out', default=str(RESULTS / 'study-agentprune'))
    ap_.add_argument('--workers', type=int, default=None)
    aps = sub.add_parser('agentprune-scale')
    aps.add_argument('--out', default=str(RESULTS / 'study-agentprune-scale'))
    aps.add_argument('--budgets', default='16,64,256,1024,4096')
    aps.add_argument('--seeds', type=int, default=3)
    aps.add_argument('--workers', type=int, default=None)
    sd = sub.add_parser('seed')
    sd.add_argument('--part', required=True)
    sd.add_argument('sources', nargs='+', help='run folders under experiments/results/')
    m = sub.add_parser('models')
    m.add_argument('--out', default=str(RESULTS / 'study-models'))
    args = p.parse_args()
    {'dry-run': cmd_dry_run, 'reinforce': cmd_reinforce, 'go': cmd_go, 'models': cmd_models,
     'seed': cmd_seed, 'reinforce-scale': cmd_reinforce_scale, 'agentprune': cmd_agentprune,
     'agentprune-scale': cmd_agentprune_scale}[args.command](args)


if __name__ == '__main__':
    main()
