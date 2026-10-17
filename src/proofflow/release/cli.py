"""``proofflow release``: build, name, verify and document the four datasets.

    proofflow release build   --config configs/release/proofflowbench.json --out benchmark/datasets
    proofflow release export  --root benchmark/datasets --batch 10      # prompts answered offline
    proofflow release check   --root benchmark/datasets --responses benchmark/datasets/naming/responses/batch-000.json
    proofflow release import  --root benchmark/datasets [--namer "<who>"]
    proofflow release compile --root benchmark/datasets --model deepseek/deepseek-v4-flash --budget-usd 2   # paid
    proofflow release verify  --root benchmark/datasets [--recertify]
    proofflow release docs    --root benchmark/datasets --out docs/datasets

``build`` takes the flavor directives named in the config, or ``--flavor``.
``export`` writes one JSON-lines file of prompts per batch under
``<root>/naming/prompts``; each is answered offline into
``<root>/naming/responses/batch-NNN.json`` as ``{"<record id>": {reply}, ...}``,
``check`` validates one answers file, and ``import`` adds the presentations
of every valid reply to its record. ``compile`` does the same through a
language model (OpenAI-compatible endpoint, key in ``.env``), capped and
cached.
"""
from __future__ import annotations

import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .build import DATASETS, ReleaseConfig, build, read_records, refresh_manifests, write, write_records
from .directives import FlavorDirectives


def add_parser(sub) -> None:
    p = sub.add_parser('release', help='build, name, verify and document the four task datasets')
    rs = p.add_subparsers(dest='release_cmd', required=True)
    b = rs.add_parser('build', help='generate, certify and select the four datasets')
    b.add_argument('--config', required=True)
    b.add_argument('--out', required=True)
    b.add_argument('--flavor', help='flavor directives JSON (default: the one the config names)')
    b.add_argument('--workers', type=int, default=1)
    b.set_defaults(func=cmd_build)
    e = rs.add_parser('export', help='write naming prompts in batches, to be answered offline')
    e.add_argument('--root', required=True)
    e.add_argument('--batch', type=int, default=10)
    e.add_argument('--all', action='store_true', help='also records that already have presentations')
    e.set_defaults(func=cmd_export)
    c = rs.add_parser('check', help='validate one answers file; writes nothing')
    c.add_argument('--root', required=True)
    c.add_argument('--responses', required=True)
    c.add_argument('--workers', type=int, default=4)
    c.set_defaults(func=cmd_check)
    i = rs.add_parser('import', help='add the presentations of every valid answer to its record')
    i.add_argument('--root', required=True)
    i.add_argument('--namer', help='optional provenance note stored with each presentations block')
    i.add_argument('--workers', type=int, default=4)
    i.set_defaults(func=cmd_import)
    m = rs.add_parser('compile', help='name records through a language model (paid)')
    m.add_argument('--root', required=True)
    m.add_argument('--model', required=True)
    m.add_argument('--base-url', default='https://openrouter.ai/api/v1')
    m.add_argument('--budget-usd', type=float, required=True)
    m.add_argument('--env', default='.env')
    m.add_argument('--all', action='store_true', help='rename records that already have presentations')
    m.set_defaults(func=cmd_compile)
    v = rs.add_parser('verify', help='hashes, counts, disjointness and presentations; --recertify recomputes targets')
    v.add_argument('--root', required=True)
    v.add_argument('--recertify', action='store_true')
    v.add_argument('--workers', type=int, default=4)
    v.set_defaults(func=cmd_verify)
    d = rs.add_parser('docs', help='write the dataset documentation (Markdown) from the records')
    d.add_argument('--root', required=True)
    d.add_argument('--out', required=True)
    d.set_defaults(func=cmd_docs)


def _directives(root: Path) -> FlavorDirectives:
    release = json.loads((Path(root) / 'release.json').read_text())
    return FlavorDirectives.from_document(release['directives'])


def cmd_build(args) -> int:
    config = ReleaseConfig.load(args.config)
    directives = FlavorDirectives.load(args.flavor or config.directives)
    result = build(config, directives, workers=args.workers,
                   progress=lambda d, a: print(d, json.dumps(a), flush=True))
    release = write(result, Path(args.out))
    print(json.dumps(release['disjointness'], indent=1))
    return 0 if release['disjointness']['disjoint'] else 1


def cmd_export(args) -> int:
    from ..generation.families import FamilySpec
    from .presentations import naming_prompt
    root = Path(args.root)
    directives = _directives(root)
    out = root / 'naming' / 'prompts'
    out.mkdir(parents=True, exist_ok=True)
    for old in out.glob('batch-*.jsonl'):
        old.unlink()
    items = []
    for dataset in DATASETS:
        for r in read_records(root, dataset):
            if r.get('presentations') and not args.all:
                continue
            prompt, _ = naming_prompt(FamilySpec.from_document(r['specification']), directives, r.get('domain'))
            items.append({'id': r['id'], 'dataset': dataset, 'domain': r.get('domain'), 'prompt': prompt})
    for k in range(0, len(items), args.batch):
        path = out / 'batch-{:03d}.jsonl'.format(k // args.batch)
        path.write_text(''.join(json.dumps(x, ensure_ascii=False) + '\n' for x in items[k:k + args.batch]))
    print('{} prompts in {} batches under {}'.format(len(items), -(-len(items) // args.batch), out))
    return 0


def _job(job):
    from .presentations import PresentationError, compile_reply
    record, reply, namer, directives_doc = job
    try:
        return record['id'], compile_reply(record, reply, namer, FlavorDirectives.from_document(directives_doc)), None
    except PresentationError as exc:
        return record['id'], None, str(exc)


def _records(root: Path) -> dict:
    return {r['id']: (d, r) for d in DATASETS for r in read_records(root, d)}


def _run(jobs, workers):
    if workers > 1:
        with ProcessPoolExecutor(workers) as pool:
            return list(pool.map(_job, jobs, chunksize=1))
    return list(map(_job, jobs))


def cmd_check(args) -> int:
    root = Path(args.root)
    directives = _directives(root).to_document()
    answers = json.loads(Path(args.responses).read_text())
    records = _records(root)
    unknown = sorted(set(answers) - set(records))
    jobs = [(records[i][1], a, None, directives) for i, a in answers.items() if i in records]
    bad = {i: e for i, _, e in _run(jobs, args.workers) if e}
    for i in unknown:
        bad[i] = 'unknown record id'
    print('{}/{} valid'.format(len(answers) - len(bad), len(answers)))
    for i, e in sorted(bad.items()):
        print('FAIL {}: {}'.format(i, e))
    return 0 if not bad else 1


def cmd_import(args) -> int:
    root = Path(args.root)
    directives = _directives(root).to_document()
    answers = {}
    for path in sorted((root / 'naming' / 'responses').glob('*.json')):
        answers.update(json.loads(path.read_text()))
    records = _records(root)
    jobs = [(records[i][1], a, args.namer, directives) for i, a in answers.items() if i in records]
    results = _run(jobs, args.workers)
    failures = {i: e for i, _, e in results if e}
    blocks = {i: b for i, b, _ in results if b}
    for dataset in DATASETS:
        rs = read_records(root, dataset)
        for r in rs:
            if r['id'] in blocks:
                r['presentations'] = blocks[r['id']]
        write_records(root, dataset, rs)
    missing = sorted(i for i, (_, r) in records.items() if i not in blocks and not r.get('presentations'))
    (root / 'naming').mkdir(exist_ok=True)
    (root / 'naming' / 'failures.json').write_text(json.dumps(
        {'rejected': failures, 'unnamed': missing}, indent=1, sort_keys=True) + '\n')
    refresh_manifests(root)
    print('named {}, rejected {}, still unnamed {}'.format(len(blocks), len(failures), len(missing)))
    return 0 if not failures and not missing else 1


def cmd_compile(args) -> int:
    from ..flavor.generative import BudgetClient, BudgetExceeded, CachingClient, OpenAICompatibleClient, load_env
    from .presentations import PresentationCompiler, PresentationError
    root = Path(args.root)
    load_env(args.env)
    inner = OpenAICompatibleClient(model=args.model, base_url=args.base_url, seed=0)
    cache = root / 'naming' / 'cache.{}.json'.format(args.model.replace('/', '_'))
    cache.parent.mkdir(parents=True, exist_ok=True)
    client = BudgetClient(CachingClient(inner, str(cache)), args.budget_usd)
    compiler = PresentationCompiler(client, args.model, _directives(root))
    failures, named = {}, 0
    for dataset in DATASETS:
        rs = read_records(root, dataset)
        stop = False
        for r in rs:
            if r.get('presentations') and not args.all:
                continue
            try:
                r['presentations'] = compiler.compile(r)
                named += 1
            except BudgetExceeded as exc:
                print('budget reached:', exc)
                stop = True
                break
            except PresentationError as exc:
                failures[r['id']] = str(exc)
        write_records(root, dataset, rs)
        if stop:
            break
    refresh_manifests(root)
    print('named {}, failed {}'.format(named, len(failures)))
    return 0 if not failures else 1


def cmd_verify(args) -> int:
    from .verify import verify
    report = verify(Path(args.root), recertify=args.recertify, workers=args.workers)
    print(json.dumps(report, indent=1))
    return 0 if report['ok'] else 1


def cmd_docs(args) -> int:
    from .docs import write_docs
    paths = write_docs(Path(args.root), Path(args.out))
    print('\n'.join(map(str, paths)))
    return 0
