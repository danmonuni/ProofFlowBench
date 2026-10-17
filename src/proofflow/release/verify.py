"""Check a release: integrity always, certification and presentations on request.

Always: every file's SHA-256 and record count match its manifest; ids are
unique, prefixed by dataset and numbered; every record has a presentations
block with all four views; the four datasets share no structure key,
generator draw or id. With ``recertify``: every stored target is recomputed
from its specification (family: exhaustive certification, invariant X*_Omega
and the description graph; instance: single-case certification and X*(A)),
and every stored naming is re-applied and re-checked (renamed recertification
and exact round trip), so the presentations are proved, not trusted.
"""
from __future__ import annotations

import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .presentations import PRESENTATIONS
from .build import DATASETS, PREFIX, disjointness, parse_dataset, read_records, records_path


def _recertify(record) -> list:
    from ..bench.execution import execution_graph, schedule_invariance
    from ..generation.families import FamilySpec, _compile, certify, check_case
    from .build import _graph
    from .directives import FlavorDirectives
    from .presentations import PresentationError, compile_reply
    from .structure import description_graph
    problems = []
    spec = FamilySpec.from_document(record['specification'])
    cyclic = record['row'] == 'cyclic'
    stored = {tuple(e) for e in record['targets']['channels']}
    if record['kind'] == 'family':
        family = certify(spec, allow_revisits=cyclic)
        if set(family.certificate.channels) != stored:
            problems.append('channels differ from recertification')
        if _graph(schedule_invariance(family).graph) != record['targets']['execution_graph']:
            problems.append('execution graph differs')
        if set(description_graph(spec)) != stored:
            problems.append('description graph no longer equals E*_Omega')
    else:
        req, _, _ = check_case(spec, record['case']['mask'], allow_revisits=cyclic)
        if set(req.channels) != stored:
            problems.append('case channels differ from recertification')
        graph = execution_graph(_compile(spec, spec.episode(record['case']['mask'])))
        if _graph(graph) != record['targets']['execution_graph']:
            problems.append('case execution graph differs')
    block = record.get('presentations')
    if block:
        try:
            again = compile_reply(record, block['response'], block.get('namer'),
                                  FlavorDirectives.from_document(record['_directives']))
            if again['views'] != block['views'] or again['mapping'] != block['mapping']:
                problems.append('stored presentations differ from re-applying the naming')
        except PresentationError as exc:
            problems.append('naming no longer valid: {}'.format(exc))
    return [(record['id'], p) for p in problems]


def verify(root: Path, recertify: bool = False, workers: int = 1) -> dict:
    root = Path(root)
    errors = []
    release = json.loads((root / 'release.json').read_text())
    counts = {}
    narrated = 0
    for dataset in DATASETS:
        manifest = json.loads((root / dataset / 'manifest.json').read_text())
        path = records_path(root, dataset)
        if hashlib.sha256(path.read_bytes()).hexdigest() != manifest['sha256']:
            errors.append('{}: sha256 does not match the manifest'.format(dataset))
        rs = read_records(root, dataset)
        counts[dataset] = len(rs)
        if len(rs) != manifest['records']:
            errors.append('{}: {} records, manifest says {}'.format(dataset, len(rs), manifest['records']))
        ids = [r['id'] for r in rs]
        if len(set(ids)) != len(ids):
            errors.append('{}: duplicate ids'.format(dataset))
        expected = ['{}-{:03d}'.format(PREFIX[dataset], k) for k in range(1, len(rs) + 1)]
        if ids != expected:
            errors.append('{}: ids are not {}-001..{:03d} in order'.format(dataset, PREFIX[dataset], len(rs)))
        row, kind = parse_dataset(dataset)
        for r in rs:
            if (r['dataset'], r['row'], r['kind']) != (dataset, row, kind):
                errors.append('{}: wrong dataset, row or kind'.format(r['id']))
            block = r.get('presentations')
            if not block or set(block.get('views', {})) != set(PRESENTATIONS):
                errors.append('{}: missing presentations'.format(r['id']))
            if r.get('narrative'):
                # The free-prose narrative: its form, and its accepted reconstruction
                # re-compared with the logic (it has no parser).
                from ..dataset import Record
                from .narratives import verify_narrative
                errors += ['{}: narrative: {}'.format(r['id'], p) for p in verify_narrative(Record(r))]
                narrated = narrated + 1
    counts['narratives'] = narrated
    dis = disjointness(root)
    if not dis['disjoint']:
        errors.append('datasets are not disjoint: {}'.format(dis))
    report = {'ok': not errors, 'records': counts, 'disjoint': dis['disjoint'], 'errors': errors[:50]}
    if recertify:
        jobs = []
        for dataset in DATASETS:
            for r in read_records(root, dataset):
                r['_directives'] = release['directives']
                jobs.append(r)
        if workers > 1:
            with ProcessPoolExecutor(workers) as pool:
                found = [p for ps in pool.map(_recertify, jobs, chunksize=2) for p in ps]
        else:
            found = [p for r in jobs for p in _recertify(r)]
        report['recertified'] = len(jobs)
        report['recertification_errors'] = ['{}: {}'.format(i, p) for i, p in found][:50]
        report['ok'] = report['ok'] and not found
    return report
