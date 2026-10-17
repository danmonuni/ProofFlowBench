"""Build a release: four disjoint datasets, one per task.

A release config states, as data, how many records each dataset holds, from
which disjoint block of generator seeds each draws, and the case-space
parameters; an optional flavor-directives file states how the families are to
be framed (:mod:`proofflow.release.directives`). :func:`build` then

1. draws candidates per dataset, ``(motif, seed, track)`` over the dataset's
   own seed block, so no two datasets share a generator draw;
2. certifies each candidate for its task (below) and records why it fails;
3. drops every candidate whose :func:`~proofflow.release.structure.structure_key`
   was already admitted, in this dataset or an earlier one, so the datasets are
   disjoint up to renaming and no dataset repeats a team;
4. selects ``per_dataset`` records stratified over motif x track x team-size
   bin, in an order fixed by ``sha256(salt:id)``;
5. assigns each record a domain from the directives, balanced per dataset.

The four tasks and what admission requires:

``acyclic-family`` / ``cyclic-family`` (ahead of time)
    A channel-invariant family, certified exhaustively over its case space
    Omega, with an invariant execution graph X*_Omega, an acyclic (resp.
    cyclic) E*_Omega, and ``description_graph == E*_Omega``: the skills and
    the data placement alone determine the target, so the family serves both
    the skills-only and the case-space information levels.
``acyclic-instance`` / ``cyclic-instance`` (per request)
    One case, certified on its own (unique producers, one proof, the four
    audits, an oracle run at the bound, a valid X*(A)), with an acyclic
    (resp. cyclic) E*(A). On the ``choice`` track the alternative evidence of
    a slot is held by different agents (``spread``), so the generated family
    is *not* invariant and the case decides which channels are needed;
    admission then requires the chosen case to be ``case_dependent``.

Records carry no presentations until a naming is imported or compiled
(:mod:`proofflow.release.presentations`); :func:`write` keeps any that exist.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import random
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Optional, Tuple

from ..bench.execution import ScheduleDomainError, execution_graph, schedule_invariance
from ..generation.families import (FamilySpec, FamilyViolation, _compile, _exact, certify, check_case,
                                   family_from_shape)
from ..generation.shapes import SCALED_CATALOGUE
from .directives import FlavorDirectives
from .structure import description_graph, is_acyclic, skeleton, structure_key

CONFIG_VERSION = 'release-config-v1'
RECORD_VERSION = 'record-v1'
DATASETS = ('acyclic-instance', 'acyclic-family', 'cyclic-instance', 'cyclic-family')
PREFIX = {'acyclic-instance': 'ai', 'acyclic-family': 'af', 'cyclic-instance': 'ci', 'cyclic-family': 'cf'}
TRACKS = ('noise', 'choice')
BINS = (('2-4', 2, 4), ('5-8', 5, 8), ('9+', 9, 10 ** 6))


def size_bin(agents: int) -> str:
    return next(label for label, lo, hi in BINS if lo <= agents <= hi)


def parse_dataset(name: str) -> Tuple[str, str]:
    """``'cyclic-family'`` -> ``('cyclic', 'family')``."""
    row, kind = name.split('-')
    return row, kind


@dataclass(frozen=True)
class ReleaseConfig:
    name: str = 'proofflowbench'
    per_dataset: int = 120
    seeds: int = 40
    seed_bases: Mapping[str, int] = field(default_factory=lambda: {
        'acyclic-instance': 100000, 'acyclic-family': 200000, 'cyclic-instance': 300000, 'cyclic-family': 400000})
    motifs: Tuple[str, ...] = ('chain', 'conjunction', 'fork', 'random', 'shared')
    optional_facts: int = 4
    alternatives: int = 2
    choice_slots: int = 3
    salt: str = 'proofflowbench'
    directives: Optional[str] = None
    version: str = CONFIG_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, 'seed_bases', dict(self.seed_bases))
        object.__setattr__(self, 'motifs', tuple(self.motifs))
        if self.version != CONFIG_VERSION:
            raise ValueError('unsupported release config version')
        if set(self.seed_bases) != set(DATASETS):
            raise ValueError('seed_bases needs one base per dataset: {}'.format(DATASETS))
        bases = sorted(self.seed_bases.values())
        if any(b - a < self.seeds for a, b in zip(bases, bases[1:])):
            raise ValueError('seed blocks overlap: bases must be at least `seeds` apart')
        unknown = set(self.motifs) - set(SCALED_CATALOGUE)
        if unknown:
            raise ValueError('unknown motifs {}'.format(sorted(unknown)))

    @classmethod
    def load(cls, path) -> 'ReleaseConfig':
        return cls(**json.loads(Path(path).read_text()))

    def to_document(self) -> dict:
        d = asdict(self)
        d['motifs'] = list(self.motifs)
        return d


# -- candidates -----------------------------------------------------------------


def _graph(x) -> dict:
    name = lambda v: '{}#{}'.format(v[0], v[1])
    return {'nodes': sorted(map(name, x.nodes)), 'edges': sorted([name(a), name(b)] for a, b in x.edges),
            'acceptance': name(x.acceptance) if x.acceptance else None}


def _spec(config: ReleaseConfig, dataset: str, motif: str, seed: int, track: str) -> FamilySpec:
    row, kind = parse_dataset(dataset)
    shape = SCALED_CATALOGUE[motif](random.Random(seed))
    return family_from_shape(shape, seed, optional_facts=config.optional_facts,
                             alternatives=config.alternatives if track == 'choice' else 0,
                             choice_slots=config.choice_slots, revisit=row == 'cyclic',
                             spread=kind == 'instance' and track == 'choice')


def _family_record(spec: FamilySpec, cyclic: bool) -> dict:
    family = certify(spec, allow_revisits=cyclic)
    channels = family.certificate.channels
    if not channels:
        raise FamilyViolation('empty channel graph: one agent answers alone')
    if family.certificate.single_pass == cyclic:
        raise FamilyViolation('wrong row: E* is {}'.format('acyclic' if cyclic else 'cyclic'))
    schedule = schedule_invariance(family)
    if not schedule.invariant:
        raise FamilyViolation('execution graph differs across Omega')
    described = description_graph(spec)
    if described != channels:
        raise FamilyViolation('the skills alone do not determine E*_Omega')
    return {'certificate': family.certificate.to_document(),
            'targets': {'channels': sorted(map(list, channels)), 'execution_graph': _graph(schedule.graph),
                        'min_messages': family.certificate.min_messages,
                        'max_messages': family.certificate.max_messages,
                        'visits': len(schedule.graph.nodes), 'description_graph': sorted(map(list, described)),
                        'description_determined': True}}


def _light(spec: FamilySpec, mask: int, cyclic: bool):
    """E*(A) of one case without the audits, or None outside the fragment."""
    try:
        return frozenset(_exact(_compile(spec, spec.episode(mask)), allow_revisits=True).channels)
    except (FamilyViolation, ValueError):
        return None


def _instance_record(spec: FamilySpec, cyclic: bool, seed: int, track: str) -> dict:
    masks = list(range(spec.size))
    random.Random(seed).shuffle(masks)
    light = {m: _light(spec, m, cyclic) for m in masks}
    admissible = {m: c for m, c in light.items() if c is not None}
    reasons = Counter()
    for mask in masks:
        channels = admissible.get(mask)
        if channels is None:
            reasons['case outside the unique-producer fragment'] += 1
            continue
        if not channels:
            reasons['empty channel graph'] += 1
            continue
        if is_acyclic(channels) == cyclic:
            reasons['wrong row'] += 1
            continue
        dependent = any(c != channels for c in admissible.values())
        if track == 'choice' and not dependent:
            reasons['case does not change the channels'] += 1
            continue
        try:
            req, _, messages = check_case(spec, mask, allow_revisits=cyclic)
            episode = spec.episode(mask)
            graph = execution_graph(_compile(spec, episode))
        except ScheduleDomainError:
            reasons['no valid lower-bound schedule'] += 1
            continue
        except (FamilyViolation, ValueError):
            reasons['case fails certification'] += 1
            continue
        described = description_graph(spec)
        return {'case': {'mask': mask, 'episode_id': episode.episode_id,
                         'abox': sorted(map(str, episode.abox)), 'query': str(episode.query)},
                'certificate': {'scope': 'single-case', 'compiler': 'el-forward-v1',
                                'family_id': spec.fingerprint, 'single_pass': not cyclic,
                                'admissible_cases_of_generated_family': len(admissible),
                                'distinct_channel_sets_over_cases': len(set(admissible.values()))},
                'targets': {'channels': sorted(map(list, req.channels)), 'execution_graph': _graph(graph),
                            'min_messages': messages, 'max_messages': messages, 'visits': len(graph.nodes),
                            'description_graph': sorted(map(list, described)), 'case_dependent': dependent}}
    top = reasons.most_common(1)[0][0] if reasons else 'no case'
    raise FamilyViolation('no admissible case ({})'.format(top))


def candidate(job) -> Tuple[str, Any]:
    """``('ok', record)`` or ``('rejected', reason)`` for one candidate."""
    config_doc, dataset, motif, seed, track = job
    config = ReleaseConfig(**config_doc)
    row, kind = parse_dataset(dataset)
    cyclic = row == 'cyclic'
    try:
        spec = _spec(config, dataset, motif, seed, track)
        body = _family_record(spec, cyclic) if kind == 'family' else _instance_record(spec, cyclic, seed, track)
    except ScheduleDomainError:
        return 'rejected', 'no valid lower-bound schedule'
    except (FamilyViolation, ValueError) as exc:
        text = str(exc)
        reason = (text.split(':')[0] if not text.startswith('requirements differ') else
                  'channels differ across Omega')
        reason = reason.replace('reference audit failed', 'an audit failed')
        if 'at subset' in reason:
            reason = reason.split(' at subset')[0]
        return 'rejected', reason
    sk = skeleton(spec)
    size = {**sk, 'channels': len(body['targets']['channels']), 'messages': body['targets']['max_messages'],
            'visits': body['targets']['visits']}
    record = {'version': RECORD_VERSION, 'dataset': dataset, 'kind': kind, 'row': row,
              'generator': {'catalogue': 'scaled', 'motif': motif, 'seed': seed, 'track': track,
                            'spread': kind == 'instance' and track == 'choice',
                            'optional_facts': config.optional_facts,
                            'alternatives': config.alternatives if track == 'choice' else 0,
                            'choice_slots': config.choice_slots if track == 'choice' else 0},
              'structure_key': structure_key(spec),
              'stratum': {'motif': motif, 'track': track, 'size_bin': size_bin(sk['agents'])},
              'specification': spec.to_document(), **body, 'size': size, 'presentations': None}
    return 'ok', record


# -- selection --------------------------------------------------------------------


def _h(salt: str, text: str) -> str:
    return hashlib.sha256('{}:{}'.format(salt, text).encode()).hexdigest()


def stratified(records: List[dict], count: int, salt: str) -> List[dict]:
    """``count`` records spread evenly over strata (a short stratum passes its
    remainder on), each stratum in ``sha256(salt:generator)`` order."""
    by = defaultdict(list)
    for r in records:
        s = r['stratum']
        by[(s['motif'], s['track'], s['size_bin'])].append(r)
    for key in by:
        by[key].sort(key=lambda r: _h(salt, json.dumps(r['generator'], sort_keys=True)))
    order = sorted(by)
    chosen = []
    while len(chosen) < count and any(by.values()):
        for key in order:
            if by[key] and len(chosen) < count:
                chosen.append(by[key].pop(0))
    return chosen


@dataclass
class Build:
    config: ReleaseConfig
    directives: FlavorDirectives
    datasets: Dict[str, List[dict]]
    admission: Dict[str, dict]


def build(config: ReleaseConfig, directives: FlavorDirectives = FlavorDirectives(), workers: int = 1,
          progress=None) -> Build:
    taken: Dict[str, str] = {}
    datasets, admission = {}, {}
    pool = ProcessPoolExecutor(workers) if workers > 1 else None
    try:
        for dataset in DATASETS:
            base = config.seed_bases[dataset]
            jobs = [(config.to_document(), dataset, motif, base + i, track)
                    for motif in config.motifs for track in TRACKS for i in range(config.seeds)]
            results = list(pool.map(candidate, jobs, chunksize=2) if pool else map(candidate, jobs))
            reasons, admitted, duplicates = Counter(), [], 0
            for status, value in results:
                if status == 'rejected':
                    reasons[value] += 1
                    continue
                key = value['structure_key']
                if key in taken:
                    duplicates += 1
                    continue
                taken[key] = dataset
                admitted.append(value)
            chosen = stratified(admitted, config.per_dataset, config.salt + ':' + dataset)
            chosen.sort(key=lambda r: (r['stratum']['motif'], r['stratum']['track'],
                                       [b[0] for b in BINS].index(r['stratum']['size_bin']),
                                       _h(config.salt, json.dumps(r['generator'], sort_keys=True))))
            for k, r in enumerate(chosen, 1):
                r['id'] = '{}-{:03d}'.format(PREFIX[dataset], k)
            domains = directives.assign([r['id'] for r in chosen], config.salt + ':' + dataset,
                                        directives.domains_for(dataset, DATASETS))
            for r in chosen:
                r['domain'] = domains[r['id']]
            datasets[dataset] = chosen
            admission[dataset] = {'candidates': len(jobs), 'certified': len(admitted) + duplicates,
                                  'rejected': dict(sorted(reasons.items(), key=lambda kv: -kv[1])),
                                  'duplicate_structures': duplicates, 'distinct_admissible': len(admitted),
                                  'selected': len(chosen)}
            if progress:
                progress(dataset, admission[dataset])
    finally:
        if pool:
            pool.shutdown()
    return Build(config, directives, datasets, admission)


# -- writing and reading ----------------------------------------------------------


RECORD_ORDER = ('id', 'version', 'dataset', 'kind', 'row', 'domain', 'stratum', 'size', 'generator',
                'structure_key', 'specification', 'case', 'targets', 'certificate', 'presentations',
                'narrative')


def _ordered(record: Mapping) -> dict:
    return {k: record[k] for k in RECORD_ORDER if k in record}


def records_path(root: Path, dataset: str) -> Path:
    return Path(root) / dataset / 'records.jsonl.gz'


def read_records(root: Path, dataset: str) -> List[dict]:
    with gzip.open(records_path(root, dataset), 'rt', encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]


def write_records(root: Path, dataset: str, records: Iterable[Mapping]) -> str:
    path = records_path(root, dataset)
    path.parent.mkdir(parents=True, exist_ok=True)
    data = ''.join(json.dumps(_ordered(r), ensure_ascii=False) + '\n' for r in records)
    with gzip.GzipFile(path, 'wb', mtime=0) as f:
        f.write(data.encode('utf-8'))
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _spread(values: List[int]) -> Optional[dict]:
    if not values:
        return None
    xs = sorted(values)
    return {'min': xs[0], 'median': xs[len(xs) // 2], 'max': xs[-1]}


def dataset_manifest(dataset: str, records: List[dict], sha: str, admission: Optional[dict] = None) -> dict:
    row, kind = parse_dataset(dataset)
    strata = Counter('{}/{}/{}'.format(r['stratum']['motif'], r['stratum']['track'], r['stratum']['size_bin'])
                     for r in records)
    named = [r for r in records if r.get('presentations')]
    m = {'dataset': dataset, 'task': {'row': row, 'kind': kind}, 'records': len(records),
         'file': 'records.jsonl.gz', 'sha256': sha,
         'structure_keys': len({r['structure_key'] for r in records}),
         'by_motif': dict(sorted(Counter(r['stratum']['motif'] for r in records).items())),
         'by_track': dict(sorted(Counter(r['stratum']['track'] for r in records).items())),
         'by_size_bin': dict(sorted(Counter(r['stratum']['size_bin'] for r in records).items())),
         'by_domain': dict(sorted(Counter(str(r['domain']) for r in records).items())),
         'strata': dict(sorted(strata.items())),
         'size': {k: _spread([r['size'][k] for r in records])
                  for k in ('agents', 'skills', 'predicates', 'channels', 'messages', 'visits', 'admissible_cases')},
         'presentations': {'named': len(named)}}
    narrated = [r for r in records if r.get('narrative')]
    if narrated:
        m['narratives'] = {'written': len(narrated),
                           'rounds': dict(sorted(Counter(str(r['narrative']['rounds']) for r in narrated).items()))}
    if kind == 'instance':
        m['case_dependent'] = sum(1 for r in records if r['targets']['case_dependent'])
    else:
        m['description_determined'] = sum(1 for r in records if r['targets']['description_determined'])
    if admission is not None:
        m['admission'] = admission
    return m


def write(result: Build, root: Path) -> dict:
    """Write the four datasets and the release manifest; keep existing presentations
    of records whose structure is unchanged."""
    root = Path(root)
    release = {'release': result.config.name, 'config': result.config.to_document(),
               'directives': result.directives.to_document(), 'directives_digest': result.directives.digest,
               'datasets': {}}
    for dataset, records in result.datasets.items():
        old = {}
        if records_path(root, dataset).exists():
            old = {r['structure_key']: r.get('presentations') for r in read_records(root, dataset)}
        for r in records:
            if old.get(r['structure_key']):
                r['presentations'] = old[r['structure_key']]
        sha = write_records(root, dataset, records)
        manifest = dataset_manifest(dataset, records, sha, result.admission[dataset])
        (root / dataset / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
        release['datasets'][dataset] = {'records': len(records), 'sha256': sha}
    release['disjointness'] = disjointness(root)
    (root / 'release.json').write_text(json.dumps(release, indent=1) + '\n')
    return release


def disjointness(root: Path) -> dict:
    """Pairwise shared structure keys, generator draws and record ids (all must be 0)."""
    keys, draws, ids = {}, {}, {}
    for d in DATASETS:
        rs = read_records(root, d)
        keys[d] = {r['structure_key'] for r in rs}
        draws[d] = {(r['generator']['motif'], r['generator']['seed']) for r in rs}
        ids[d] = {r['id'] for r in rs}
    out = {}
    for i, a in enumerate(DATASETS):
        for b in DATASETS[i + 1:]:
            out['{}|{}'.format(a, b)] = {'structure_keys': len(keys[a] & keys[b]),
                                         'generator_draws': len(draws[a] & draws[b]),
                                         'ids': len(ids[a] & ids[b])}
    out['disjoint'] = all(v == 0 for pair in out.values() if isinstance(pair, dict) for v in pair.values())
    return out


def refresh_manifests(root: Path) -> dict:
    """Recompute hashes and counts after presentations were added (admission kept)."""
    root = Path(root)
    release = json.loads((root / 'release.json').read_text())
    for dataset in DATASETS:
        records = read_records(root, dataset)
        sha = write_records(root, dataset, records)
        old = json.loads((root / dataset / 'manifest.json').read_text())
        manifest = dataset_manifest(dataset, records, sha, old.get('admission'))
        (root / dataset / 'manifest.json').write_text(json.dumps(manifest, indent=1) + '\n')
        release['datasets'][dataset] = {'records': len(records), 'sha256': sha,
                                        'named': manifest['presentations']['named']}
    release['disjointness'] = disjointness(root)
    (root / 'release.json').write_text(json.dumps(release, indent=1) + '\n')
    return release
