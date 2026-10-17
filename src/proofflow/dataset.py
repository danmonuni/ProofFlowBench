"""The ProofFlowBench release: four disjoint datasets, one per task.

``benchmark/datasets/<dataset>/records.jsonl.gz`` holds one record per line;
:mod:`proofflow.release.build` documents how they are made. The datasets are

``acyclic-instance`` / ``cyclic-instance`` (per request)
    One case of a team: the generated family (team, skills, data placement,
    case space) and one admitted case, with that case's channels ``E*(A)``
    and execution graph ``X*(A)``. On the ``choice`` track the case decides
    which channels are needed (``targets.case_dependent``).
``acyclic-family`` / ``cyclic-family`` (ahead of time)
    A channel-invariant family with ``E*_Omega`` and ``X*_Omega``; the
    skills alone determine the target (``targets.description_determined``).

An orchestrator is shown a record at one *information level*:

``skills``      the agents, their skills, which kinds of data each receives,
                the query and the answering agent (family datasets);
``case-space``  the same plus the admissible case space Omega (family datasets);
``case``        the same as ``skills`` plus the facts of the one case
                (instance datasets).

On a family record ``skills`` and ``case-space`` share the target, so the two
levels measure what reading the case space adds. Every record carries its
three presentations (``abstract``, ``symbolic``, ``discursive``) and the
``shuffled`` control (the symbolic names permuted within the record);
:meth:`Record.design_input` returns what an orchestrator reads under one of
them at one level.

Experiments evaluate declared subsets, never "the dataset": see
:func:`evaluation_subset`.
"""
from __future__ import annotations

import gzip
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, FrozenSet, List, Mapping, Optional, Tuple

from .generation.families import FamilySpec

ROOT = Path(__file__).resolve().parents[2] / 'benchmark' / 'datasets'
DATASETS = ('acyclic-instance', 'acyclic-family', 'cyclic-instance', 'cyclic-family')
PRESENTATIONS = ('abstract', 'symbolic', 'discursive', 'shuffled')
#: The free-prose, unparsed English description (``record['narrative']``); an
#: orchestrator can read a record in it like in a presentation.
NARRATIVE = 'narrative'
LEVELS = {'family': ('skills', 'case-space'), 'instance': ('case',)}
#: Team-size bins used to stratify subsets (the generator's strata).
BINS = (('2-4', 2, 4), ('5-8', 5, 8), ('9+', 9, 10 ** 6))

Edge = Tuple[str, str]


def size_bin(agents: int) -> str:
    return next(label for label, lo, hi in BINS if lo <= agents <= hi)


@dataclass(frozen=True)
class Record:
    """One record of a dataset (the stored JSON is kept in ``raw``)."""

    raw: Mapping

    @property
    def id(self) -> str:
        return self.raw['id']

    @property
    def dataset(self) -> str:
        return self.raw['dataset']

    @property
    def kind(self) -> str:
        return self.raw['kind']

    @property
    def cyclic(self) -> bool:
        return self.raw['row'] == 'cyclic'

    @property
    def spec(self) -> FamilySpec:
        return FamilySpec.from_document(self.raw['specification'])

    @property
    def agents(self) -> int:
        return self.raw['size']['agents']

    @property
    def channels(self) -> FrozenSet[Edge]:
        return frozenset(map(tuple, self.raw['targets']['channels']))

    @property
    def execution_graph(self) -> Mapping:
        return self.raw['targets']['execution_graph']

    @property
    def description_graph(self) -> FrozenSet[Edge]:
        return frozenset(map(tuple, self.raw['targets']['description_graph']))

    @property
    def case_needed(self) -> bool:
        """Whether the skills alone over-approximate the target: the graph the
        description implies is strictly larger than the certified channels, so
        only the case tells which of its channels are needed. Never true of a
        family record (admission requires equality)."""
        return self.description_graph != self.channels

    @property
    def levels(self) -> Tuple[str, ...]:
        return LEVELS[self.kind]

    def view(self, presentation: str) -> Mapping:
        """The stored rendering of the record under one presentation."""
        if presentation not in PRESENTATIONS:
            raise ValueError('presentation must be one of {}'.format(PRESENTATIONS))
        if not self.raw.get('presentations'):
            raise ValueError('record {} has no presentations yet'.format(self.id))
        return self.raw['presentations']['views'][presentation]

    @property
    def narrative(self) -> Optional[Mapping]:
        """The free-prose narrative (team, goal, cases), or None if the record has none."""
        return self.raw.get('narrative')

    def design_input(self, presentation: str, level: str) -> dict:
        """What an orchestrator reads at one information level.

        Under the ``narrative`` the input is prose: the team and the goal, plus
        the cases text at the ``case-space`` and ``case`` levels."""
        if level not in self.levels:
            raise ValueError('level {!r} is not defined for a {} record; use one of {}'.format(
                level, self.kind, self.levels))
        if presentation == NARRATIVE:
            if not self.narrative:
                raise ValueError('record {} has no narrative'.format(self.id))
            out = {'team': self.narrative['team'], 'goal': self.narrative['goal']}
            if level != 'skills':
                out['cases'] = self.narrative['cases']
            return out
        view = self.view(presentation)
        out = {'agents': view['agents'], 'query': view['query'], 'answering_agent': view['answering_agent']}
        if level == 'case-space':
            out['case_space'] = view['case_space']
        if level == 'case':
            out['case'] = view['case']
        return out

    def shown_channels(self, presentation: str) -> FrozenSet[Edge]:
        """The target channels under the agent names of one presentation."""
        names = {a: m['symbolic' if presentation in ('discursive', NARRATIVE) else presentation]
                 for a, m in self.raw['presentations']['mapping']['agents'].items()}
        return frozenset((names[i], names[j]) for i, j in self.channels)

    def recertify(self):
        """Recompute the target from the specification (stored targets are claims)."""
        from .generation.families import certify, check_case
        if self.kind == 'family':
            return frozenset(certify(self.spec, allow_revisits=self.cyclic).certificate.channels)
        req, _, _ = check_case(self.spec, self.raw['case']['mask'], allow_revisits=self.cyclic)
        return frozenset(req.channels)


def records(dataset: str, root: Optional[Path] = None) -> List[Record]:
    if dataset not in DATASETS:
        raise ValueError('unknown dataset {!r}; expected one of {}'.format(dataset, DATASETS))
    with gzip.open(Path(root or ROOT) / dataset / 'records.jsonl.gz', 'rt', encoding='utf-8') as f:
        return [Record(json.loads(line)) for line in f if line.strip()]


def by_id(root: Optional[Path] = None) -> Dict[str, Record]:
    return {r.id: r for d in DATASETS for r in records(d, root)}


def _order(ids, salt: str) -> list:
    return sorted(ids, key=lambda n: hashlib.sha256('{}:{}'.format(salt, n).encode()).hexdigest())


def _stratum(r: Record) -> tuple:
    return (size_bin(r.agents), r.case_needed) if r.kind == 'instance' else (size_bin(r.agents),)


def evaluation_subset(per_dataset: int = 12, salt: str = 'proofflowbench-eval',
                      root: Optional[Path] = None) -> Dict[str, List[str]]:
    """``per_dataset`` record ids per dataset, spread as evenly as possible over
    strata (a short stratum passes its remainder on), each stratum in
    ``sha256(salt:id)`` order. Strata are the team-size bins, crossed with
    :attr:`Record.case_needed` in the instance datasets so that half of their
    units need the case. Deterministic in ``salt`` and the release."""
    out = {}
    for dataset in DATASETS:
        rs = records(dataset, root)
        keys = sorted({_stratum(r) for r in rs},
                      key=lambda k: ([b[0] for b in BINS].index(k[0]),) + tuple(not x for x in k[1:]))
        by = {k: _order([r.id for r in rs if _stratum(r) == k], salt + ':' + dataset) for k in keys}
        chosen: List[str] = []
        while len(chosen) < per_dataset and any(by.values()):
            for k in keys:
                if by[k] and len(chosen) < per_dataset:
                    chosen.append(by[k].pop(0))
        out[dataset] = chosen
    return out
