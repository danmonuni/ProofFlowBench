"""The study: blocks of conditions around fixed defaults, the per-condition loops, the dry run.

The study is factorised. Design and execution are separate: a planner's
design is graded symbolically against the target and never executed, except
in a small check (E4); teams are executed on the certified structure and on
fixed perturbations of it (:mod:`proofflow.study.graphs`), never on what a
planner wrote. Within each side, a *block* varies one dimension (planner,
presentation, reasoning, draw, graph) and keeps every other at its default
(``[defaults]`` of the configuration); the only crossing is the one a block
names. A condition shared by two blocks (the default point) runs once.

* A *design condition* is a planner, a reasoning setting, a presentation, a
  draw and a number of units per dataset: every unit is designed at each of
  its information levels and scored (:func:`run_design`).
* An *execution condition* is an executor, a reasoning setting, the
  presentation the agents read and a graph: every unit on which the graph
  applies is executed on its held-out cases, with the symbolic ground truth
  of that graph and case beside the result (:func:`run_execution`).
* The check E4 executes real designs of a planner (:func:`run_design_check`).

Units: a model of tier ``cheap`` runs ``units.full`` units per dataset, one of
tier ``expensive`` ``units.small``; the subset of a smaller size is the start
of the larger one, so every comparison is paired on the shared units. The
dry run (:func:`dry_run`) uses the oracle designer and the prompt-only solver;
nothing is sent anywhere.
"""
from __future__ import annotations

import gzip
import hashlib
import json
import statistics as st
import threading
import tomllib
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..dataset import DATASETS, Record, by_id, evaluation_subset
from ..flavor.generative import BudgetExceeded, LLMClient, request_envelope
from .design import Design, design_prompt, oracle_reply, prompt_id, read_design, score_channels, score_turns
from .execute import INTERVENTIONS, MAX_ROUNDS, all_cases, compile_case, execute, held_out, plan_for
from .graphs import graph_plan, graphs_of, solvable

#: Characters per token assumed by the dry-run estimate (English and rule notation;
#: invented words tokenise worse, so the estimate leans high on purpose).
CHARS_PER_TOKEN = 3.5
BEST = 'best'
#: A model's tier -> the size in ``[units]`` it runs.
TIER_UNITS = {'cheap': 'full', 'free': 'full', 'expensive': 'small'}


@dataclass(frozen=True)
class DesignCondition:
    planner: str        # a label from [[models]]
    reasoning: str      # 'off' or 'on'
    presentation: str
    units: int          # per dataset
    draw: int = 0

    @property
    def name(self) -> str:
        return 'design-{}-{}-{}{}'.format(self.planner, self.reasoning, self.presentation,
                                          '-draw{}'.format(self.draw) if self.draw else '')


@dataclass(frozen=True)
class ExecutionCondition:
    executor: str
    reasoning: str
    presentation: str   # what the agents read
    graph: str
    units: int

    @property
    def name(self) -> str:
        return 'exec-{}-{}-{}-{}'.format(self.executor, self.reasoning, self.presentation, self.graph)


@dataclass(frozen=True)
class CheckCondition:
    """E4: real designs of one planner's design condition, executed by an executor."""
    design: DesignCondition
    executor: str
    reasoning: str
    units: int

    @property
    def name(self) -> str:
        return 'check-{}-by-{}-{}'.format(self.design.name[len('design-'):], self.executor, self.reasoning)


def load_config(path) -> dict:
    config = tomllib.loads(Path(path).read_text())
    for key in ('defaults', 'units', 'blocks', 'execution', 'generation', 'models'):
        if key not in config:
            raise ValueError('{}: missing [{}]'.format(path, key))
    return config


def model(config: Mapping, label: str) -> dict:
    for m in config['models']:
        if m['label'] == label:
            return m
    raise KeyError('no model labelled {!r}'.format(label))


def tier_units(config: Mapping, label: str) -> int:
    return config['units'][TIER_UNITS[model(config, label).get('tier', 'cheap')]]


def units(config: Mapping, per_dataset: Optional[int] = None,
          records: Optional[Mapping[str, Record]] = None) -> Dict[str, List[Record]]:
    """The evaluation units, per dataset, as records (``units.full`` by default).
    A smaller size is a prefix of a larger one."""
    records = records or by_id()
    n = per_dataset or config['units']['full']
    ids = evaluation_subset(n, config['units'].get('salt', 'proofflowbench-eval'))
    return {d: [records[i] for i in ids[d]] for d in DATASETS}


def block_conditions(config: Mapping, block: str, best: Optional[str] = None, cap: Optional[int] = None) -> list:
    """The conditions of one block, every unvaried dimension at its default.
    ``best`` resolves the planner ``"best"`` (the best planner of D1); without it
    such conditions are left out. ``cap`` limits units per dataset (the pilot)."""
    b, d = config['blocks'][block], config['defaults']
    lim = (lambda n: min(n, cap)) if cap else (lambda n: n)
    out: list = []
    if b['kind'] == 'design':
        for p in b.get('planners', [d['planner']]):
            if p == BEST:
                if best is None:
                    continue
                n = config['units'][b.get('best_units', 'small')]
                p = best
            else:
                n = tier_units(config, p)
            for r in b.get('reasoning', [d['design_reasoning']]):
                for pres in b.get('presentations', [d['presentation']]):
                    for draw in b.get('draws', [0]):
                        out.append(DesignCondition(p, r, pres, lim(n), draw))
    elif b['kind'] == 'execution':
        n = config['units'][b.get('units', 'full')]
        for e in b.get('executors', [d['executor']]):
            for r in b.get('reasoning', [d['execution_reasoning']]):
                for pres in b.get('presentations', [d['presentation']]):
                    for g in b.get('graphs', [d['graph']]):
                        out.append(ExecutionCondition(e, r, pres, g, lim(n)))
    elif b['kind'] == 'check':
        for p in b['planners']:
            if p == BEST:
                if best is None:
                    continue
                p = best
            design = DesignCondition(p, d['design_reasoning'], d['presentation'],
                                     lim(tier_units(config, p) if p != best else config['units']['small']))
            out.append(CheckCondition(design, d['executor'], d['execution_reasoning'],
                                      lim(min(b['units'], design.units))))
    else:
        raise ValueError('block {}: unknown kind {!r}'.format(block, b['kind']))
    return out


def study_conditions(config: Mapping, blocks: Optional[Sequence[str]] = None, best: Optional[str] = None,
                     cap: Optional[int] = None) -> Dict[str, list]:
    """Conditions per block, a condition already in an earlier block of the whole study
    left out (shared). ``blocks`` selects which blocks to return, but sharing is always
    decided over every block in configuration order, so a part that runs D2 alone does
    not run again the symbolic design that belongs to D1."""
    seen, out = set(), {}
    for block in list(config['blocks']):
        conds = []
        for c in block_conditions(config, block, best, cap):
            if c.name not in seen:
                seen.add(c.name)
                conds.append(c)
        if blocks is None or block in blocks:
            out[block] = conds
    return {b: out[b] for b in (blocks or list(config['blocks'])) if b in out}


def applies(config: Mapping, record: Record, graph: str) -> bool:
    """Whether ``graph`` is executed on ``record``: a graph of its row, and the
    rounds graphs only on the datasets that run them (D7)."""
    base, *flags = graph.split('+')
    if any(f not in INTERVENTIONS for f in flags):
        raise ValueError('unknown intervention in {!r}'.format(graph))
    graph = base
    if graph not in graphs_of(record):
        return False
    if graph in ('full', 'single') and record.dataset not in config['execution'].get('rounds_on', ()):
        return False
    return graph_plan(record, graph) is not None


# -- scoring cache --------------------------------------------------------------


class Cases:
    """Compiled cases per record (the base team), shared by every design score."""

    def __init__(self) -> None:
        self._cache: Dict[str, list] = {}

    def __call__(self, record: Record) -> list:
        if record.id not in self._cache:
            self._cache[record.id] = [compile_case(record.spec, m) for m in all_cases(record)]
        return self._cache[record.id]


def score(record: Record, design: Design, cases: Cases) -> dict:
    if not design.parsed:
        return {'parsed': False}
    if design.turns is not None:
        return {'parsed': True, **score_turns(record, design.turns, cases(record))}
    return {'parsed': True, **score_channels(record, design.channels)}


def correct(row: Mapping) -> bool:
    """The headline design measure: exact channels (acyclic), replays on every case (cyclic)."""
    s = row['score']
    return bool(s.get('exact') or s.get('replays'))


# -- the loops --------------------------------------------------------------------


def pmap(fn, items: Sequence, workers: int = 1) -> list:
    """``[fn(x) for x in items]``, in order, on ``workers`` threads. The first
    exception cancels what has not started and is raised."""
    if workers <= 1:
        return [fn(x) for x in items]
    pool = ThreadPoolExecutor(workers)
    futures = [pool.submit(fn, x) for x in items]
    try:
        return [f.result() for f in futures]
    finally:
        pool.shutdown(wait=True, cancel_futures=True)


Designer = Callable[[Record, str, str, str], Tuple[str, Optional[dict]]]


def run_design(condition: DesignCondition, unit_records: Mapping[str, Sequence[Record]], designer: Designer,
               cases: Optional[Cases] = None, log: Callable[[str], None] = lambda s: None,
               workers: int = 1) -> List[dict]:
    """Design every unit at each level and score it, ``workers`` calls at a time.
    ``designer(record, presentation, system, prompt) -> (reply, usage)`` must be
    safe to call from several threads."""
    cases = cases or Cases()
    tasks = [(dataset, record, level) for dataset in DATASETS for record in unit_records[dataset][:condition.units]
             for level in reversed(record.levels)]

    def one(task):
        dataset, record, level = task
        system, prompt = design_prompt(record, condition.presentation, level)
        error = None
        try:
            reply, usage = designer(record, condition.presentation, system, prompt)
        except BudgetExceeded:
            raise
        except RuntimeError as exc:      # a provider error left after retries: kept, re-requested on a rerun
            reply, usage, error = '', None, str(exc)[:300]
        design = read_design(record, condition.presentation, reply)
        log('{} {} {} {}'.format(condition.name, record.id, level, 'API ERROR' if error else 'done'))
        return {'api_error': error, 'condition': condition.name, 'model': condition.planner,
                'reasoning': condition.reasoning, 'presentation': condition.presentation,
                'draw': condition.draw, 'record': record.id, 'dataset': dataset,
                'agents': record.agents, 'level': level,
                'case_needed': record.case_needed if record.kind == 'instance' else None,
                'prompt_id': prompt_id(system, prompt), 'prompt_chars': len(system) + len(prompt),
                'reply': reply, 'reply_chars': len(reply), 'usage': usage,
                'design': design.to_document(), 'score': score(record, design, cases)}
    return pmap(one, tasks, workers)


def run_execution(config: Mapping, condition: ExecutionCondition, unit_records: Mapping[str, Sequence[Record]],
                  agent_factory, model_id: str = 'unknown', max_tokens: int = 1000,
                  log: Callable[[str], None] = lambda s: None,
                  after: Callable[[dict], None] = lambda row: None, workers: int = 1) -> List[dict]:
    """Execute every unit on which the graph applies, on its held-out cases,
    ``workers`` executions at a time (the agents of one execution act in turn).
    ``agent_factory(agent, flavor) -> client``, safe to call from several threads;
    ``after(row)`` is called once per execution, as soon as it ends."""
    n_cases = config['execution'].get('held_out_cases', 2)
    tasks = [(record, graph_plan(record, condition.graph), mask)
             for dataset in DATASETS for record in unit_records[dataset][:condition.units]
             if applies(config, record, condition.graph) for mask in held_out(record, n_cases)]

    def one(task):
        record, plan, mask = task
        try:
            row = execute(record, condition.presentation, condition.graph, mask, plan, agent_factory,
                          model_id, max_tokens)
        except BudgetExceeded:
            raise
        except RuntimeError as exc:      # a provider error left after retries: kept, re-run from the cache
            log('{} {} {} API ERROR'.format(condition.name, record.id, mask))
            return {'condition': condition.name, 'record': record.id, 'dataset': record.dataset,
                    'agents': record.agents, 'presentation': condition.presentation, 'arm': condition.graph,
                    'graph': condition.graph, 'case': mask, 'model': condition.executor,
                    'reasoning': condition.reasoning, 'solved': False, 'executed': False, 'calls': 0,
                    'solvable': solvable(record, condition.graph, plan, mask), 'api_error': str(exc)[:300]}
        row['api_error'] = None
        row.update(condition=condition.name, model=condition.executor, reasoning=condition.reasoning,
                   graph=condition.graph, solvable=solvable(record, condition.graph, plan, mask),
                   executed=True)
        after(row)
        log('{} {} {} done'.format(condition.name, record.id, mask))
        return row
    return pmap(one, tasks, workers)


def run_design_check(config: Mapping, condition: CheckCondition, design_rows: Sequence[Mapping],
                     unit_records: Mapping[str, Sequence[Record]], agent_factory, model_id: str = 'unknown',
                     max_tokens: int = 1000) -> List[dict]:
    """E4: execute the saved designs of the first ``condition.units`` units per dataset.
    A design identical to one already executed for the same unit and case reuses
    that run (D6). Each row carries the design's score and the symbolic ground
    truth of the designed plan in that case."""
    n_cases = config['execution'].get('held_out_cases', 2)
    want = {r.id for rs in unit_records.values() for r in rs[:condition.units]}
    records = {r.id: r for rs in unit_records.values() for r in rs}
    rows, done = [], {}
    for d in design_rows:
        if d['condition'] != condition.design.name or d['record'] not in want:
            continue
        record = records[d['record']]
        design = read_design(record, condition.design.presentation, d['reply'])
        plan = plan_for(record, 'designed', design)
        for mask in held_out(record, n_cases):
            base = {'condition': condition.name, 'design_condition': d['condition'], 'record': record.id,
                    'dataset': record.dataset, 'level': d['level'], 'case': mask, 'model': condition.executor,
                    'reasoning': condition.reasoning, 'arm': 'designed', 'graph': 'designed',
                    'design_correct': correct(d)}
            if plan is None:
                rows.append({**base, 'solved': False, 'solvable': False, 'executed': False, 'calls': 0,
                             'diagnosis': {'label': 'design'}})
                continue
            key = (record.id, design.key(), mask)
            if key in done:
                rows.append({**done[key], **base, 'executed': False, 'reused_from': done[key]['level']})
                continue
            row = execute(record, condition.design.presentation, 'designed', mask, plan, agent_factory,
                          model_id, max_tokens)
            row.update(base, solvable=solvable(record, 'designed', plan, mask), executed=True)
            done[key] = row
            rows.append(row)
    return rows


def required_for_best(config: Mapping, conds: Sequence[DesignCondition]) -> List[DesignCondition]:
    """The conditions the best planner must wait for: every planner but the free
    ones, whose endpoints may refuse for days; a free planner competes if saved."""
    return [c for c in conds if model(config, c.planner).get('tier') != 'free']


def best_planner(config: Mapping, design_rows: Sequence[Mapping], block: str = 'D1') -> dict:
    """The best planner of a design block: the highest rate of correct designs on
    the units every planner of the block ran (the paired subset), ties broken by
    the lower price. Planners of the free tier compete only if their rows exist.
    Returns the label, the rates and the planners left out."""
    all_conds = block_conditions(config, block)
    have = {x['condition'] for x in design_rows}
    conds = [c for c in all_conds if c.name in have or c in required_for_best(config, all_conds)]
    n = min(c.units for c in conds)
    shared = {r.id for rs in units(config, n).values() for r in rs}
    rates = {}
    for c in conds:
        rs = [x for x in design_rows if x['condition'] == c.name and x['record'] in shared and not x.get('api_error')]
        if rs:
            rates[c.planner] = sum(correct(x) for x in rs) / len(rs)
    if len(rates) < len(conds):
        raise ValueError('block {} is incomplete: {} of {} planners'.format(block, len(rates), len(conds)))
    price = lambda p: sum(model(config, p)['prices'])
    ranked = sorted(rates, key=lambda p: (rates[p], -price(p)), reverse=True)
    return {'best': ranked[0], 'runner_up': ranked[1] if len(ranked) > 1 else None, 'rates': rates,
            'units_per_dataset': n, 'block': block, 'left_out': [c.planner for c in all_conds if c not in conds]}


def second_planner(config: Mapping, best: Mapping) -> Optional[str]:
    """The planner D2 adds to the default one: the best planner of D1, or its runner-up
    when the best is the default planner itself (so D2 always covers two planners)."""
    if best.get('best') != config['defaults']['planner']:
        return best.get('best')
    return best.get('runner_up')


# -- a cache that appends ---------------------------------------------------------


#: Attempts to replace a reply that is not a sample of the condition it was asked under.
INVALID_RETRIES = 2


def invalid_reply(envelope: Mapping, usage: Optional[Mapping]) -> Optional[str]:
    """Why a reply is not a sample of its request, or ``None``. A provider that reasons
    although reasoning was disabled (reasoning tokens reported with reasoning off)
    answers another request; such replies are not kept as samples."""
    reasoning = ((envelope.get('extra') or {}).get('reasoning') or {})
    if reasoning.get('enabled') is False and usage and (usage.get('reasoning_tokens') or 0) > 0:
        return 'reasoning tokens with reasoning off ({}, {})'.format(usage.get('provider'), usage.get('reasoning_tokens'))
    return None


def read_cache(path) -> str:
    """The lines of a cache file: the gzipped copy a release ships (``<path>.gz``),
    then the plain file that new calls are appended to; empty if neither exists."""
    path = Path(path)
    packed = path.with_name(path.name + '.gz')
    text = gzip.decompress(packed.read_bytes()).decode('utf-8') if packed.exists() else ''
    if path.exists():
        text += path.read_text(encoding='utf-8')
    return text


class JsonlCache(LLMClient):
    """Every request and response on disk, one JSON line per new call.

    Keyed by the exact request (system, prompt, reply cap) and the inner
    client's request envelope (model, endpoint, sampling and reasoning
    settings) plus ``sample_id``, so a second draw is a different key. An
    interrupted run replays what it already paid for; appending keeps writes
    cheap for tens of thousands of calls."""

    name = 'jsonl-cache'
    #: One lock for every cache: entries and appends are shared by the threads of a run.
    lock = threading.Lock()

    def __init__(self, inner: LLMClient, path, sample_id=None) -> None:
        self.inner, self.path, self.sample_id = inner, Path(path), sample_id
        self.entries: Dict[str, dict] = {}
        self.hits = self.misses = 0
        self.invalid = 0
        text = read_cache(self.path)
        if text:
            for line in text.splitlines():
                if line.strip():
                    e = json.loads(line)
                    if e.get('invalid') or invalid_reply(e.get('envelope') or {}, e.get('usage')):
                        self.invalid += 1      # kept in the file, never replayed
                        continue
                    self.entries[e['key']] = e

    def view(self, inner: LLMClient) -> 'JsonlCache':
        """The same cache (entries and file) over another inner client with the same
        request envelope: one per thread, so each call's ``last_usage`` is its own."""
        v = object.__new__(JsonlCache)
        v.inner, v.path, v.sample_id, v.entries = inner, self.path, self.sample_id, self.entries
        v.hits = v.misses = 0
        v.last_usage = None
        return v

    def key(self, system: str, prompt: str, max_tokens: int) -> str:
        blob = json.dumps([system, prompt, max_tokens, request_envelope(self.inner, self.sample_id)],
                          sort_keys=True)
        return hashlib.sha256(blob.encode('utf-8')).hexdigest()

    def complete(self, prompt: str, system: str = '', max_tokens: int = 2048) -> str:
        k = self.key(system, prompt, max_tokens)
        with self.lock:
            e = self.entries.get(k)
        if e is not None:
            self.hits += 1
            self.last_usage = dict(e['usage'], from_cache=True) if e.get('usage') else None
            return e['text']
        self.misses += 1
        envelope = request_envelope(self.inner, self.sample_id)
        for attempt in range(INVALID_RETRIES + 1):
            text = self.inner.complete(prompt, system=system, max_tokens=max_tokens)
            self.last_usage = getattr(self.inner, 'last_usage', None)
            reason = invalid_reply(envelope, self.last_usage)
            if not reason:
                break
            # Kept on disk for the record, marked, and never replayed; the call is sent again.
            with self.lock:
                with self.path.open('a', encoding='utf-8') as f:
                    f.write(json.dumps({'key': k, 'system': system, 'prompt': prompt, 'max_tokens': max_tokens,
                                        'text': text, 'usage': self.last_usage, 'envelope': envelope,
                                        'invalid': reason}, sort_keys=True) + '\n')
        else:
            raise RuntimeError('invalid reply after {} attempts: {}'.format(INVALID_RETRIES + 1, reason))
        e = {'key': k, 'system': system, 'prompt': prompt, 'max_tokens': max_tokens, 'text': text,
             'usage': self.last_usage, 'envelope': envelope}
        with self.lock:
            self.entries[k] = e
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open('a', encoding='utf-8') as f:
                f.write(json.dumps(e, sort_keys=True) + '\n')
        return text


class SharedBudget:
    """A hard cap shared by every thread of a part: provider-reported cost, or the
    configured prices when none is reported; cached replays cost nothing."""

    def __init__(self, budget_usd: float) -> None:
        self.budget_usd, self.spent_usd = budget_usd, 0.0
        self.lock = threading.Lock()

    def check(self) -> None:
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceeded('spent ${:.4f} of ${:.4f}'.format(self.spent_usd, self.budget_usd))

    def charge(self, usage: Optional[Mapping], prices: Tuple[float, float]) -> float:
        if not usage or usage.get('from_cache'):
            return 0.0
        cost = (float(usage['cost_usd']) if usage.get('cost_usd') is not None else
                (usage.get('input_tokens', 0) * prices[0] + usage.get('output_tokens', 0) * prices[1]) / 1e6)
        with self.lock:
            self.spent_usd += cost
        return cost


class Budgeted(LLMClient):
    """One thread's client under a :class:`SharedBudget`."""

    name = 'budgeted'

    def __init__(self, inner: LLMClient, budget: SharedBudget, prices: Tuple[float, float]) -> None:
        self.inner, self.budget, self.prices = inner, budget, prices

    def complete(self, prompt: str, system: str = '', max_tokens: int = 2048) -> str:
        self.budget.check()
        text = self.inner.complete(prompt, system=system, max_tokens=max_tokens)
        self.last_usage = getattr(self.inner, 'last_usage', None)
        self.budget.charge(self.last_usage, self.prices)
        return text


class FreeFirst(LLMClient):
    """A model's free endpoint first, its paid endpoint once the free one refuses
    (a rate limit, or any error left after the client's retries). Both resolve to
    the same pinned snapshot (checked by :func:`check_models`); the switch lasts
    for the rest of the condition, and every call's usage records which endpoint
    served it."""

    name = 'free-first'

    def __init__(self, free: LLMClient, paid: LLMClient, state: Optional[dict] = None) -> None:
        self.free, self.paid = free, paid
        # ``state`` is shared by the clients of one condition's threads, so one refusal
        # switches them all.
        self.state = state if state is not None else {}

    @property
    def switched(self) -> Optional[str]:
        return self.state.get('switched')

    def complete(self, prompt: str, system: str = '', max_tokens: int = 2048) -> str:
        if self.switched is None:
            try:
                text = self.free.complete(prompt, system=system, max_tokens=max_tokens)
                u = getattr(self.free, 'last_usage', None)
                self.last_usage = dict(u, endpoint='free') if u else None
                return text
            except BudgetExceeded:
                raise
            except Exception as exc:     # refused, rate-limited or timed out
                self.state['switched'] = str(exc)[:300]
        text = self.paid.complete(prompt, system=system, max_tokens=max_tokens)
        u = getattr(self.paid, 'last_usage', None)
        self.last_usage = dict(u, endpoint='paid') if u else None
        return text


# -- the offline dry run --------------------------------------------------------


def _oracle(record: Record, presentation: str, system: str, prompt: str):
    return oracle_reply(record, presentation), None


class _Counting(LLMClient):
    """Wraps the prompt-only solver and counts requests never seen before in the
    same group (a model's cache): the calls a paid run would pay for."""

    name = 'counting'

    def __init__(self, inner, seen: set, tally: list) -> None:
        self.inner, self.seen, self.tally = inner, seen, tally

    def complete(self, prompt: str, system: str = '', max_tokens: int = 2048) -> str:
        k = hashlib.sha256(json.dumps([system, prompt]).encode('utf-8')).hexdigest()
        if k not in self.seen:
            self.seen.add(k)
            self.tally[0] += 1
        self.last_usage = None
        return self.inner.complete(prompt, system=system, max_tokens=max_tokens)


def dry_run(config: Mapping, unit_records: Mapping[str, Sequence[Record]],
            log: Callable[[str], None] = lambda s: None) -> dict:
    """Every design prompt and every execution of the study, offline, once.

    Model and reasoning do not change what is sent (only the reply cap and the
    request settings), so the designs are made once per presentation over all
    units, and the executions once per presentation and graph, with the oracle
    designer and the prompt-only solver. Each execution row counts the agent
    calls new to its presentation (``unique_calls``), the calls a cache shared by
    the graphs of one executor would pay for. Nothing is sent."""
    from ..runtime.simulated import PromptSolverClient
    solvers: List[PromptSolverClient] = []
    cases = Cases()
    full = config['units']['full']
    conds = [c for cs in study_conditions(config, best=config.get('estimate', {}).get('best_assumed')).values()
             for c in cs]
    design_pres = sorted({c.presentation for c in conds if isinstance(c, DesignCondition)}
                         | {c.design.presentation for c in conds if isinstance(c, CheckCondition)})
    pairs = sorted({(c.presentation, c.graph) for c in conds if isinstance(c, ExecutionCondition)},
                   key=lambda x: (x[0], x[1] != 'certified', x[1]))
    out = {'designs': [], 'executions': [], 'checks': []}
    for p in design_pres:
        out['designs'] += run_design(DesignCondition('oracle', 'off', p, full), unit_records, _oracle, cases, log)
    seen: Dict[str, set] = {}
    for p, g in pairs:
        tally = [0]
        group = seen.setdefault(p, set())

        def factory(agent, flavor, group=group, tally=tally):
            c = PromptSolverClient(flavor)
            solvers.append(c)
            return _Counting(c, group, tally)
        before = [0]

        def count(row, tally=tally, before=before):
            row['unique_calls'] = tally[0] - before[0]
            before[0] = tally[0]
        out['executions'] += run_execution(config, ExecutionCondition('solver', 'off', p, g, full), unit_records,
                                           factory, 'prompt-solver', log=log, after=count)
    for c in conds:
        if isinstance(c, CheckCondition):
            oracle = [dict(d, condition=c.design.name) for d in out['designs']
                      if d['presentation'] == c.design.presentation]
            rows = run_design_check(config, CheckCondition(c.design, 'solver', 'off', c.units), oracle,
                                    unit_records, lambda a, f: PromptSolverClient(f), 'prompt-solver')
            out['checks'] += [dict(r, check=c.name) for r in rows]
    out['unreadable_prompt_lines'] = sum(len(c.unreadable) for c in solvers)
    return out


def dry_checks(dry: Mapping) -> dict:
    """What must hold offline: every oracle design correct; the prompt-only solver,
    which derives exactly what its prompt allows, succeeds on a graph and case if
    and only if the symbolic ground truth says it can; every prompt line readable."""
    e = dry['executions']
    return {'oracle_designs_not_correct': sum(not correct(d) for d in dry['designs']),
            'solver_disagrees_with_ground_truth': sum(x['solved'] != x['solvable'] for x in e),
            'certified_runs_unsolved': sum(not x['solved'] for x in e if x['graph'] == 'certified'),
            'check_runs_unsolved': sum(not x['solved'] for x in dry['checks']),
            'unreadable_prompt_lines': dry['unreadable_prompt_lines']}


# -- the cost estimate ------------------------------------------------------------


def _unit_ids(config: Mapping, n: int, memo: Dict[int, set]) -> set:
    if n not in memo:
        memo[n] = {r.id for rs in units(config, n).values() for r in rs}
    return memo[n]


def estimate(config: Mapping, dry: Mapping, measured: Optional[Mapping] = None,
             cap: Optional[int] = None) -> dict:
    """Calls and cost (USD) of every condition, per block, from the dry run.

    Input tokens are the measured prompt characters over ``CHARS_PER_TOKEN``.
    Output tokens per call: ``measured[(kind, model, reasoning)]`` when given
    (the pilot: completion tokens, reasoning included), else the assumptions of
    ``[estimate]``. ``worst`` takes every design reply at its cap, no execution
    reused through the cache, and every rounds run to its last round."""
    est, g = config.get('estimate', {}), config['generation']
    measured = measured or {}
    memo: Dict[int, set] = {}
    designs, executions, checks = dry['designs'], dry['executions'], dry['checks']
    oracle_reply_tokens = st.mean(d['reply_chars'] for d in designs) / CHARS_PER_TOKEN
    blocks = {}
    for block, conds in study_conditions(config, best=config.get('estimate', {}).get('best_assumed'),
                                         cap=cap).items():
        rows = []
        for c in conds:
            if isinstance(c, DesignCondition):
                m = model(config, c.planner)
                ids = _unit_ids(config, c.units, memo)
                ds = [d for d in designs if d['presentation'] == c.presentation and d['record'] in ids]
                tin = sum(d['prompt_chars'] for d in ds) / CHARS_PER_TOKEN
                out = measured.get(('design', c.planner, c.reasoning),
                                   est.get('design_reply_tokens', oracle_reply_tokens)
                                   + (est.get('design_reasoning_tokens', 1000) if c.reasoning == 'on' else 0))
                calls, unique, worst_out = len(ds), len(ds), g['max_tokens'][c.reasoning]
                worst_calls = calls
            else:
                m = model(config, c.executor)
                if isinstance(c, ExecutionCondition):
                    ids = _unit_ids(config, c.units, memo)
                    es = [x for x in executions if x['presentation'] == c.presentation and x['graph'] == c.graph
                          and x['record'] in ids]
                else:
                    ids = _unit_ids(config, c.units, memo)
                    es = [x for x in checks if x['check'] == c.name and x['record'] in ids]
                calls = sum(x['calls'] for x in es)
                unique = sum(x.get('unique_calls', x['calls']) for x in es if x.get('executed', True))
                worst_calls = sum(x['calls'] if x.get('protocol') != 'rounds' else
                                  MAX_ROUNDS * (1 if x['graph'] == 'single' else x['agents']) for x in es)
                tin = sum(x['prompt_chars'] for x in es) / CHARS_PER_TOKEN
                out = measured.get(('agent', c.executor, c.reasoning),
                                   est.get('agent_reply_tokens', 150)
                                   + (est.get('reasoning_tokens', 1000) if c.reasoning == 'on' else 0))
                worst_out = out
            pin, pout = m['prices']
            per_in = tin / max(1, calls)
            cost = unique * (per_in * pin + out * pout) / 1e6
            worst = worst_calls * (per_in * pin + worst_out * pout) / 1e6
            rows.append({'condition': c.name, 'units': c.units, 'calls': calls, 'paid_calls': unique,
                         'input_tokens_per_call': per_in, 'output_tokens_per_call': out,
                         'cost_usd': cost, 'worst_usd': worst})
        blocks[block] = {'conditions': rows, 'cost_usd': sum(r['cost_usd'] for r in rows),
                         'worst_usd': sum(r['worst_usd'] for r in rows),
                         'calls': sum(r['calls'] for r in rows), 'paid_calls': sum(r['paid_calls'] for r in rows)}
    return {'blocks': blocks, 'cost_usd': sum(b['cost_usd'] for b in blocks.values()),
            'worst_usd': sum(b['worst_usd'] for b in blocks.values()),
            'assumptions': {'chars_per_token': CHARS_PER_TOKEN, 'oracle_reply_tokens': oracle_reply_tokens,
                            **{k: v for k, v in est.items()},
                            'measured': {'-'.join(k): v for k, v in measured.items()}}}


# -- checks that settle D10, D3 and D12 --------------------------------------------


def check_models(config: Mapping, listing: Sequence[Mapping]) -> dict:
    """Compare the configured models with a provider model list (OpenRouter's public
    ``/models``): each identifier exists, resolves to the pinned dated snapshot,
    accepts the reasoning parameter, and costs what the configuration assumes."""
    by_id = {m['id']: m for m in listing}
    out = {}
    for m in config['models']:
        entry = by_id.get(m['id'])
        if entry is None:
            out[m['label']] = {'id': m['id'], 'listed': False, 'ok': False}
            continue
        prices = [round(float(entry['pricing'][k]) * 1e6, 6) for k in ('prompt', 'completion')]
        row = {'id': m['id'], 'listed': True, 'canonical': entry.get('canonical_slug'),
               'canonical_pinned': m.get('canonical'),
               'reasoning_parameter': 'reasoning' in (entry.get('supported_parameters') or ()),
               'prices_listed': prices, 'prices_configured': list(m['prices'])}
        row['ok'] = (row['reasoning_parameter'] and row['canonical'] == m.get('canonical')
                     and all(abs(a - b) < 1e-9 for a, b in zip(prices, m['prices'])))
        if m.get('free_id'):
            free = by_id.get(m['free_id'])
            row['free_id'] = m['free_id']
            row['free_canonical'] = free.get('canonical_slug') if free else None
            row['free_ok'] = bool(free) and free.get('canonical_slug') == m.get('canonical') and all(
                float(free['pricing'][k]) == 0 for k in ('prompt', 'completion'))
            row['ok'] = row['ok'] and row['free_ok']
        out[m['label']] = row
    return out


def measured_tokens(designs: Sequence[Mapping], executions: Sequence[Mapping]) -> Dict[tuple, float]:
    """Mean completion tokens per paid call (reasoning included), per kind, model and reasoning."""
    acc: Dict[tuple, List[float]] = {}
    for d in designs:
        u = d.get('usage') or {}
        if u and not u.get('from_cache'):
            acc.setdefault(('design', d['model'], d['reasoning']), []).append(u.get('output_tokens') or 0)
    for e in executions:
        t = e.get('tokens')
        if e.get('executed') and t and e.get('calls'):
            acc.setdefault(('agent', e['model'], e['reasoning']), []).extend([t['output'] / e['calls']] * e['calls'])
    return {k: sum(v) / len(v) for k, v in acc.items()}


def part_report(config: Mapping, designs: Sequence[Mapping], executions: Sequence[Mapping],
                dry: Optional[Mapping] = None) -> dict:
    """What a paid part measured, against the checks of the configuration.

    D3: the share of replies that hit the cap, per condition (design calls and
    agent calls), flagged above ``checks.max_truncation``. D10/D2: with reasoning
    off no reasoning tokens may be reported, with reasoning on some must be.
    D12: the estimate of the whole study re-computed with the measured output
    lengths, and the ceiling ``checks.ceiling_factor`` times it."""
    checks = config.get('checks', {})
    limit = checks.get('max_truncation', .05)
    per: Dict[str, Dict[str, float]] = {}
    reasoning: Dict[Tuple[str, str], List[float]] = {}
    spent: Dict[str, float] = {}
    errors = sum(1 for x in list(designs) + list(executions) if x.get('api_error'))
    if errors:
        flags_pre = ['API: {} rows hold a provider error; rerun the part to re-request only those'.format(errors)]
    else:
        flags_pre = []
    for d in designs:
        u = d.get('usage') or {}
        a = per.setdefault(d['condition'], {'calls': 0, 'truncated': 0, 'unparsed': 0})
        a['calls'] += 1
        a['truncated'] += u.get('stop_reason') == 'max_tokens'
        a['unparsed'] += not d['score'].get('parsed', False)
        reasoning.setdefault((d['model'], d['reasoning']), []).append(u.get('reasoning_tokens') or 0)
        if not u.get('from_cache'):
            spent[d['condition']] = spent.get(d['condition'], 0.0) + float(u.get('cost_usd') or 0)
    for e in executions:
        if not e.get('executed') or not e.get('calls'):
            continue
        a = per.setdefault(e['condition'], {'calls': 0, 'truncated': 0, 'unparsed': 0})
        a['calls'] += e['calls']
        a['truncated'] += e.get('truncated', 0)
        a['unparsed'] += e.get('unparsed_replies', 0)
        if e.get('tokens'):
            reasoning.setdefault((e['model'], e['reasoning']), []).append(e['tokens']['reasoning'] / e['calls'])
        spent[e['condition']] = spent.get(e['condition'], 0.0) + float(e.get('paid_usd', e.get('cost_usd')) or 0)
    table, flags = [], list(flags_pre)
    for condition, a in sorted(per.items()):
        rate = a['truncated'] / a['calls'] if a['calls'] else 0.0
        table.append({'condition': condition, 'calls': a['calls'], 'truncation': rate,
                      'parse_failure': a['unparsed'] / a['calls'] if a['calls'] else 0.0,
                      'spent_usd': spent.get(condition, 0.0)})
        if rate > limit:
            flags.append('D3: {} truncates {:.0%} of replies (limit {:.0%}): raise the cap'.format(
                condition, rate, limit))
    for (m, r), values in sorted(reasoning.items()):
        mean = sum(values) / len(values)
        if r == 'off' and mean > 0:
            flags.append('D10: {} reports reasoning tokens with reasoning off'.format(m))
        if r == 'on' and mean == 0:
            flags.append('D10: {} reports no reasoning tokens with reasoning on'.format(m))
    measured = measured_tokens(designs, executions)
    out = {'per_condition': table, 'measured_tokens_per_call': {'-'.join(k): v for k, v in measured.items()},
           'flags': flags}
    if dry is not None and measured:
        again = estimate(config, dry, measured)
        out['estimate'] = {b: {'cost_usd': v['cost_usd'], 'worst_usd': v['worst_usd']}
                           for b, v in again['blocks'].items()}
        out['estimate_usd'] = again['cost_usd']
        out['estimate_worst_usd'] = again['worst_usd']
        out['ceiling_usd'] = checks.get('ceiling_factor', 2.0) * again['cost_usd']
        out['assumptions'] = again['assumptions']
    return out
