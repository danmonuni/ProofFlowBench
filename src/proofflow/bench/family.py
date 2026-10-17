"""Prospective benchmark sessions: grouped splits, training access, freeze, test.

This is an in-process experiment contract, not a security sandbox for hostile
Python code. The learner-facing methods return copies without evaluator labels.
The evaluator owns the family and test set; external files keep these separate.
"""
from __future__ import annotations

import json
import math
import random
import time
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from types import MappingProxyType
from typing import Any, Callable, FrozenSet, Iterable, Mapping, Optional, Sequence, Tuple

from ..core.instance import Instance
from ..generation.families import CertifiedFamily, Episode, FamilyViolation
from ..logics.operational_el import digest
from ..runtime.agents import Agent, FixedChannelPolicy
from ..runtime.engine import RunConfig, run, symbolic_agents
from ..serialization.views import public_document, trace_document
from ..topology.reachability import Channel
from .metrics import evaluate_run, score_graph
from .splits import LeakageError
from .tracks import InformationAccess


def graph_edges(value: Iterable[Sequence[str]], agents: Sequence[str]) -> FrozenSet[Channel]:
    edges = []
    for pair in value:
        if (not isinstance(pair, (tuple, list)) or len(pair) != 2
                or not all(isinstance(x, str) for x in pair)):
            raise ValueError('each channel must be a pair of agent identifiers')
        i, j = pair
        if i not in agents or j not in agents or i == j:
            raise ValueError('channel must connect two distinct known agents')
        edges.append((i, j))
    if len(set(edges)) != len(edges):
        raise ValueError('duplicate channels')
    return frozenset(edges)


def acyclic(edges: Iterable[Channel], agents: Sequence[str]) -> bool:
    parents = {a: set() for a in agents}
    for i, j in edges:
        parents[j].add(i)
    while parents:
        ready = {a for a, incoming in parents.items() if not incoming}
        if not ready:
            return False
        parents = {a: incoming - ready for a, incoming in parents.items() if a not in ready}
    return True


@dataclass(frozen=True)
class EpisodeSplit:
    groups: Mapping[str, Tuple[Episode, ...]]
    mode: str
    seed: int

    def __post_init__(self) -> None:
        object.__setattr__(self, 'groups', MappingProxyType({k: tuple(v) for k, v in self.groups.items()}))
        self.check()

    def check(self) -> None:
        if self.mode not in ('within-team', 'across-team'):
            raise ValueError('split mode must declare the generalisation claim')
        seen = {}
        for group, episodes in self.groups.items():
            for e in episodes:
                key = e.semantic_id if self.mode == 'within-team' else e.family_id
                if key in seen and seen[key] != group:
                    raise LeakageError('semantic episode or family crosses split boundary')
                seen[key] = group
        if self.mode == 'within-team':
            families = {e.family_id for rows in self.groups.values() for e in rows}
            if len(families) != 1:
                raise ValueError('within-team splits require exactly one fixed family')

    def to_document(self) -> dict:
        return {'mode': self.mode, 'seed': self.seed,
                'groups': {name: [{'episode_id': e.episode_id, 'semantic_id': e.semantic_id,
                                   'family_id': e.family_id} for e in rows]
                           for name, rows in self.groups.items()}}


def split_episodes(episodes: Sequence[Episode], fractions: Mapping[str, float] | None = None,
                   seed: int = 0, mode: str = 'within-team') -> EpisodeSplit:
    fractions = dict(fractions or {'train': .6, 'validation': .2, 'test': .2})
    if (not fractions or any(not math.isfinite(v) or v <= 0 for v in fractions.values())
            or abs(sum(fractions.values()) - 1) > 1e-9):
        raise ValueError('split fractions must be positive, finite and sum to one')
    if len({e.episode_id for e in episodes}) != len(episodes):
        raise ValueError('duplicate episode identifiers')
    key_of = lambda e: e.family_id if mode == 'across-team' else e.semantic_id
    keys = sorted({key_of(e) for e in episodes})
    if len(keys) < len(fractions):
        raise ValueError('not enough independent groups for nonempty requested splits')
    random.Random(seed).shuffle(keys)
    names = list(fractions)
    # Reserve one independent group per split, then apportion the remainder.
    remaining = len(keys) - len(names)
    allocations = {n: 1 + int(remaining * fractions[n]) for n in names}
    residual = len(keys) - sum(allocations.values())
    ranked = sorted(names, key=lambda n: (-(remaining * fractions[n] % 1), names.index(n)))
    for n in ranked[:residual]:
        allocations[n] += 1
    assignment = {}
    offset = 0
    for n in names:
        assignment.update({k: n for k in keys[offset:offset + allocations[n]]})
        offset += allocations[n]
    return EpisodeSplit({n: tuple(e for e in episodes if assignment[key_of(e)] == n)
                         for n in names}, mode, seed)


@dataclass(frozen=True)
class FrozenGraph:
    family_id: str
    channels: FrozenSet[Channel]
    method: str
    access: InformationAccess
    policy: str
    scheduler: str
    training_ids: Tuple[str, ...]
    validation_ids: Tuple[str, ...]
    exploration_used: int
    exploration_budget: int
    frozen_at: str
    allow_cycles: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, 'channels', frozenset(tuple(e) for e in self.channels))
        object.__setattr__(self, 'training_ids', tuple(self.training_ids))
        object.__setattr__(self, 'validation_ids', tuple(self.validation_ids))

    def to_document(self) -> dict:
        return {'family_id': self.family_id, 'channels': sorted(map(list, self.channels)),
                'method': self.method, 'access': asdict(self.access), 'policy': self.policy,
                'scheduler': self.scheduler, 'training_ids': list(self.training_ids),
                'validation_ids': list(self.validation_ids), 'exploration_used': self.exploration_used,
                'exploration_budget': self.exploration_budget, 'frozen_at': self.frozen_at,
                'allow_cycles': self.allow_cycles, 'scope': 'family'}

    @property
    def fingerprint(self) -> str:
        return digest(self.to_document())


class SessionStateError(RuntimeError):
    pass


# A team factory is evaluator-owned, not supplied by a graph learner at test time.
TeamFactory = Callable[[Instance, FrozenSet[Channel]], Mapping[str, Agent]]


def direct_team(instance: Instance, channels: FrozenSet[Channel]) -> Mapping[str, Agent]:
    class DirectPolicy(FixedChannelPolicy):
        def __init__(self, agent):
            super().__init__(channels)
            self.sendable = instance.ownership.facts_of(instance.theory, agent) | frozenset(
                s.conclusion for s in instance.local_steps(agent))

        def sends(self, ctx, held):
            return super().sends(ctx, held & self.sendable)
    return symbolic_agents(instance, DirectPolicy)


def _token_usage(team: Mapping[str, Agent]) -> dict:
    """Sum provider-reported usage over a team's LLM agents, or say why not."""
    logs = [agent.log for agent in team.values() if hasattr(agent, 'log')]
    if not logs:
        return {'token_usage': None, 'token_usage_note': 'symbolic team: no model calls'}
    per_agent = [log.tokens() for log in logs if log.calls]  # uncalled agents spent nothing
    if not per_agent:
        return {'token_usage': None, 'token_usage_note': 'no model calls were made'}
    if any(t is None for t in per_agent):
        return {'token_usage': None, 'token_usage_note': 'the client reported no usage for some calls'}
    total = {k: sum(t[k] for t in per_agent) for k in per_agent[0]}
    return {'token_usage': total, 'token_usage_note': 'provider-reported; cached replays counted separately'}


def _reason_category(reason: str) -> str:
    """A rejection reason without the rule handle or atoms the claimant submitted."""
    for marker, category in (('does not own rule', 'unowned rule'), ('owns no rule', 'unowned conclusion'),
                             ('premises not locally available', 'premises not locally available'),
                             ('proof-carrying', 'proof reference rejected'),
                             ('submitted premises', 'proof reference rejected')):
        if marker in reason:
            return category
    return 'rejected'


def _json_metrics(metrics) -> dict:
    def convert(value):
        if isinstance(value, (set, frozenset, tuple)):
            return sorted(value) if isinstance(value, (set, frozenset)) else list(value)
        raise TypeError(type(value).__name__)
    result = json.loads(json.dumps(asdict(metrics), default=convert))
    result['communication']['excess_messages'] = metrics.communication.excess_messages
    result['communication']['excess_ratio'] = metrics.communication.excess_ratio
    return result


class FamilySession:
    """A single immutable-graph evaluation lifecycle for one invariant family.

    Access contract (in-process, enforced by these methods, not a security
    boundary against code that reaches private attributes):

    *   ``explore`` returns the episode id and channels. With ``transcripts``
        it adds the trace without ``holdings``; the trace keeps ``solved``,
        ``stop_reason``, ``rounds``, counts and all messages, which are
        treated as intrinsically public execution facts even when
        ``rewards`` is false (``rewards`` only adds the top-level ``solved``
        signal that outcome-driven learners are allowed to use). Without
        ``structured_claims`` claims and rejections are removed; with it,
        initial claims are removed, and without ``proof_references`` every
        submitted proof reference is redacted consistently: ``rule_id``,
        ``premise_refs`` and ``premises_match`` from claims, and the reason of
        a rejection is reduced to its category (no rule handles).
    *   ``reward`` is a *privileged labelled* reward: it prices extra edges
        against the evaluator's reference channels E*, which is distinct from
        observed success minus graph size. Learners using it must declare it.
    """

    def __init__(self, family: CertifiedFamily, split: EpisodeSplit,
                 access: InformationAccess = InformationAccess(), exploration_budget: int = 0,
                 max_rounds: int = 50, max_messages: int | None = None, patience: int = 0,
                 team_factory: TeamFactory = direct_team, policy_name: str = 'direct-all-owned') -> None:
        split.check()
        if split.mode != 'within-team':
            raise ValueError('family sessions use within-team splits; group families externally for transfer')
        if not all(split.groups.get(n) for n in ('train', 'validation', 'test')):
            raise ValueError('train, validation, and test must each be nonempty')
        if exploration_budget < 0 or max_rounds < 1 or (max_messages is not None and max_messages < 0):
            raise ValueError('invalid benchmark budget')
        for rows in split.groups.values():
            for episode in rows:
                family.spec.validate_episode(episode)
        self._family = family
        self._split = split
        self.access = access
        self.exploration_budget = exploration_budget
        self.exploration_used = 0
        self.max_rounds = max_rounds
        self.max_messages = max_messages
        self.patience = patience
        self._team_factory = team_factory
        self._policy_name = policy_name
        self._frozen = None
        self._tested = False
        self._explorations = []

    @property
    def agents(self) -> Tuple[str, ...]:
        return self._family.spec.team.agents

    def _training(self) -> None:
        if self._frozen is not None:
            raise SessionStateError('graph already frozen; training and tuning are closed')

    def learning_view(self, group: str = 'train') -> dict:
        self._training()
        if group not in ('train', 'validation'):
            raise SessionStateError('test views cannot be exposed before graph freeze')
        result = {'agents': list(self.agents), 'scope': 'family', 'group': group,
                  'access': asdict(self.access),
                  'episodes': [{'episode_id': e.episode_id} for e in self._split.groups[group]]}
        if self.access.prompts or self.access.private_theories:
            # Reading every local theory is declared specification access.
            result['skills'] = {a: list(self._family.spec.team.skill_view(a)) for a in self.agents}
            result['episodes'] = [public_document(self._family.compile(e), self.max_messages)
                                  for e in self._split.groups[group]]
        return result

    def _execute(self, episode: Episode, edges: FrozenSet[Channel]) -> dict:
        instance = self._family.compile(episode)
        team = dict(self._team_factory(instance, edges))
        started = time.perf_counter()
        trace = run(instance, team, RunConfig(channels=edges, max_rounds=self.max_rounds,
                                              patience=self.patience,
                                              max_messages=self.max_messages))
        metrics = evaluate_run(instance, trace, condition=self._policy_name, predicted_graph=edges,
                               elapsed_seconds=time.perf_counter() - started)
        logs = {a: {**asdict(agent.log), 'parser_coverage': agent.log.parser_coverage,
                    'model': agent.model, 'system_prompt': agent.system}
                for a, agent in team.items() if hasattr(agent, 'log')}
        from .explanation import explain_trace
        explanation = explain_trace(instance, trace).to_document()
        return {'episode_id': episode.episode_id, 'semantic_id': episode.semantic_id,
                'explanation': explanation,
                'metrics': _json_metrics(metrics), 'trace': trace_document(trace),
                'inputs': public_document(instance, self.max_messages), 'llm_logs': logs,
                **_token_usage(team)}

    def explore(self, channels: Iterable[Channel], episode_id: str | None = None,
                group: str = 'train') -> dict:
        self._training()
        if not self.access.exploration_rollouts:
            raise PermissionError('exploration access was not declared')
        if group not in ('train', 'validation'):
            raise SessionStateError('test exploration is forbidden')
        if self.exploration_used >= self.exploration_budget:
            raise SessionStateError('exploration budget exhausted')
        edges = graph_edges(channels, self.agents)
        full = frozenset((i, j) for i in self.agents for j in self.agents if i != j)
        if edges != full and not self.access.interventions:
            raise PermissionError('channel interventions were not declared')
        rows = self._split.groups[group]
        episode = next((e for e in rows if e.episode_id == episode_id), None) if episode_id else rows[0]
        if episode is None:
            raise SessionStateError('episode is not in the declared training/validation group')
        self.exploration_used += 1
        record = self._execute(episode, edges)
        self._explorations.append(record)
        visible = {'episode_id': episode.episode_id, 'channels': sorted(edges)}
        if self.access.transcripts:
            transcript = dict(record['trace'])
            transcript.pop('holdings', None)  # Private state is not a transcript.
            if not self.access.structured_claims:
                transcript.pop('claims', None)
                transcript.pop('rejected', None)
            else:
                transcript['claims'] = [dict(c) for c in transcript['claims']
                                        if c['kind'] != 'initial']
                if not self.access.proof_references:
                    for claim in transcript['claims']:
                        claim.pop('rule_id', None)
                        claim.pop('premise_refs', None)
                        claim.pop('premises_match', None)
                    transcript['rejected'] = [{**r, 'reason': _reason_category(r['reason'])}
                                              for r in transcript.get('rejected', ())]
            visible['trace'] = transcript
        if self.access.rewards:
            visible['solved'] = record['trace']['solved']
        return visible

    def supervised_examples(self, group: str = 'train') -> list:
        self._training()
        if group not in ('train', 'validation'):
            raise SessionStateError('test labels cannot be exported for training')
        if not (self.access.private_theories and self.access.proof_references):
            raise PermissionError('SFT export requires declared private-theory and proof-label access')
        return [{'input': public_document(self._family.compile(e)),
                 'skills': {a: list(self._family.spec.team.skill_view(a)) for a in self.agents},
                 'target': {'channels': sorted(self._family.certificate.channels)},
                 'semantic_id': e.semantic_id, 'split': group}
                for e in self._split.groups[group]]

    def reward(self, channels: Iterable[Channel], episode_id: str | None = None,
               penalty: float = .1) -> float:
        """Bounded privileged labelled reward for training. Does not run or train a model.

        Symbolic sufficiency on a training episode, minus ``penalty`` per edge
        outside the evaluator's reference channels: it uses E*, so it is not
        an outcome-only signal.
        """
        self._training()
        if not self.access.rewards or not self.access.interventions:
            raise PermissionError('verifiable reward requires reward and intervention access')
        if not math.isfinite(penalty) or penalty < 0:
            raise ValueError('penalty must be finite and nonnegative')
        if self.exploration_used >= self.exploration_budget:
            raise SessionStateError('reward query budget exhausted')
        edges = graph_edges(channels, self.agents)
        rows = self._split.groups['train']
        episode = next((e for e in rows if e.episode_id == episode_id), None) if episode_id else rows[0]
        if episode is None:
            raise SessionStateError('reward is available only for training episodes')
        self.exploration_used += 1
        sufficient = score_graph(self._family.compile(episode), edges).sufficient
        extra = len(edges - self._family.certificate.channels)
        value = max(0.0, 1.0 - penalty * extra) if sufficient else 0.0
        self._explorations.append({'kind': 'symbolic-reward', 'episode_id': episode.episode_id,
                                   'channels': sorted(edges), 'penalty': penalty, 'reward': value})
        return value

    def freeze(self, channels: Iterable[Channel], method: str,
               allow_cycles: bool = False) -> FrozenGraph:
        self._training()
        edges = graph_edges(channels, self.agents)
        if not allow_cycles and not acyclic(edges, self.agents):
            raise ValueError('proposed graph cycles; no silent projection is performed')
        self._frozen = FrozenGraph(self._family.spec.fingerprint, edges, method, self.access,
                                   self._policy_name, 'synchronous-all-agents-v1',
                                   tuple(sorted({e.semantic_id for e in self._split.groups['train']})),
                                   tuple(sorted({e.semantic_id for e in self._split.groups['validation']})),
                                   self.exploration_used, self.exploration_budget,
                                   datetime.now(timezone.utc).isoformat(), allow_cycles)
        return self._frozen

    def evaluate(self, repetitions: int = 1) -> dict:
        if self._frozen is None:
            raise SessionStateError('freeze the graph before accessing test episodes')
        if self._tested:
            raise SessionStateError('this test evaluation is complete; no adaptive test reruns')
        if repetitions < 1:
            raise ValueError('repetitions must be positive and declared before evaluation')
        self._tested = True
        graph = self._frozen
        results = [dict(self._execute(e, graph.channels), repetition=r)
                   for r in range(repetitions) for e in self._split.groups['test']]
        successes = [x for x in results if x['trace']['solved']]
        return {'submission': graph.to_document(), 'freeze_id': graph.fingerprint,
                'split': self._split.to_document(), 'runs': results,
                'exploration': list(self._explorations),
                'budgets': {'max_rounds': self.max_rounds, 'max_messages': self.max_messages,
                            'repetitions': repetitions},
                'summary': {'runs': len(results), 'success_rate': len(successes) / len(results),
                            'messages_given_success': (sum(x['trace']['message_count'] for x in successes)
                                                       / len(successes) if successes else None),
                            'symbolically_sufficient': all(x['metrics']['structure']['sufficient']
                                                          for x in results),
                            'exact_recovery': graph.channels == self._family.certificate.channels,
                            'acyclic': acyclic(graph.channels, self.agents)}}


def active_pruning(session: FamilySession) -> FrozenSet[Channel]:
    """Outcome-only training interventions. No proof or reference-edge access."""
    if not session.access.rewards:
        raise PermissionError('active pruning needs observed success feedback')
    edges = frozenset((i, j) for i in session.agents for j in session.agents if i != j)
    if not session.explore(edges).get('solved'):
        raise ValueError('full training graph did not solve under the execution budget')
    for edge in sorted(edges):
        candidate = edges - {edge}
        if session.explore(candidate).get('solved'):
            edges = candidate
    return edges


def llm_team_factory(team_spec, client_factory, model: str, max_tokens: int = 16000,
                     flavor: str = 'symbolic', schemas_in_system: Optional[bool] = None,
                     skip_idle: bool = False, capabilities: str = 'ground',
                     tell_channels: bool = True, prompt_style: str = 'full') -> TeamFactory:
    """Fresh provider-neutral LLM agents for one presentation condition.

    ``client_factory(agent_id)`` must return a fresh client/session per
    episode. ``flavor`` is any name accepted by ``flavor_by_name``: one of the
    presentations abstract, symbolic, discursive, or a legacy flavor (nonce,
    domain, counterfactual, english); replies are parsed back through
    that flavor's checked round trip. ``capabilities='schema'`` shows each owned
    TBox axiom once with variables instead of every ground instance. The
    symbolic TBox text goes in the system prompt only for the symbolic flavor
    by default, since under another flavor it would leak the vocabulary the
    flavor replaces. With ``tell_channels`` each agent is told its outgoing
    channels in the frozen graph (and only those), as a static organisation
    would; without it, agents see every peer and learn of a missing channel
    only by its absence.
    """
    from ..flavor.flavor import flavor_by_name
    from ..runtime.llm import (COMPACT_SYSTEM, CompactJsonFormat, JsonActionFormat, LLMAgent,
                               SYSTEM_PROMPT)

    if schemas_in_system is None:
        schemas_in_system = flavor == 'symbolic'

    def build(instance, channels):
        presentation = flavor_by_name(instance.source, flavor)
        agents = {}
        for a in instance.agents:
            compact = prompt_style == 'compact'
            system = COMPACT_SYSTEM if compact else SYSTEM_PROMPT
            if schemas_in_system and not compact:
                system += '\nYour fixed TBox capabilities:\n' + '\n'.join(team_spec.skill_view(a))
            agents[a] = LLMAgent(instance, a, presentation, client_factory(a),
                                 response_format=CompactJsonFormat() if compact else JsonActionFormat(),
                                 model=model, prompt_style=prompt_style,
                                 max_tokens=max_tokens, system=system, with_directory=False,
                                 skip_idle=skip_idle, capabilities=capabilities,
                                 recipients=sorted(j for i, j in channels if i == a)
                                 if tell_channels else None)
        return agents
    return build
