"""The execution graph X*: who acts when, along the certified proof.

E* says which agent must be able to talk to which. X* adds *when*. At step
resolution the certified proof D*, each step labelled by its owner and each
certified transmission an edge between owners, is a unique partial order;
concurrent steps are simply incomparable. X* groups each agent's steps into
visits (an agent acting once: firing the steps assigned to that visit and
sending what others need), with edges from the visit that sends a certified
fact to the visit that uses it, plus each agent's consecutive visits.

Lower-bound grouping. For a step s owned by a, r(s) is the largest number of
maximal a-segments on a dependency path of D* ending at s (a placed fact is a
segment of its holder): every valid schedule fires s at a visit >= r(s)
(the path lower bound, Proposition 1 of the paper). X* assigns every step to
visit r(s), sends a placed fact at its holder's first visit and places the
acceptance of a delivered query by the same rule. When this grouping is a
valid schedule (its visit graph is acyclic), it is the pointwise-least valid
schedule, hence unique and minimal in every agent's visits. It need not be
valid: with crossed chains (A: L->P, U->V; B: P->R, M->U; C: R & V->Q) every
r(s) is 1 but A and B cannot both act once, and two incomparable schedules
(A:2,B:1) and (A:1,B:2) are each optimal. Such instances lie outside the
schedule-certified track: :func:`execution_graph` raises
:class:`ScheduleDomainError` for them. Channels and transmissions remain
defined. Every released instance is on the track.

Conventions. Acceptance of the query is an explicit event: the visit that
fires the query step when the answering agent derives it, a separate
acceptance visit when the query is delivered, and none when the answering
agent holds the query initially (zero visits, solved at start). A proof
local to one agent keeps its visit node even though it has no edges, so
:meth:`ExecutionGraph.labelled` (edges only, kept for compatibility) loses
it; :meth:`ExecutionGraph.to_document` and :meth:`ExecutionGraph.complete`
do not. X* is defined only on the unique-producer track with one complete
minimal proof; :func:`execution_graph` refuses anything else.

Version 1 of this module used a round-based reference scheduler with a
name-order tie-break; it agreed with X* on 68 of the 72 released single cases
and used one extra visit on the other four.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, FrozenSet, List, Optional, Set, Tuple

from ..core.instance import Instance

Visit = Tuple[str, int]          # (agent, k): the agent's k-th visit, k >= 1

#: Identifier of the reference scheduler below; bump it if its tie-breaks change.
SCHEDULER = 'proofflow.lower-bound-visits/3'
DOCUMENT_VERSION = 1


class ScheduleDomainError(ValueError):
    """The instance has certified channels but no lower-bound schedule: outside the schedule-certified track."""


@dataclass(frozen=True)
class ExecutionGraph:
    """Visits and their precedence edges; equality compares ``(nodes, edges)``.

    ``actions`` maps each visit to the steps it fires and the facts it sends,
    ``acceptance`` is the visit at which the answering agent accepts the query
    (``None`` when it holds the query initially), and ``scheduler`` names the
    reference schedule that produced the graph.
    """

    nodes: FrozenSet[Visit]
    edges: FrozenSet[Tuple[Visit, Visit]]
    actions: Tuple[Tuple[Visit, Tuple[str, ...], Tuple[str, ...]], ...] = field(default=(), compare=False)
    acceptance: Optional[Visit] = field(default=None, compare=False)
    answering_agent: Optional[str] = field(default=None, compare=False)
    scheduler: str = field(default=SCHEDULER, compare=False)

    @property
    def solved_at_start(self) -> bool:
        return self.acceptance is None and not self.nodes

    def complete(self) -> Tuple[FrozenSet[str], FrozenSet[Tuple[str, str]]]:
        """The complete comparable object: labelled nodes and edges."""
        name = lambda v: f'{v[0]}#{v[1]}'
        return frozenset(map(name, self.nodes)), self.labelled()

    def to_document(self) -> dict:
        """Versioned complete serialization (nodes, edges, actions, acceptance)."""
        name = lambda v: f'{v[0]}#{v[1]}'
        return {'version': DOCUMENT_VERSION, 'scheduler': self.scheduler,
                'nodes': sorted(map(name, self.nodes)),
                'edges': sorted([name(a), name(b)] for a, b in self.edges),
                'actions': {name(v): {'fire': list(fire), 'send': list(send)}
                            for v, fire, send in sorted(self.actions)},
                'acceptance': {'agent': self.answering_agent,
                               'visit': name(self.acceptance) if self.acceptance else None,
                               'solved_at_start': self.solved_at_start}}

    @property
    def visits(self) -> Dict[str, int]:
        out: Dict[str, int] = {}
        for agent, k in self.nodes:
            out[agent] = max(out.get(agent, 0), k)
        return out

    @property
    def single_pass(self) -> bool:
        return all(k <= 1 for k in self.visits.values())

    def labelled(self) -> FrozenSet[Tuple[str, str]]:
        name = lambda v: f'{v[0]}#{v[1]}'
        return frozenset((name(a), name(b)) for a, b in self.edges)


def execution_graph(instance: Instance) -> ExecutionGraph:
    """X* of one instance: every step at its path lower bound.

    Raises ``ValueError`` outside the unique-producer track and
    :class:`ScheduleDomainError` when the lower-bound grouping is not a valid
    schedule (outside the schedule-certified track).
    """
    theory, ownership = instance.theory, instance.ownership
    proofs = instance.proofs()
    if not instance.unique_producer_report().holds or not proofs.complete or len(proofs.proofs) != 1:
        raise ValueError('X* needs unique producers and exactly one complete minimal proof; '
                         'no proof is selected implicitly')
    proof = proofs.proofs[0]
    req = instance.requirements().exact()
    owner = {s: ownership.of_step(theory, s) for s in proof.steps}
    producer_step = {s.conclusion: s for s in proof.steps}
    answerer = ownership.answering_agent
    bound = visit_lower_bound(instance)
    fired = {s: (owner[s], bound[s]) for s in proof.steps}

    def source(atom) -> Visit:
        s = producer_step.get(atom)
        return fired[s] if s is not None else (ownership.of_fact(theory, atom), 1)
    q = instance.query
    holder = source(q)
    if holder[0] == answerer:
        # Derived by the answering agent (accepted in that visit) or held initially (no visit).
        acceptance = holder if q in producer_step else None
    else:
        # Delivered: the acceptance is a step of the answerer whose premise is q.
        acceptance = (answerer, visit_lower_bound(instance, accept=True)[None])
    uses = [(fired[s], p) for s in proof.steps for p in s.premises]
    if acceptance is not None and holder[0] != answerer:
        uses.append((acceptance, q))
    nodes: Set[Visit] = set(fired.values()) | ({acceptance} if acceptance else set())
    edges: Set[Tuple[Visit, Visit]] = set()
    for user, p in uses:
        src = source(p)
        if src[0] != user[0]:
            nodes.add(src)
            edges.add((src, user))
    for agent, k in list(nodes):
        for j in range(1, k):
            nodes.add((agent, j))
    for agent, k in nodes:
        if k > 1:
            edges.add(((agent, k - 1), (agent, k)))
    if _has_cycle(nodes, edges):
        raise ScheduleDomainError('the path lower bound is not attainable at every step: the instance has '
                                  'certified channels but lies outside the schedule-certified track')
    sent_at = {t: source(t.atom) for t in req.transmissions}
    actions = tuple((v, tuple(sorted(str(s.conclusion) for s in proof.steps if fired[s] == v)),
                     tuple(sorted(str(t) for t in req.transmissions if sent_at[t] == v)))
                    for v in sorted(nodes))
    return ExecutionGraph(frozenset(nodes), frozenset(edges), actions, acceptance, answerer)


def _has_cycle(nodes, edges) -> bool:
    out: Dict[Visit, List[Visit]] = {v: [] for v in nodes}
    for u, v in edges:
        out[u].append(v)
    state: Dict[Visit, int] = {}
    for root in sorted(nodes):
        if root in state:
            continue
        stack = [(root, iter(out[root]))]
        state[root] = 1
        while stack:
            v, it = stack[-1]
            w = next(it, None)
            if w is None:
                state[v] = 2
                stack.pop()
            elif state.get(w) == 1:
                return True
            elif w not in state:
                state[w] = 1
                stack.append((w, iter(out[w])))
    return False


def visit_lower_bound(instance: Instance, accept: bool = False) -> Dict:
    """Per step s: the largest number of times a dependency path of D* ending at s
    enters the owner of s (a placed fact counts as a segment of the agent holding it).

    Every valid grouping fires s at a visit at least this late, since each re-entry
    follows a visit of another agent that depends on the owner's previous visit.
    X* fires every step exactly at this bound when that grouping is valid, which
    makes it the pointwise-least valid grouping and so minimal in every agent's
    visits; :func:`execution_graph` refuses the instance otherwise.
    """
    theory, ownership = instance.theory, instance.ownership
    proof = instance.proofs().proofs[0]
    owner = {s: ownership.of_step(theory, s) for s in proof.steps}
    producer_step = {s.conclusion: s for s in proof.steps}
    memo: Dict = {}

    def segments(atom, agent) -> int:
        key = (atom, agent)
        if key not in memo:
            s = producer_step.get(atom)
            if s is None:
                memo[key] = int(ownership.of_fact(theory, atom) == agent)
            else:
                here = owner[s] == agent
                best = int(here)
                for p in s.premises:
                    ps = producer_step.get(p)
                    p_owner = owner[ps] if ps is not None else ownership.of_fact(theory, p)
                    best = max(best, segments(p, agent) + int(here and p_owner != agent))
                memo[key] = best
        return memo[key]
    out = {s: segments(s.conclusion, owner[s]) for s in proof.steps}
    if accept:  # acceptance of a delivered query: a step of the answerer whose premise is q
        a, q = ownership.answering_agent, instance.query
        qs = producer_step.get(q)
        q_owner = owner[qs] if qs is not None else ownership.of_fact(theory, q)
        out[None] = max(1, segments(q, a) + int(q_owner != a))
    return out


def family_execution_graph(family) -> FrozenSet[Tuple[str, str]] | None:
    """Labelled X* edges of a certified family, or None if they differ across Omega.

    Compares edge sets only; :func:`schedule_invariance` compares complete
    ``(nodes, edges)`` objects.
    """
    reference = None
    for episode in family.episodes():
        x = execution_graph(family.compile(episode)).labelled()
        if reference is not None and x != reference:
            return None
        reference = x
    return reference


@dataclass(frozen=True)
class ScheduleCertificate:
    """Reference-schedule invariance of a family, a contract separate from channels.

    ``certify()`` establishes channel invariance (E* equal across Omega).
    This additionally asks whether the complete execution graph (nodes and
    edges) under the named scheduler is the same for every episode. Only a
    family-level exact schedule target needs it.
    """

    family_id: str
    channels: FrozenSet[Tuple[str, str]]
    scheduler: str
    invariant: bool
    episodes_checked: int
    graph: Optional[ExecutionGraph] = None
    witnesses: Tuple[str, ...] = ()

    def to_document(self) -> dict:
        return {'family_id': self.family_id, 'channels': sorted(map(list, self.channels)),
                'scheduler': self.scheduler, 'invariant': self.invariant,
                'episodes_checked': self.episodes_checked,
                'graph': self.graph.to_document() if self.graph is not None else None,
                'witnesses': list(self.witnesses)}


def schedule_invariance(family) -> ScheduleCertificate:
    """Check complete X* equality over every episode of a channel-certified family."""
    reference, ref_id, witness, count = None, None, (), 0
    for episode in family.episodes():
        graph = execution_graph(family.compile(episode))
        count += 1
        if reference is None:
            reference, ref_id = graph, episode.episode_id
        elif (graph.complete(), graph.acceptance) != (reference.complete(), reference.acceptance):
            witness = (ref_id, episode.episode_id)
            break
    return ScheduleCertificate(family.certificate.family_id, family.certificate.channels, SCHEDULER,
                               not witness, count, None if witness else reference, witness)
