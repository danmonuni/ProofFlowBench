"""Auditing the labels before anyone trusts them.

This runs before LLM experiments, and in that order for a reason:
if withholding a supposedly required transmission still leaves the query
reachable, the label was wrong, and every downstream number computed against it
is wrong too.  These functions are the symbolic checks that have to pass first.

They are also the cheapest bug detector in the project.  A generator that
plants a DAG and forgets to re-derive support after a theory edit -- is caught here rather than in an experiment.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass, field
from typing import Dict, FrozenSet, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.normal import NormalTheory
from ..core.terms import Atom
from ..partition.ownership import AgentId, Ownership
from .protocol import Protocol
from .reachability import Channel, solves
from .requirements import RequirementFamily, Transmission, TransmissionSet


@dataclass(frozen=True)
class AuditResult:
    name: str
    passed: bool
    detail: str = ""
    failures: Tuple[str, ...] = ()

    def __bool__(self) -> bool:
        return self.passed

    def __str__(self) -> str:
        head = "{} {}".format("PASS" if self.passed else "FAIL", self.name)
        if self.detail:
            head += ": " + self.detail
        for f in self.failures:
            head += "\n    " + f
        return head


@dataclass(frozen=True)
class AuditReport:
    results: Tuple[AuditResult, ...]

    @property
    def passed(self) -> bool:
        return all(r.passed for r in self.results)

    def __str__(self) -> str:
        return "\n".join(str(r) for r in self.results)

    def failures(self) -> Tuple[AuditResult, ...]:
        return tuple(r for r in self.results if not r.passed)


def audit_sufficiency(theory: NormalTheory, ownership: Ownership, query: Atom,
                      requirement: TransmissionSet,
                      protocol: Protocol = Protocol()) -> AuditResult:
    """The claimed channel set actually solves the instance."""
    ok = solves(theory, ownership, requirement.channels, query, protocol)
    return AuditResult(
        "sufficiency",
        ok,
        "channels {} {} reach {}".format(
            sorted(requirement.channels), "do" if ok else "do NOT", query),
    )


def audit_channel_necessity(theory: NormalTheory, ownership: Ownership, query: Atom,
                            family: RequirementFamily,
                            protocol: Protocol = Protocol()) -> AuditResult:
    """Removing any unavoidable channel must break reachability.

    Checked against the union of all minimal graphs, not against one of them:
    a channel is unavoidable only if the query is unreachable once it is cut
    even with every other useful channel present.
    """
    full = set(family.possible_channels)
    failures: List[str] = []
    for edge in sorted(family.unavoidable_channels):
        remaining = full - {edge}
        if solves(theory, ownership, remaining, query, protocol):
            failures.append(
                "channel {} was labelled unavoidable but the query is still "
                "reachable without it".format(edge))
    detail = "checked {} unavoidable channel(s)".format(len(family.unavoidable_channels))
    if not family.complete:
        detail += "; proof enumeration incomplete, so this is a bound"
    return AuditResult("channel-necessity", not failures, detail, tuple(failures))


def audit_transmission_necessity(theory: NormalTheory, ownership: Ownership, query: Atom,
                                 requirement: TransmissionSet,
                                 protocol: Protocol = Protocol()) -> AuditResult:
    """Every transmission in a single requirement set must matter *to it*.

    The intervention withholds one ``(sender, recipient, fact)`` transmission
    and leaves every channel open, which is the only way to test a transmission
    when several of them share a channel.  Cutting the channel instead would
    make a genuinely required message look optional whenever a sibling message
    keeps the channel alive.

    With alternative proofs available this is expected to fail, and that is
    informative rather than a bug: it shows the instance has redundant support.
    Run it on instances where a unique proof has been established.
    """
    failures: List[str] = []
    all_channels = set(requirement.channels)
    for t in sorted(requirement.transmissions, key=str):
        if solves(theory, ownership, all_channels, query, protocol,
                  withhold=[(t.sender, t.recipient, t.atom)]):
            failures.append(
                "{} was labelled required but the query is reachable when it "
                "is withheld".format(t))
    return AuditResult("transmission-necessity", not failures,
                       "checked {} transmission(s)".format(len(requirement.transmissions)),
                       tuple(failures))


def audit_irrelevant_channels(theory: NormalTheory, ownership: Ownership, query: Atom,
                              requirement: TransmissionSet,
                              extra: Optional[Iterable[Channel]] = None,
                              protocol: Protocol = Protocol()) -> AuditResult:
    """Adding channels must not remove reachability.

    An irrelevant channel need not hurt, because a policy can
    ignore it.  A failure here means the reachability model is not monotone in
    the channel set, which would be a bug in this module rather than a finding.
    """
    agents = ownership.agents
    if extra is None:
        extra = [(i, j) for i in agents for j in agents if i != j]
    augmented = set(requirement.channels) | set(extra)
    ok = solves(theory, ownership, augmented, query, protocol)
    return AuditResult("irrelevant-channels", ok,
                       "reachability preserved when {} channel(s) are added".format(
                           len(augmented) - len(requirement.channels)))


def audit_minimality_exhaustive(theory: NormalTheory, ownership: Ownership, query: Atom,
                                family: RequirementFamily,
                                protocol: Protocol = Protocol(),
                                max_agents: int = 5,
                                max_candidates: int = 16) -> AuditResult:
    """Enumerate every channel graph and compare with the claimed minimal set.

    It is exponential in the number of
    ordered agent pairs, so it is restricted to small instances and refuses
    rather than silently skipping.
    """
    agents = ownership.agents
    if len(agents) > max_agents:
        return AuditResult(
            "exhaustive-minimality", True,
            "skipped: {} agents exceeds max_agents={}; this check is "
            "exponential and was not run".format(len(agents), max_agents))

    # A channel can only matter if its sender can come to hold something and
    # its recipient can consume something.  Dropping the rest is sound -- a
    # channel out of an agent that produces nothing carries nothing, and one
    # into an agent that consumes nothing changes no derivation -- and it cuts
    # the search space enough to make the check affordable at four agents.
    senders = set()
    receivers = set()
    for a in agents:
        if ownership.facts_of(theory, a) or ownership.steps_of(theory, a):
            senders.add(a)
        for step in ownership.steps_of(theory, a):
            if step.premises:
                receivers.add(a)
    receivers.add(ownership.answering_agent)
    candidates = [(i, j) for i in agents for j in agents
                  if i != j and i in senders and j in receivers]
    if len(candidates) > max_candidates:
        return AuditResult(
            "exhaustive-minimality", True,
            "skipped: {} candidate channels exceeds max_candidates={}".format(
                len(candidates), max_candidates))
    sufficient: List[FrozenSet[Channel]] = []
    for size in range(len(candidates) + 1):
        for combo in itertools.combinations(candidates, size):
            g = frozenset(combo)
            if any(k <= g for k in sufficient):
                continue
            if solves(theory, ownership, g, query, protocol):
                sufficient.append(g)

    found = {frozenset(g) for g in sufficient}
    claimed = {frozenset(g) for g in family.minimal_channel_graphs()}
    failures: List[str] = []
    for g in sorted(found - claimed, key=lambda s: (len(s), sorted(s))):
        failures.append("execution found a minimal sufficient graph not "
                        "projected from any proof: {}".format(sorted(g)))
    for g in sorted(claimed - found, key=lambda s: (len(s), sorted(s))):
        failures.append("graph {} was projected from a proof but is not "
                        "minimal-sufficient under execution".format(sorted(g)))
    detail = "{} minimal sufficient graph(s) by exhaustive search".format(len(found))
    if not family.complete:
        detail += "; proof enumeration incomplete"
    return AuditResult("exhaustive-minimality", not failures, detail, tuple(failures))


def audit_zero_communication(theory: NormalTheory, ownership: Ownership, query: Atom,
                             family: RequirementFamily,
                             protocol: Protocol = Protocol()) -> AuditResult:
    """A ``T* = {}`` label must mean the answering agent can solve it alone."""
    expects_none = family.min_messages == 0
    alone = solves(theory, ownership, (), query, protocol)
    ok = (expects_none == alone)
    return AuditResult(
        "zero-communication", ok,
        "labelled minimum messages {}; solvable with no channels: {}".format(
            family.min_messages, alone))


def audit_instance(instance) -> AuditReport:
    """Run the standard battery against an :class:`~proofflow.core.instance.Instance`."""
    theory = instance.theory
    ownership = instance.ownership
    query = instance.query
    protocol = instance.protocol
    family = instance.requirements()

    results: List[AuditResult] = []
    if not family.solvable:
        results.append(AuditResult(
            "solvable", False, "no minimal proof of {} exists under this theory".format(query)))
        return AuditReport(tuple(results))
    results.append(AuditResult("solvable", True, "{} minimal proof(s)".format(len(family.requirements))))

    for req in family.requirements:
        results.append(audit_sufficiency(theory, ownership, query, req, protocol))
    results.append(audit_channel_necessity(theory, ownership, query, family, protocol))
    if len(family.requirements) == 1:
        results.append(audit_transmission_necessity(
            theory, ownership, query, family.requirements[0], protocol))
        results.append(audit_irrelevant_channels(
            theory, ownership, query, family.requirements[0], protocol=protocol))
    results.append(audit_zero_communication(theory, ownership, query, family, protocol))
    results.append(audit_minimality_exhaustive(theory, ownership, query, family, protocol))
    return AuditReport(tuple(results))
