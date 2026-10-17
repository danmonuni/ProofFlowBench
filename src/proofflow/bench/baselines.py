"""The baselines.

Each one exists to rule out a specific cheap explanation of a good result.

*   The **symbolic oracle** establishes attainability.  It is built from the
    proof, so it is an upper bound on efficiency and never a competitor.
*   **No communication** separates what one agent could already do alone.
*   **Full connectivity** under the common scheduler shows what unlimited
    channels buy, and what they cost point to point.
*   **Fixed chain and star** topologies show whether a proposed graph beats an
    uninformed shape at all.
*   **Budget-matched random graphs** show whether it beats an uninformed shape
    *of the same size*, which is the comparison that usually bites.

The central-agent reference is here too, and labelled: it receives every
theory, so it tests whether distribution helps under the measured constraints
while openly changing the information boundary.  It is not a competitor in the distributed recovery track.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import (Callable, Dict, FrozenSet, Iterable, List, Optional,
                    Sequence, Tuple)

from ..core.instance import Instance
from ..partition.ownership import AgentId
from ..runtime.agents import (Agent, FixedChannelPolicy, OraclePolicy,
                              SendEverything, SendNothing)
from ..runtime.engine import symbolic_agents
from ..topology.reachability import Channel

TopologyFactory = Callable[[Instance, int], FrozenSet[Channel]]


# -- topologies ----------------------------------------------------------


def no_channels(instance: Instance, seed: int = 0) -> FrozenSet[Channel]:
    return frozenset()


def full_connectivity(instance: Instance, seed: int = 0) -> FrozenSet[Channel]:
    agents = instance.agents
    return frozenset((i, j) for i in agents for j in agents if i != j)


def chain_topology(instance: Instance, seed: int = 0) -> FrozenSet[Channel]:
    """A fixed line through the agents, ending at the answering agent."""
    agents = [a for a in instance.agents if a != instance.answering_agent]
    agents.append(instance.answering_agent)
    return frozenset(zip(agents, agents[1:]))


def star_topology(instance: Instance, seed: int = 0) -> FrozenSet[Channel]:
    """Everyone to the answering agent."""
    hub = instance.answering_agent
    return frozenset((a, hub) for a in instance.agents if a != hub)


def random_topology(instance: Instance, seed: int = 0,
                    size: Optional[int] = None) -> FrozenSet[Channel]:
    """A uniformly random channel set of a given size."""
    agents = instance.agents
    candidates = [(i, j) for i in agents for j in agents if i != j]
    if size is None:
        # The single enumerated set, complete or not (exact() refuses the latter).
        size = len(instance.requirements().requirements[0].channels) \
            if len(instance.requirements().requirements) == 1 else len(agents)
    size = max(0, min(size, len(candidates)))
    return frozenset(random.Random(seed).sample(candidates, size))


def budget_matched_random(instance: Instance, seed: int = 0) -> FrozenSet[Channel]:
    """A random graph with as many channels as the smallest sufficient one.

    The fair comparison: a proposed topology has to beat an
    uninformed graph *of the same size*, not merely a denser or sparser one.
    """
    family = instance.requirements()
    if not family.requirements:
        return frozenset()
    size = min(len(r.channels) for r in family.requirements)
    return random_topology(instance, seed, size=size)


def random_dag_topology(instance: Instance, seed: int = 0) -> FrozenSet[Channel]:
    """A random acyclic graph, budget matched.

    Kept separate from :func:`budget_matched_random` because acyclicity is
    itself an assumption under test: a gain that survives against
    a sparsity-only learner but vanishes against an acyclic one is a different
    finding.
    """
    family = instance.requirements()
    size = (min(len(r.channels) for r in family.requirements)
            if family.requirements else 0)
    rng = random.Random(seed)
    order = list(instance.agents)
    rng.shuffle(order)
    position = {a: i for i, a in enumerate(order)}
    candidates = [(i, j) for i in instance.agents for j in instance.agents
                  if i != j and position[i] < position[j]]
    size = max(0, min(size, len(candidates)))
    return frozenset(rng.sample(candidates, size))


TOPOLOGIES: Dict[str, TopologyFactory] = {
    "none": no_channels,
    "full": full_connectivity,
    "chain": chain_topology,
    "star": star_topology,
    "random": random_topology,
    "random-budget-matched": budget_matched_random,
    "random-dag": random_dag_topology,
}


# -- agent teams ---------------------------------------------------------


def oracle_team(instance: Instance, seed: int = 0) -> Dict[AgentId, Agent]:
    """Sends exactly ``T*``.  Attainability, not a method."""
    family = instance.requirements()
    requirement = family.cheapest()
    if requirement is None:
        return symbolic_agents(instance, lambda a: SendNothing())
    return symbolic_agents(instance, lambda a: OraclePolicy(requirement))


def silent_team(instance: Instance, seed: int = 0) -> Dict[AgentId, Agent]:
    return symbolic_agents(instance, lambda a: SendNothing())


def broadcast_team(instance: Instance, seed: int = 0) -> Dict[AgentId, Agent]:
    return symbolic_agents(instance, lambda a: SendEverything())


def topology_team(factory: TopologyFactory
                  ) -> Callable[[Instance, int], Dict[AgentId, Agent]]:
    """A team that sends everything it holds along a proposed channel set."""

    def build(instance: Instance, seed: int = 0) -> Dict[AgentId, Agent]:
        channels = factory(instance, seed)
        return symbolic_agents(instance, lambda a: FixedChannelPolicy(channels))

    return build


def central_agent_reference(instance: Instance) -> Tuple[bool, str]:
    """Can one agent holding every theory answer the query alone?

    Returns the outcome and the caveat that must travel with it.  This is a
    reasoning and resource reference with additional information access, not a
    competitor in the distributed recovery track.
    """
    solvable = instance.proofs().provable
    return solvable, ("central agent sees every private theory; this changes "
                      "the information boundary and is not comparable with "
                      "distributed methods")
