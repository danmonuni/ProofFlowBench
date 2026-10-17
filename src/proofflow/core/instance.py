"""An instance: theory, ownership, query, protocol -- and the views over it.

``I = (A, Sigma, F, R, owner, q, a_out, Pi)``, with the derived
objects computed on demand and cached.  The class exists mainly to keep one
boundary honest: :meth:`public_view` is what an agent may see, :meth:`oracle` is
what only the evaluator may see, and nothing else is allowed to assemble a
prompt.  Relying on prompt authors to remember
which fields to omit is not a safeguard.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, FrozenSet, Mapping, Optional, Sequence, Tuple

from ..partition.ownership import AgentId, Ownership
from ..proof.graph import ProofGraph, UniqueProducerReport
from ..proof.proofs import ProofSet, minimal_proofs
from ..topology.protocol import Protocol
from ..topology.requirements import RequirementFamily, requirements
from .normal import PUBLIC, DerivationStep, NormalTheory, SourceId
from .terms import Atom


@dataclass(frozen=True)
class AgentView:
    """Everything one agent is permitted to see.

    Deliberately not a prompt.  The flavor layer turns this into text; keeping
    the two apart is what lets the same instance be rendered as symbols, as
    controlled English or as domain narrative without changing what is known.
    """

    agent: AgentId
    query: Atom
    is_answering_agent: bool
    facts: Tuple[str, ...]
    rules: Tuple[str, ...]
    peers: Tuple[AgentId, ...]
    directory: Optional[Mapping[AgentId, str]] = None
    budget: Optional[int] = None
    protocol_summary: str = ""

    def describe(self) -> str:  # pragma: no cover - reporting aid
        lines = ["agent {}{}".format(
            self.agent, " (answers the query)" if self.is_answering_agent else "")]
        lines.append("  query: {}".format(self.query))
        for f in self.facts:
            lines.append("  fact: {}".format(f))
        for r in self.rules:
            lines.append("  rule: {}".format(r))
        lines.append("  peers: {}".format(", ".join(self.peers)))
        if self.directory:
            for a, d in sorted(self.directory.items()):
                lines.append("  directory: {} -- {}".format(a, d))
        return "\n".join(lines)


class Instance:
    """A complete, checkable experimental instance."""

    def __init__(self, theory: NormalTheory, ownership: Ownership, query: Atom,
                 protocol: Optional[Protocol] = None,
                 instance_id: str = "instance",
                 source: Any = None,
                 directory: Optional[Mapping[AgentId, str]] = None,
                 metadata: Optional[Mapping[str, Any]] = None,
                 proof_cap: Optional[int] = 256,
                 licensed_steps: Optional[Sequence[DerivationStep]] = None) -> None:
        self.theory = theory
        self.ownership = ownership
        self.query = query
        self.protocol = protocol or Protocol()
        self.instance_id = instance_id
        self.source = source
        self.directory = dict(directory) if directory else None
        self.metadata: Dict[str, Any] = dict(metadata or {})
        self.proof_cap = proof_cap
        # The evaluator's derivation record contains only globally enabled
        # firings. Agents must also see their dormant operational capabilities.
        self.licensed_steps = tuple(theory.steps if licensed_steps is None else licensed_steps)
        self._graph: Optional[ProofGraph] = None
        self._proofs: Optional[ProofSet] = None
        self._requirements: Optional[RequirementFamily] = None

    # -- derived objects -------------------------------------------------

    @property
    def graph(self) -> ProofGraph:
        if self._graph is None:
            self._graph = ProofGraph(self.theory)
        return self._graph

    def proofs(self) -> ProofSet:
        if self._proofs is None:
            self._proofs = minimal_proofs(self.theory, self.query, cap=self.proof_cap)
        return self._proofs

    def requirements(self) -> RequirementFamily:
        if self._requirements is None:
            self._requirements = requirements(
                self.theory, self.proofs(), self.ownership, self.protocol)
        return self._requirements

    def unique_producer_report(self) -> UniqueProducerReport:
        return self.graph.unique_producer_report(self.query)

    @property
    def agents(self) -> Tuple[AgentId, ...]:
        return self.ownership.agents

    @property
    def answering_agent(self) -> AgentId:
        return self.ownership.answering_agent

    # -- the information boundary ----------------------------------------

    def local_steps(self, agent: AgentId) -> Tuple[DerivationStep, ...]:
        """All owned ground capabilities, independently of oracle relevance."""
        if agent not in self.agents:
            raise KeyError(agent)
        return tuple(s for s in self.licensed_steps
                     if self.ownership.of_step(self.theory, s) in (agent, PUBLIC))

    def public_view(self, agent: AgentId, budget: Optional[int] = None,
                    with_directory: bool = False) -> AgentView:
        """The local theory and public information for one agent.

        Excluded: the reference graph, the query proof slice,
        required parents, source labels, the minimum message count and the
        oracle schedule.  Peers are listed because addressing identifiers are
        public; the directory is optional because supplying one defines a
        different experimental condition, not a convenience.
        """
        facts = tuple(sorted(str(a) for a in self.ownership.facts_of(self.theory, agent)))
        rules = []
        for root in self.theory.ownable_sources():
            item = self.theory.sources[root]
            if item.kind not in ("rule", "axiom"):
                continue
            if self.ownership.of_source(self.theory, root) not in (agent, PUBLIC):
                continue
            rules.append(item.display)
        return AgentView(
            agent=agent,
            query=self.query,
            is_answering_agent=(agent == self.answering_agent),
            facts=facts,
            rules=tuple(sorted(rules)),
            peers=tuple(a for a in self.agents if a != agent),
            directory=dict(self.directory) if (with_directory and self.directory) else None,
            budget=budget,
            protocol_summary=self.protocol.track,
        )

    def oracle(self) -> Dict[str, Any]:
        """Everything the evaluator knows and no agent may see."""
        family = self.requirements()
        return {
            "instance_id": self.instance_id,
            "query": str(self.query),
            "answering_agent": self.answering_agent,
            "logic": self.theory.logic,
            "protocol": self.protocol.track,
            "protocol_caveats": list(self.protocol.caveats()),
            "unique_producer": self.unique_producer_report().holds,
            "minimal_proofs": len(self.proofs()),
            "proofs_complete": self.proofs().complete,
            "requirements_complete": family.complete,
            "min_messages": family.min_messages,
            "unavoidable_channels": sorted(family.unavoidable_channels),
            "possible_channels": sorted(family.possible_channels),
            "minimal_channel_graphs": [sorted(g) for g in family.minimal_channel_graphs()],
            "owner": dict(self.ownership.owner),
        }

    def describe(self) -> str:  # pragma: no cover - reporting aid
        lines = ["instance {} [{} / {}]".format(
            self.instance_id, self.theory.logic, self.protocol.track)]
        lines.append(self.ownership.describe(self.theory))
        lines.append(self.requirements().describe())
        return "\n".join(lines)
