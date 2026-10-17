"""Serialisation that keeps the information boundary structural.

Public views are kept separate from the oracle in instance serialization, so
nothing relies on prompt authors remembering which fields to omit.

Accordingly there is no single ``to_dict`` for an instance.  The two sides are
produced by two functions, they land under two top-level keys, and
:func:`write_instance` writes them to two files so that handing someone the
agent-visible material cannot accidentally hand them the answer.
"""

from __future__ import annotations

import json
import os
from dataclasses import asdict
from typing import Any, Dict, List, Mapping, Optional, Sequence

from ..core.instance import Instance
from ..core.terms import Atom
from ..partition.ownership import AgentId
from ..runtime.trace import Trace


def public_document(instance: Instance, budget: Optional[int] = None,
                    with_directory: bool = False) -> Dict[str, Any]:
    """Everything agents may see, and nothing else."""
    return {
        "instance_id": instance.instance_id,
        "logic": instance.theory.logic,
        "protocol": {
            "track": instance.protocol.track,
            "relays": instance.protocol.relays,
            "bundles": instance.protocol.bundles,
            "checked": instance.protocol.checked,
        },
        "agents": list(instance.agents),
        "answering_agent": instance.answering_agent,
        "query": str(instance.query),
        "budget": budget,
        "views": {
            agent: _view_document(instance, agent, budget, with_directory)
            for agent in instance.agents
        },
    }


def _view_document(instance: Instance, agent: AgentId, budget: Optional[int],
                   with_directory: bool) -> Dict[str, Any]:
    view = instance.public_view(agent, budget=budget, with_directory=with_directory)
    return {
        "agent": view.agent,
        "is_answering_agent": view.is_answering_agent,
        "facts": list(view.facts),
        "rules": list(view.rules),
        "peers": list(view.peers),
        "directory": dict(view.directory) if view.directory else None,
    }


def oracle_document(instance: Instance) -> Dict[str, Any]:
    """Everything only the evaluator may see."""
    family = instance.requirements()
    document = dict(instance.oracle())
    document["metadata"] = dict(instance.metadata)
    document["requirement_sets"] = [
        {
            "transmissions": sorted(
                [t.sender, t.recipient, str(t.atom)] for t in r.transmissions),
            "channels": sorted(list(c) for c in r.channels),
            "message_count": r.message_count,
        }
        for r in family.requirements
    ]
    document["proofs"] = [
        {
            "steps": sorted(p.step_ids),
            "leaves": sorted(str(a) for a in p.leaves),
            "sources": sorted(p.sources),
        }
        for p in instance.proofs()
    ]
    return document


def trace_document(trace: Trace) -> Dict[str, Any]:
    """A trace, with rejections and blocked messages kept in the record.

    ``premises_match`` appears on inferred claims checked by the verifier:
    whether the submitted ``premise_refs`` are exactly the body of an
    accepting owned rule (accepted ``from`` fields are otherwise unverified).
    """
    return {
        "instance_id": trace.instance_id,
        "solved": trace.solved,
        "rounds": trace.rounds,
        "stop_reason": trace.stop_reason,
        "message_count": trace.message_count,
        "inference_count": trace.inference_count,
        "rejection_count": trace.rejection_count,
        "llm_calls": trace.llm_calls,
        "messages": [
            {
                "id": m.message_id, "sender": m.sender, "recipient": m.recipient,
                "atom": str(m.atom), "sent_round": m.sent_round,
                "delivered_round": m.delivered_round, "blocked": m.blocked,
            }
            for m in trace.messages
        ],
        "claims": [
            {
                "id": c.claim_id, "agent": c.agent, "atom": str(c.atom),
                "round": c.round, "kind": c.kind, "rule_id": c.rule_id,
                "premise_refs": [str(p) for p in c.premise_refs],
                **({} if c.premises_match is None else {"premises_match": c.premises_match}),
            }
            for c in trace.claims
        ],
        "rejected": [
            {"claim": c.claim_id, "agent": c.agent, "atom": str(c.atom),
             "reason": v.reason}
            for c, v in trace.rejected
        ],
        "holdings": {a: sorted(str(x) for x in atoms)
                     for a, atoms in sorted(trace.holdings.items())},
    }


def write_instance(instance: Instance, directory: str,
                   budget: Optional[int] = None,
                   with_directory: bool = False) -> Dict[str, str]:
    """Write the public and oracle documents to two separate files."""
    os.makedirs(directory, exist_ok=True)
    public_path = os.path.join(directory, "{}.public.json".format(instance.instance_id))
    oracle_path = os.path.join(directory, "{}.oracle.json".format(instance.instance_id))
    with open(public_path, "w", encoding="utf-8") as fh:
        json.dump(public_document(instance, budget, with_directory), fh, indent=2)
    with open(oracle_path, "w", encoding="utf-8") as fh:
        json.dump(oracle_document(instance), fh, indent=2)
    return {"public": public_path, "oracle": oracle_path}
