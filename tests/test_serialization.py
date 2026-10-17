"""The information boundary in serialisation."""

from __future__ import annotations

import json

import pytest

from proofflow.generation.build import GeneratorSpec, generate
from proofflow.generation.shapes import conjunction
from proofflow.runtime.agents import OraclePolicy
from proofflow.runtime.engine import run, symbolic_agents
from proofflow.serialization.views import (oracle_document, public_document,
                                           trace_document, write_instance)


@pytest.fixture
def instance():
    inst, report = generate(GeneratorSpec(shape=conjunction(2), agents=3), seed=1)
    assert report.usable
    return inst


def test_public_document_contains_no_oracle_field(instance):
    document = public_document(instance)
    blob = json.dumps(document)
    for leaked in ("min_messages", "unavoidable_channels", "minimal_channel_graphs",
                   "requirement_sets", "owner"):
        assert leaked not in blob


#: The public view: query, local theory, addressing identifiers, the
#: declared role-directory condition, schema and budget. A key outside this set
#: is a boundary violation, whether or not it happens to be harmless today.
PUBLIC_KEYS = {
    "instance_id", "logic", "protocol", "track", "relays", "bundles", "checked",
    "agents", "answering_agent", "query", "budget", "views",
    "agent", "is_answering_agent", "facts", "rules", "peers", "directory",
}


def test_public_document_keys_are_a_closed_whitelist(instance):
    """Structural, so a new oracle field cannot leak in as the code grows."""

    def walk(node):
        if isinstance(node, dict):
            for key, value in node.items():
                if key not in instance.agents:
                    assert key in PUBLIC_KEYS, "unexpected public key {!r}".format(key)
                walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    walk(public_document(instance, budget=5, with_directory=True))


def test_oracle_document_declares_completeness(instance):
    document = oracle_document(instance)
    assert document["proofs_complete"] is True
    assert document["requirements_complete"] is True
    assert document["min_messages"] == instance.requirements().min_messages
    assert len(document["proofs"]) == len(instance.proofs())


def test_write_instance_uses_two_files(instance, tmp_path):
    paths = write_instance(instance, str(tmp_path))
    assert paths["public"] != paths["oracle"]
    public = json.loads(open(paths["public"]).read())
    oracle = json.loads(open(paths["oracle"]).read())
    assert set(public) & set(oracle) <= {"instance_id", "logic", "query",
                                         "answering_agent", "protocol"}


def test_trace_document_keeps_rejections_and_blocks(instance):
    requirement = instance.requirements().exact()
    trace = run(instance, symbolic_agents(instance, lambda a: OraclePolicy(requirement)))
    document = trace_document(trace)
    assert document["solved"] is True
    assert "rejected" in document and "messages" in document
    assert document["message_count"] == requirement.message_count
