"""Shared fixtures.  The confluence example."""

from __future__ import annotations

import pytest

from proofflow.core.instance import Instance
from proofflow.core.terms import atom
from proofflow.logics.horn import HORN, HornFact, HornRule, HornTheory
from proofflow.partition.ownership import Ownership

#: | Agent | Local theory        | Contribution               |
#: | A     | Fact p; rule p -> u | Establishes u              |
#: | B     | Fact r; rule r -> v | Establishes v              |
#: | C     | Rule u & v -> w     | Combines both              |
#: | D     | Fact s; rule w&s->q | Establishes the query      |
CONFLUENCE_OWNER = {
    "fA": "A", "rA": "A", "fB": "B", "rB": "B", "rC": "C", "fD": "D", "rD": "D",
}


@pytest.fixture
def confluence_theory() -> HornTheory:
    return HornTheory(
        facts=(HornFact("fA", atom("p")), HornFact("fB", atom("r")),
               HornFact("fD", atom("s"))),
        rules=(HornRule("rA", (atom("p"),), atom("u")),
               HornRule("rB", (atom("r"),), atom("v")),
               HornRule("rC", (atom("u"), atom("v")), atom("w")),
               HornRule("rD", (atom("w"), atom("s")), atom("q"))),
        name="confluence",
    )


@pytest.fixture
def confluence(confluence_theory) -> Instance:
    ownership = Ownership(agents=("A", "B", "C", "D"), owner=CONFLUENCE_OWNER,
                          answering_agent="D")
    return Instance(HORN.compile(confluence_theory), ownership, atom("q"),
                    instance_id="confluence", source=confluence_theory)


@pytest.fixture
def confluence_with_shortcut(confluence_theory) -> Instance:
    """The same instance after D is also given ``s -> q``.

    A generator retaining the planted DAG as the sole ground
    truth would be wrong.
    """
    theory = HornTheory(
        confluence_theory.facts,
        confluence_theory.rules + (HornRule("rD2", (atom("s"),), atom("q")),),
        name="confluence-shortcut")
    ownership = Ownership(agents=("A", "B", "C", "D"),
                          owner=dict(CONFLUENCE_OWNER, rD2="D"),
                          answering_agent="D")
    return Instance(HORN.compile(theory), ownership, atom("q"),
                    instance_id="confluence-shortcut", source=theory)
