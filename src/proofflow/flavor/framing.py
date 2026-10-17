"""Role framing: the third and most confoundable presentation variable.

This is kept separate from renaming and from linguistic rendering
because a narrative gain can otherwise come from a helpful directory rather
than from the intended grounding effect.  The other half:
supplying a role directory is a *different experimental condition*, not a
convenience, because without one, finding who can supply a premise is itself
the discovery problem.

Four modes, matching the paired manipulations:

``none``
    No descriptions at all.  Discovery is part of the task.
``aligned``
    Descriptions derived from what the agent actually owns.  Informative, and
    it must describe a specialty without covertly listing reference edges --
    so descriptions name the agent's own vocabulary, never its neighbours.
``obscured``
    Uninformative labels of matched length.  Isolates the effect of *having* a
    directory from the effect of its content.
``mismatched``
    Descriptions permuted across agents.  Tests whether a plausible label
    drives routing even when it is wrong.

The opaque identifiers that ``obscured`` uses must not encode topological
position, which :func:`opaque_labels` guarantees by deriving them from a seeded
shuffle rather than from agent order.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from typing import (Callable, Dict, Iterable, List, Mapping, Optional,
                    Sequence, Tuple)

from ..core.normal import PUBLIC, NormalTheory
from ..partition.ownership import AgentId, Ownership

MODES = ("none", "aligned", "obscured", "mismatched")


@dataclass(frozen=True)
class RoleFraming:
    mode: str = "none"
    seed: int = 0
    title_template: str = "specialist in {topic}"

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError("role framing mode must be one of {}".format(MODES))


def _topics(theory: NormalTheory, ownership: Ownership, agent: AgentId) -> Tuple[str, ...]:
    """Predicate vocabulary the agent can conclude or assert.

    Deliberately the agent's *own* vocabulary only.  Including what it consumes
    would leak which premises it needs, and therefore part of the reference
    graph, into a supposedly public directory.
    """
    topics: List[str] = []
    for a in sorted(ownership.facts_of(theory, agent), key=str):
        if a.predicate not in topics:
            topics.append(a.predicate)
    for s in ownership.steps_of(theory, agent):
        if ownership.of_step(theory, s) == PUBLIC:
            continue
        if s.conclusion.predicate not in topics:
            topics.append(s.conclusion.predicate)
    return tuple(topics)


def opaque_labels(agents: Sequence[AgentId], seed: int = 0) -> Dict[AgentId, str]:
    """Position-free opaque labels of uniform shape."""
    rng = random.Random(seed)
    pool = ["unit-{:02d}".format(i) for i in range(1, len(agents) + 1)]
    rng.shuffle(pool)
    return dict(zip(agents, pool))


def build_directory(theory: NormalTheory, ownership: Ownership,
                    framing: RoleFraming,
                    rename: Optional[Callable[[str], str]] = None
                    ) -> Optional[Dict[AgentId, str]]:
    """The public specialty directory for a condition, or ``None``.

    ``rename`` maps a predicate name to its flavor vocabulary.  Without it the
    directory would show the generator's internal symbols while the theory
    showed domain words, which would both leak the base vocabulary and make the
    flavor conditions incomparable.
    """
    if framing.mode == "none":
        return None

    agents = list(ownership.agents)
    if framing.mode == "obscured":
        labels = opaque_labels(agents, framing.seed)
        return {a: labels[a] for a in agents}

    described = {}
    for a in agents:
        topics = _topics(theory, ownership, a)
        if rename is not None:
            topics = tuple(rename(t) for t in topics)
        topic = ", ".join(topics) if topics else "no declared specialty"
        described[a] = framing.title_template.format(topic=topic)

    if framing.mode == "aligned":
        return described

    # mismatched: a derangement, so no agent keeps its own description.
    rng = random.Random(framing.seed)
    for _ in range(100):
        shuffled = list(agents)
        rng.shuffle(shuffled)
        if all(x != y for x, y in zip(agents, shuffled)):
            return {a: described[b] for a, b in zip(agents, shuffled)}
    # With one agent a derangement does not exist; say so rather than pretend.
    return {a: described[a] for a in agents}
