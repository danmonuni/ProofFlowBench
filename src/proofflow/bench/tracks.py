"""Tracks: a protocol plus a declared information budget.

The rule that makes the benchmark meaningful: "Methods
declare access to transcripts, prompts, private theories, role descriptions,
structured claims, proof references, interventions, and rewards. Compare within
the same information track. A learner with all private theories solves a
different problem from one observing only behaviour."

:class:`InformationAccess` makes that declaration a value rather than a
sentence in a paper, and :func:`comparable` refuses two methods that did not
see the same thing.  The protocol relaxations -- relays, bundles, alternative
producers -- arrive as different tracks with the guarantees they cost.
"""

from __future__ import annotations

from dataclasses import dataclass, field, fields
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from ..topology.protocol import Protocol


@dataclass(frozen=True)
class InformationAccess:
    """What a method is allowed to observe.

    Every field defaults to False.  A method that needs something must say so,
    which makes the privileged baselines visible as privileged:
    trace explanation from a supplied proof certificate is a diagnostic upper
    bound, not a competitive unsupervised method, and it declares
    ``proof_references=True`` to say so.
    """

    transcripts: bool = False
    prompts: bool = False
    private_theories: bool = False
    role_descriptions: bool = False
    structured_claims: bool = False
    proof_references: bool = False
    interventions: bool = False
    rewards: bool = False
    exploration_rollouts: bool = False

    def declared(self) -> Tuple[str, ...]:
        return tuple(f.name for f in fields(self) if getattr(self, f.name))

    def __le__(self, other: "InformationAccess") -> bool:
        """True when ``self`` sees no more than ``other``."""
        return all(getattr(other, f.name) or not getattr(self, f.name)
                   for f in fields(self))

    def describe(self) -> str:
        return ", ".join(self.declared()) or "behaviour only"


#: The information budget of a method that sees only what happened.
BEHAVIOUR_ONLY = InformationAccess(transcripts=True, structured_claims=True)

#: A learner that may also intervene and collect rollouts.
ACTIVE = InformationAccess(transcripts=True, structured_claims=True,
                           interventions=True, exploration_rollouts=True,
                           rewards=True)

#: The privileged diagnostic: it is handed the proof.
ORACLE_DIAGNOSTIC = InformationAccess(
    transcripts=True, structured_claims=True, proof_references=True,
    private_theories=True)


@dataclass(frozen=True)
class Track:
    """One comparison context: a protocol, an information budget, guarantees."""

    name: str
    protocol: Protocol = field(default_factory=Protocol)
    access: InformationAccess = BEHAVIOUR_ONLY
    require_unique_proof: bool = True
    description: str = ""

    @property
    def guarantees(self) -> Tuple[str, ...]:
        """What holds in this track.  Relaxations remove entries, never add."""
        out: List[str] = []
        if self.require_unique_proof:
            out.append("unique-minimal-proof")
        if not self.protocol.relays:
            out.append("direct-delivery-only")
        if not self.protocol.relays and self.require_unique_proof:
            out.append("unique-minimal-channel-set")
        if not self.protocol.bundles:
            out.append("one-fact-per-message")
        if self.protocol.checked:
            out.append("claims-verified-before-use")
        return tuple(out)

    def caveats(self) -> Tuple[str, ...]:
        return self.protocol.caveats()

    def describe(self) -> str:
        return "track {} [{}] access: {}\n  guarantees: {}{}".format(
            self.name, self.protocol.track, self.access.describe(),
            ", ".join(self.guarantees),
            "".join("\n  caveat: " + c for c in self.caveats()))


class IncomparableTracks(Exception):
    """Two results were about to be compared across different information."""


def comparable(a: Track, b: Track) -> bool:
    return (a.protocol == b.protocol and a.access == b.access
            and a.require_unique_proof == b.require_unique_proof)


def require_comparable(a: Track, b: Track) -> None:
    """Raise unless two tracks are the same comparison context."""
    if a.protocol != b.protocol:
        raise IncomparableTracks(
            "tracks {!r} and {!r} run different protocols ({} vs {}); their "
            "costs and recovery scores are not comparable".format(
                a.name, b.name, a.protocol.track, b.protocol.track))
    if a.access != b.access:
        extra_a = set(a.access.declared()) - set(b.access.declared())
        extra_b = set(b.access.declared()) - set(a.access.declared())
        raise IncomparableTracks(
            "tracks {!r} and {!r} declare different information access; {} "
            "additionally sees {}, {} additionally sees {}".format(
                a.name, b.name, a.name, sorted(extra_a) or "nothing",
                b.name, sorted(extra_b) or "nothing"))
    if a.require_unique_proof != b.require_unique_proof:
        raise IncomparableTracks(
            "tracks {!r} and {!r} require different proof guarantees; unique "
            "and alternative-proof recovery scores are not comparable".format(
                a.name, b.name))


EXACT_TRACK = Track(
    name="exact",
    protocol=Protocol(),
    access=BEHAVIOUR_ONLY,
    require_unique_proof=True,
    description=("Positive nonrecursive ground Horn, unique producer, direct "
                 "certified delivery, checked execution. The fragment for which "
                 "the minimality proposition is proved."))

RELAY_TRACK = Track(
    name="relay",
    protocol=Protocol(relays=True),
    access=BEHAVIOUR_ONLY,
    require_unique_proof=True,
    description=("Relaying permitted. Direct-edge recovery no longer measures "
                 "routing correctness."))

ALTERNATIVE_PROOF_TRACK = Track(
    name="alternative-proofs",
    protocol=Protocol(),
    access=BEHAVIOUR_ONLY,
    require_unique_proof=False,
    description=("Several minimal proofs may exist, so there is no single T*; "
                 "score against the proof family."))

UNCHECKED_TRACK = Track(
    name="unchecked",
    protocol=Protocol(checked=False),
    access=BEHAVIOUR_ONLY,
    require_unique_proof=True,
    description=("Parseable claims are delivered and audited afterwards, to "
                 "measure how unsupported claims affect realised interaction."))

TRACKS: Mapping[str, Track] = {
    t.name: t for t in (EXACT_TRACK, RELAY_TRACK, ALTERNATIVE_PROOF_TRACK,
                        UNCHECKED_TRACK)
}
