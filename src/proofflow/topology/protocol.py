"""Protocol configuration: what the runtime permits.

The relaxations below each turn the exact result into a
different track -- relays, bundles, alternative producers, repeated
participation.  They are configuration here rather than separate code paths so
that a result can always name the protocol it was obtained under.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple


@dataclass(frozen=True)
class Protocol:
    """Declared communication and inference rules for an instance.

    ``relays``
        False: a fact travels only from an agent that produced or owns it.
        True: any holder may forward it, and direct-edge recovery stops
        measuring routing correctness.
    ``bundles``
        Whether several facts may share one message.  Changes message counts,
        not which facts must move, so requirement sets are unaffected and only
        the cost accounting differs.
    ``deliver_query``
        Whether the answer must reach the answering agent as a certified fact.
    ``checked``
        Checked execution records invalid claims but refuses them as premises;
        unchecked execution delivers parseable claims and audits afterwards.
    ``broadcast_cost``
        Point to point: sending to three recipients costs three transmissions.
    """

    relays: bool = False
    bundles: bool = False
    deliver_query: bool = True
    checked: bool = True
    broadcast_cost: bool = True

    @property
    def track(self) -> str:
        if not self.relays and not self.bundles and self.checked:
            return "exact"
        parts = []
        if self.relays:
            parts.append("relays")
        if self.bundles:
            parts.append("bundles")
        if not self.checked:
            parts.append("unchecked")
        return "relaxed:" + "+".join(parts)

    def caveats(self) -> Tuple[str, ...]:
        """Guarantees that do not survive this configuration."""
        out = []
        if self.relays:
            out.append("relays permitted: the minimal channel set is no longer "
                       "unique and edge recovery does not measure routing")
        if self.bundles:
            out.append("bundles permitted: message counts and fact counts differ")
        if not self.checked:
            out.append("unchecked execution: unsupported claims can enter proofs")
        return tuple(out)


EXACT = Protocol()
