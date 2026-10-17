"""Splits that cannot leak.

"Keep every flavor and ownership permutation of one base theory in
the same split, preventing leakage between train and test."

The whole point of the flavor layer is that one base theory appears many times
with different presentation.  Splitting on instances would then put a renamed
copy of a test theory into training, and a method could score well by
recognising a structure it had already been shown.  Splitting is therefore
defined on the *base theory key*, and assigning instances directly is not
offered as an option.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import dataclass, field
from typing import (Callable, Dict, Iterable, List, Mapping, Optional,
                    Sequence, Set, Tuple)

from ..core.instance import Instance


def base_theory_key(instance: Instance) -> str:
    """The identity a split must respect.

    Prefers an explicit ``base_theory`` in the instance metadata; otherwise it
    is derived from the shape and seed the generator recorded, so every flavor
    and ownership permutation built from one generated theory shares a key.
    """
    explicit = instance.metadata.get("base_theory")
    if explicit:
        return str(explicit)
    shape = instance.metadata.get("shape")
    seed = instance.metadata.get("seed")
    if shape is not None and seed is not None:
        return "{}:{}".format(shape, seed)
    return instance.instance_id


class LeakageError(Exception):
    """A base theory was about to appear in two splits."""


@dataclass(frozen=True)
class Split:
    """Named groups of instances, disjoint by base theory."""

    groups: Mapping[str, Tuple[Instance, ...]]
    key_of: Mapping[str, str]

    def __getitem__(self, name: str) -> Tuple[Instance, ...]:
        return self.groups[name]

    def keys_in(self, name: str) -> Set[str]:
        return {self.key_of[i.instance_id] for i in self.groups[name]}

    def check(self) -> None:
        """Raise if any base theory appears in more than one group."""
        seen: Dict[str, str] = {}
        for name in sorted(self.groups):
            for key in sorted(self.keys_in(name)):
                if key in seen and seen[key] != name:
                    raise LeakageError(
                        "base theory {!r} appears in both {!r} and {!r}; every "
                        "flavor and ownership permutation of one theory must "
                        "stay in a single split".format(key, seen[key], name))
                seen[key] = name

    def describe(self) -> str:
        return "\n".join(
            "{:<8} {:>3} instance(s) from {:>3} base theor{}".format(
                name, len(rows), len(self.keys_in(name)),
                "y" if len(self.keys_in(name)) == 1 else "ies")
            for name, rows in sorted(self.groups.items()))


def split_by_theory(instances: Sequence[Instance],
                    fractions: Mapping[str, float],
                    seed: int = 0,
                    key: Callable[[Instance], str] = base_theory_key) -> Split:
    """Partition instances into named groups, splitting on base theory.

    Assignment is by a seeded shuffle of the distinct keys, so adding a flavor
    to an existing theory cannot move that theory between groups.
    """
    total = sum(fractions.values())
    if not fractions or abs(total - 1.0) > 1e-9:
        raise ValueError("fractions must be non-empty and sum to 1.0; got {}".format(total))

    key_of = {i.instance_id: key(i) for i in instances}
    distinct = sorted(set(key_of.values()))
    random.Random(seed).shuffle(distinct)

    names = list(fractions)
    assignment: Dict[str, str] = {}
    cursor = 0
    for index, name in enumerate(names):
        take = (len(distinct) - cursor if index == len(names) - 1
                else int(round(fractions[name] * len(distinct))))
        for k in distinct[cursor:cursor + take]:
            assignment[k] = name
        cursor += take

    groups: Dict[str, List[Instance]] = {name: [] for name in names}
    for instance in instances:
        groups[assignment[key_of[instance.instance_id]]].append(instance)

    split = Split(groups={n: tuple(v) for n, v in groups.items()}, key_of=key_of)
    split.check()
    return split


def held_out_shapes(instances: Sequence[Instance],
                    hold_out: Iterable[str]) -> Split:
    """Split by structural family, for the generalisation test.

    "Hold out shapes, depths, and ownership patterns"; success only on renamed
    training structures weakens the claim that organisation generalises
    structurally.
    """
    held = set(hold_out)
    train: List[Instance] = []
    test: List[Instance] = []
    for instance in instances:
        shape = instance.metadata.get("shape")
        (test if shape in held else train).append(instance)
    split = Split(groups={"train": tuple(train), "test": tuple(test)},
                  key_of={i.instance_id: base_theory_key(i) for i in instances})
    split.check()
    return split
