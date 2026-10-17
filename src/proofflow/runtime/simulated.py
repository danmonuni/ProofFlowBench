"""An offline stand-in for a model: solves from the rendered prompt alone.

``PromptSolverClient`` reads only the text an LLM agent would receive, parses
it with the flavor's own parser, forward-chains over the listed capabilities
(ground or schema), and answers in the JSON action format. It exists to test
the LLM pipeline without network access and to check one property a real model
silently depends on: *the prompt contains everything needed to solve the task*.
With ``omission > 0`` it skips each applicable derivation with that
probability, mirroring the symbolic omission-noise executor.

It reports no token usage (``last_usage`` stays ``None``); ``prompt_chars``
records prompt sizes so a dry run can estimate cost, clearly as an estimate.
It is not a model and its results are never LLM results.
"""
from __future__ import annotations

import json
import random
import re
from typing import Dict, List, Optional, Sequence, Set, Tuple

from ..core.terms import Atom, atom
from ..flavor.flavor import Flavor
from ..flavor.generative import LLMClient
from ..flavor.language import ParseError

_VARIABLE = re.compile(r"^\??[A-Za-z]$")
_RULE = re.compile(r"^\s+(R\d+)\.\s+(.*)$")
_TOLD = re.compile(r"^\s+\S+ told you: (.*)$")


def _is_var(name: str) -> bool:
    return bool(_VARIABLE.match(name))


def _key(name: str) -> str:
    return name.lstrip("?").lower()


class PromptSolverClient(LLMClient):
    name = "prompt-solver"

    def __init__(self, flavor: Flavor, omission: float = 0.0, seed: int = 0) -> None:
        self.flavor = flavor
        self.omission = omission
        self._rng = random.Random(seed)
        self._sent: Set[Tuple[str, Atom]] = set()
        self._skipped: Set[Tuple[str, Atom]] = set()
        self.prompt_chars: List[int] = []
        self.unreadable: List[str] = []

    # -- reading the prompt ---------------------------------------------------

    def _atom(self, text: str) -> Optional[Atom]:
        try:
            return self.flavor.parser.atom(text.strip())
        except ParseError:
            self.unreadable.append(text)
            return None

    def _sections(self, prompt: str) -> Dict[str, List[str]]:
        sections: Dict[str, List[str]] = {}
        current = None
        for line in prompt.splitlines():
            if line and not line.startswith(" "):
                current = line.rstrip(":") if line.endswith(":") else None
                if current:
                    sections[current] = []
            elif current and line.strip():
                sections[current].append(line)
        return sections

    def _peers(self, prompt: str) -> List[str]:
        match = (re.search(r"^Send to: (.*)$", prompt, re.M)
                 or re.search(r"^You can send messages only to: (.*)\.$", prompt, re.M)
                 or re.search(r"^Other participants: (.*)\.$", prompt, re.M))
        if not match or match.group(1).strip() in ("nobody", "none"):
            return []
        return [p.strip() for p in match.group(1).split(",")]

    def _compact(self, prompt: str):
        """Facts, received, established and rule lines of a compact prompt."""
        field = lambda name: next((l[len(name) + 2:] for l in prompt.splitlines()
                                   if l.startswith(name + ": ")), "")
        items = lambda text: [x.strip() for x in text.split("; ") if x.strip() and x.strip() != "none"]
        own = {a for t in items(field("Facts")) for a in [self._atom(t)] if a}
        received = {a for t in items(field("Got")) for a in [self._atom(t.split(": ", 1)[-1])] if a}
        established = {a for t in items(field("Also hold")) for a in [self._atom(t)] if a}
        rules = [tuple(t.split(" ", 1)) for t in items(field("Rules"))]
        return own, received, established, rules

    # -- reasoning ------------------------------------------------------------

    def _matches(self, pattern: Sequence[Atom], held: Set[Atom],
                 binding: Dict[str, str]):
        if not pattern:
            yield binding
            return
        first, rest = pattern[0], pattern[1:]
        for fact in held:
            if fact.predicate != first.predicate or fact.arity != first.arity:
                continue
            b = dict(binding)
            for term, value in zip(first.terms, fact.terms):
                if _is_var(term.name):
                    if b.setdefault(_key(term.name), value.name) != value.name:
                        break
                elif term.name != value.name:
                    break
            else:
                yield from self._matches(rest, held, b)

    @staticmethod
    def _ground(a: Atom, binding: Dict[str, str]) -> Atom:
        return atom(a.predicate, *(binding[_key(t.name)] if _is_var(t.name) else t.name
                                   for t in a.terms))

    def _say(self, a: Atom) -> str:
        return self.flavor.renderer.atom(a).rstrip(".")

    def complete(self, prompt: str, system: str = "", max_tokens: int = 2048) -> str:
        self.prompt_chars.append(len(prompt) + len(system))
        self.last_usage = None
        compact = "\nRules: " in prompt
        if compact:
            own, received, established, rule_lines = self._compact(prompt)
        else:
            sections = self._sections(prompt)
            own = {a for line in sections.get("What you started with", [])
                   if line.strip() != "nothing" for a in [self._atom(line)] if a}
            received = {a for line in sections.get("Since your last turn you were told", [])
                        for m in [_TOLD.match(line)] if m for a in [self._atom(m.group(1))] if a}
            established = {a for line in sections.get("You now also hold", [])
                           for a in [self._atom(line)] if a}
            rule_lines = [(m.group(1), m.group(2)) for line in sections.get("What you can establish", [])
                          for m in [_RULE.match(line)] if m]
        rules = []
        for label, text in rule_lines:
            try:
                rules.append((label, self.flavor.parser.rule(text if text.endswith(".") else text + ".")))
            except ParseError:
                self.unreadable.append(text)
        held = own | received | established
        derived: List[Tuple[str, Atom, Tuple[Atom, ...]]] = []
        changed = True
        while changed:
            changed = False
            for label, (premises, conclusion) in rules:
                for binding in list(self._matches(list(premises), held, {})):
                    fact = self._ground(conclusion, binding)
                    if fact in held or (label, fact) in self._skipped:
                        continue
                    if self.omission and self._rng.random() < self.omission:
                        self._skipped.add((label, fact))  # omitted for the episode
                        continue
                    held.add(fact)
                    derived.append((label, fact, tuple(self._ground(p, binding) for p in premises)))
                    changed = True
        producible = own | established | {fact for _, fact, _ in derived}
        sends = []
        for peer in self._peers(prompt):
            for fact in sorted(producible, key=str):
                if (peer, fact) not in self._sent:
                    self._sent.add((peer, fact))
                    sends.append({"statement": self._say(fact), "to": peer})
        key = "s" if compact else "statement"
        return json.dumps({
            "derive": [{key: self._say(f), "rule": label,
                        "from": [self._say(p) for p in premises]}
                       for label, f, premises in derived],
            "send": [{key: x["statement"], "to": x["to"]} for x in sends]})
