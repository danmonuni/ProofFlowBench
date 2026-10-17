"""LLM agents: the seam between the flavor layer and the runtime.

This is where the flavor design pays for itself.  The engine works in base
atoms; the model only ever sees the flavor's vocabulary and grammar.  An
:class:`LLMAgent` renders its context forward through the flavor and parses the
model's reply back through the same flavor's parser and the inverse renaming.
If that round trip is not exact, the reply is recorded as unparsed rather than
guessed at.

Three commitments are implemented here rather than
left to the caller.

*   **Parser coverage is part of the result**.  Every reply is
    counted, parsed or not, and unparseable ones stay in the denominator.  A
    silently dropped reply would turn a formatting failure into an apparent
    reasoning success.
*   **The agent receives only its permitted view**.  The prompt is
    built from :class:`~proofflow.core.instance.AgentView` and the context the
    engine supplies; this module never reads the oracle.
*   **Rule handles are local**.  An agent's rules are labelled
    ``R1..Rn`` in an order derived from their rendered text, so the labels
    cannot leak the generator's global ordering or a rule's depth in the proof.

A structured protocol may also improve the very
behaviour being measured.  Both formats below are therefore first-class and
declared per run: :class:`JsonActionFormat` is easy to score,
:class:`LineActionFormat` is closer to how a model writes unprompted, and
comparing them is an experiment, not an implementation detail.
"""

from __future__ import annotations

import abc
import json
import re
from dataclasses import dataclass, field
from typing import (Dict, FrozenSet, Iterable, List, Mapping, Optional,
                    Sequence, Tuple)

from ..core.instance import Instance
from ..core.terms import Atom, var
from ..flavor.flavor import Flavor
from ..flavor.framing import build_directory
from ..flavor.language import ParseError
from ..flavor.generative import LLMClient
from ..partition.ownership import PUBLIC, AgentId
from .agents import Agent, AgentAction, AgentContext, Inference, Send


@dataclass
class ParsedAction:
    """What survived parsing, and what did not."""

    inferences: Tuple[Inference, ...] = ()
    sends: Tuple[Send, ...] = ()
    unparsed: Tuple[str, ...] = ()
    halt: bool = False

    @property
    def clean(self) -> bool:
        return not self.unparsed


class ResponseFormat(abc.ABC):
    """How an agent is asked to reply, and how that reply is read back."""

    name = "format"

    @abc.abstractmethod
    def instructions(self, peers: Sequence[AgentId]) -> str:
        ...

    @abc.abstractmethod
    def parse(self, text: str, decode: "SurfaceCodec") -> ParsedAction:
        ...


class SurfaceCodec:
    """Translates between base atoms and one flavor's surface forms.

    Rule labels are assigned from the *rendered* rule text in sorted order.  A
    label therefore carries no information about where the rule sits in the
    proof: local rule ids must not expose global ordering.
    """

    def __init__(self, flavor: Flavor, rules: Sequence[Tuple[Tuple[Atom, ...], Atom]],
                 rule_sources: Sequence[str]) -> None:
        self.flavor = flavor
        self._inverse = flavor.renaming.inverse()
        rendered = [
            (flavor.rule(premises, conclusion), source)
            for (premises, conclusion), source in zip(rules, rule_sources)
        ]
        rendered.sort(key=lambda pair: pair[0])
        self.rule_text: Dict[str, str] = {}
        self.rule_source: Dict[str, str] = {}
        for i, (text, source) in enumerate(rendered, start=1):
            label = "R{}".format(i)
            self.rule_text[label] = text
            self.rule_source[label] = source

    def render_atom(self, a: Atom) -> str:
        return self.flavor.clause(a)

    def parse_atom(self, text: str) -> Atom:
        """Surface form to base atom.  Raises :class:`ParseError` if it is not one."""
        surface = self.flavor.parser.atom(text.strip())
        return self._inverse.atom(surface)

    def resolve_rule(self, label: Optional[str]) -> Optional[str]:
        if label is None:
            return None
        return self.rule_source.get(label.strip().upper())


_ATOM_LIST_SEPARATOR = re.compile(r"\s*;\s*")


class JsonActionFormat(ResponseFormat):
    """A single JSON object.  Easy to score; declare it as a condition."""

    name = "json"

    def instructions(self, peers: Sequence[AgentId]) -> str:
        schema = (
            '{"derive": [{"statement": "<a statement>", "rule": "R1", '
            '"from": ["<statement>", "<statement>"]}], '
            '"send": [{"statement": "<a statement>", "to": "<participant>"}]}')
        return (
            "Reply with one JSON object and nothing else:\n" + schema + "\n"
            "Use either list empty when you have nothing to add. Write each "
            "statement in exactly the form used above, without a full stop. A "
            "statement is a single fact, never a rule; to send several facts, "
            "add one entry for each. "
            "Participants you may write to: "
            + (", ".join(peers) or "none") + ".")

    def parse(self, text: str, decode: SurfaceCodec) -> ParsedAction:
        blob = _extract_json(text)
        if blob is None:
            return ParsedAction(unparsed=("reply contained no JSON object",))
        try:
            payload = json.loads(blob)
        except json.JSONDecodeError as exc:
            return ParsedAction(unparsed=("JSON did not parse: {}".format(exc),))
        if not isinstance(payload, dict):
            return ParsedAction(unparsed=("JSON was not an object",))

        inferences: List[Inference] = []
        sends: List[Send] = []
        unparsed: List[str] = []

        for entry in _as_list(payload.get("derive")):
            if not isinstance(entry, dict):
                unparsed.append("derive entry was not an object: {!r}".format(entry))
                continue
            try:
                conclusion = decode.parse_atom(str(entry.get("statement", entry.get("s", ""))))
                # Premises are informational (the verifier checks holdings),
                # so a premise written as {"s": ...} is unwrapped, not rejected.
                premises = tuple(decode.parse_atom(str(p.get("s", p.get("statement", "")))
                                                   if isinstance(p, dict) else str(p))
                                 for p in _as_list(entry.get("from")))
            except ParseError as exc:
                unparsed.append("derive entry: {}".format(exc))
                continue
            inferences.append(Inference(
                atom=conclusion,
                rule_id=decode.resolve_rule(entry.get("rule", entry.get("r"))),
                premises=premises))

        for entry in _as_list(payload.get("send")):
            if not isinstance(entry, dict):
                unparsed.append("send entry was not an object: {!r}".format(entry))
                continue
            recipient = entry.get("to")
            if not isinstance(recipient, str) or not recipient:
                unparsed.append("send entry had no recipient: {!r}".format(entry))
                continue
            try:
                payload_atom = decode.parse_atom(str(entry.get("statement", entry.get("s", ""))))
            except ParseError as exc:
                unparsed.append("send entry: {}".format(exc))
                continue
            sends.append(Send(recipient.strip(), payload_atom))

        return ParsedAction(tuple(inferences), tuple(sends), tuple(unparsed),
                            halt=bool(payload.get("halt")))


class CompactJsonFormat(JsonActionFormat):
    """The JSON action format with short keys and a one-line instruction."""

    name = "json-compact"

    def instructions(self, peers: Sequence[AgentId]) -> str:
        return ('Reply only JSON: {"derive":[{"s":fact,"r":"R1","from":[facts]}],'
                '"send":[{"s":fact,"to":agent}]}. One fact per item; [] if none.')


_DERIVE_RE = re.compile(
    r"^DERIVE\s+(?P<conclusion>.+?)"
    r"(?:\s+BY\s+(?P<rule>R\d+))?"
    r"(?:\s+FROM\s+(?P<premises>.+?))?$", re.IGNORECASE)
_SEND_RE = re.compile(r"^SEND\s+(?P<statement>.+?)\s+TO\s+(?P<to>\S+)$", re.IGNORECASE)


class LineActionFormat(ResponseFormat):
    """One instruction per line.  Closer to unprompted writing than JSON."""

    name = "lines"

    def instructions(self, peers: Sequence[AgentId]) -> str:
        return (
            "Reply with one instruction per line and nothing else:\n"
            "  DERIVE <statement> BY R1 FROM <statement>; <statement>\n"
            "  SEND <statement> TO <participant>\n"
            "Write each statement in exactly the form used above, without a "
            "full stop. Reply with no lines if you have nothing to add. "
            "Participants you may write to: {}.".format(", ".join(peers) or "none"))

    def parse(self, text: str, decode: SurfaceCodec) -> ParsedAction:
        inferences: List[Inference] = []
        sends: List[Send] = []
        unparsed: List[str] = []
        halt = False

        for raw in text.splitlines():
            line = raw.strip().rstrip(".").strip()
            if not line:
                continue
            if line.upper() in ("HALT", "STOP", "DONE"):
                halt = True
                continue
            match = _SEND_RE.match(line)
            if match:
                try:
                    sends.append(Send(match.group("to").strip(),
                                      decode.parse_atom(match.group("statement"))))
                except ParseError as exc:
                    unparsed.append("{!r}: {}".format(raw.strip(), exc))
                continue
            match = _DERIVE_RE.match(line)
            if match:
                try:
                    conclusion = decode.parse_atom(match.group("conclusion"))
                    premise_text = match.group("premises") or ""
                    premises = tuple(
                        decode.parse_atom(part)
                        for part in _ATOM_LIST_SEPARATOR.split(premise_text)
                        if part.strip())
                except ParseError as exc:
                    unparsed.append("{!r}: {}".format(raw.strip(), exc))
                    continue
                inferences.append(Inference(
                    atom=conclusion,
                    rule_id=decode.resolve_rule(match.group("rule")),
                    premises=premises))
                continue
            unparsed.append("{!r}: no instruction recognised".format(raw.strip()))

        return ParsedAction(tuple(inferences), tuple(sends), tuple(unparsed), halt)


class BriefingLineFormat(LineActionFormat):
    """:class:`LineActionFormat` without rule handles, for narrative briefings.

    A briefing states the agent's rules in prose, so there are no ``R1..Rn``
    labels to cite; ``DERIVE`` lines name only the statements, and the
    verifier finds the ground rule that licenses them. Parsing is unchanged.
    """

    name = "lines-briefing"

    def instructions(self, peers: Sequence[AgentId]) -> str:
        return (
            "Reply with one instruction per line and nothing else:\n"
            "  DERIVE <statement> FROM <statement>; <statement>\n"
            "  SEND <statement> TO <participant>\n"
            "Write each statement exactly as in the list of statements above, "
            "without a full stop. Reply with no lines if you have nothing to "
            "add. Participants you may write to: {}.".format(", ".join(peers) or "none"))


def _as_list(value) -> List:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    return [value]


def _extract_json(text: str) -> Optional[str]:
    """The first balanced ``{...}`` block, so surrounding prose is tolerated."""
    start = text.find("{")
    if start < 0:
        return None
    depth = 0
    in_string = False
    escaped = False
    for i in range(start, len(text)):
        ch = text[i]
        if in_string:
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    return None


@dataclass
class LLMAgentLog:
    """Every call, with parser coverage kept as a rate over all replies."""

    agent: AgentId
    calls: int = 0
    parsed_clean: int = 0
    replies_with_unparsed: int = 0
    unparsed: List[str] = field(default_factory=list)
    exchanges: List[Tuple[int, str, str]] = field(default_factory=list)
    #: Provider-reported usage per call (``None`` entries when unavailable).
    usage: List[Optional[dict]] = field(default_factory=list)
    #: Turns answered without a model call because nothing had changed.
    skipped_idle: int = 0

    def tokens(self) -> Optional[dict]:
        """Summed token usage, or ``None`` if any call lacked usage data.

        Cached replays are counted separately: their tokens were spent when the
        cache entry was recorded, not in this run.
        """
        if not self.usage or any(u is None for u in self.usage):
            return None
        keys = ("input_tokens", "output_tokens", "cache_creation_input_tokens",
                "cache_read_input_tokens")
        live = [u for u in self.usage if not u.get("from_cache")]
        total = {k: sum(u.get(k, 0) for u in live) for k in keys}
        total["calls"] = len(live)
        total["cached_calls"] = len(self.usage) - len(live)
        total["refusals"] = sum(u.get("stop_reason") == "refusal" for u in self.usage)
        total["truncated"] = sum(u.get("stop_reason") == "max_tokens" for u in self.usage)
        total["served_by_other_model"] = sum(_other_model(u) for u in self.usage)
        return total

    @property
    def parser_coverage(self) -> Optional[float]:
        """Fraction of replies that parsed with nothing left over.

        ``None`` before any call, rather than a misleading 1.0.
        """
        if self.calls == 0:
            return None
        return self.parsed_clean / self.calls


def _schema(item) -> Optional[List[Tuple[Tuple[Atom, ...], Atom]]]:
    """An axiom's premise/conclusion patterns with readable variables, if it has them."""
    if item.kind != "axiom":
        return None
    from ..logics.operational_el import patterns
    try:
        premises, conclusions = patterns(item.payload)
    except (TypeError, ValueError, AttributeError):
        return None
    names = {}
    for a in (*premises, *conclusions):
        for t in a.variables:
            names.setdefault(t, var("XYZWUV"[len(names)] if len(names) < 6 else "V{}".format(len(names))))
    rename = lambda a: a.substitute(names)
    return [(tuple(rename(p) for p in premises), rename(c)) for c in conclusions]


def _other_model(usage: dict) -> bool:
    """True when a fallback model, not the requested one, served the call."""
    served, requested = usage.get("served_model"), usage.get("requested_model")
    return bool(served and requested and not served.startswith(requested))


SYSTEM_PROMPT = (
    "You are one participant in a group working on a shared question. You each "
    "know different things. You can state what follows from what you know, and "
    "you can tell another participant something you have established. You "
    "cannot see what anyone else knows. Only state something you can support "
    "from what you have been told or have established yourself."
)


COMPACT_SYSTEM = ("You are one agent in a team. You see only your own facts and rules. "
                  "Derive with your rules; send facts you hold to agents you can reach.")


class LLMAgent(Agent):
    """An agent backed by a language model, speaking one flavor's language."""

    name = "llm"

    def __init__(self, instance: Instance, agent: AgentId, flavor: Flavor,
                 client: LLMClient, response_format: Optional[ResponseFormat] = None,
                 model: str = "unknown", with_directory: bool = True,
                 max_tokens: int = 16000, system: str = SYSTEM_PROMPT,
                 skip_idle: bool = False, capabilities: str = "ground",
                 recipients: Optional[Sequence[AgentId]] = None,
                 prompt_style: str = "full", briefing: Optional[str] = None) -> None:
        """``capabilities`` chooses how owned skills are shown.

        ``"ground"`` lists every ground instance the agent may apply.
        ``"schema"`` lists each owned TBox axiom once, with variables, as a
        system prompt would state a reusable skill; the verifier still checks
        each claimed inference against the ground instances. Sources without
        an axiom schema (plain Horn rules) are listed as ground rules.

        ``briefing`` (the text of an agent :class:`~proofflow.flavor.narrative.Narrative`)
        replaces the rule list: the agent reads its rules only in that prose,
        and is shown instead the closed list of statements it may use, so its
        replies are parsed exactly as before. The default reply format then
        becomes :class:`BriefingLineFormat`, which has no rule handles.
        """
        if capabilities not in ("ground", "schema"):
            raise ValueError("capabilities must be 'ground' or 'schema'")
        if prompt_style not in ("full", "compact"):
            raise ValueError("prompt_style must be 'full' or 'compact'")
        self.prompt_style = prompt_style
        # Under a static topology an agent knows its own outgoing channels,
        # as an organisation chart would tell it; nothing else is revealed.
        self.recipients = tuple(recipients) if recipients is not None else None
        self.agent = agent
        self.flavor = flavor
        self.client = client
        self.briefing = briefing
        self.format = response_format or (BriefingLineFormat() if briefing else LineActionFormat())
        self.model = model
        self.max_tokens = max_tokens
        self.system = system
        self.skip_idle = skip_idle
        self._last_state: Optional[Tuple] = None
        self._last_clean = True
        self._last_claims: Tuple[Atom, ...] = ()
        self.log = LLMAgentLog(agent=agent)
        # The names agents are shown under (opaque in the abstract presentation)
        # and the inverse used to read recipients back.
        self._shown = flavor.agent_map(instance.agents)
        self._base_agent = {v: k for k, v in self._shown.items()}

        ownership, theory = instance.ownership, instance.theory
        self._view = instance.public_view(agent)
        self._query_text = flavor.clause(instance.query)

        rules: List[Tuple[Tuple[Atom, ...], Atom]] = []
        sources: List[str] = []
        seen = set()
        for step in instance.local_steps(agent):
            root = theory.root_source(step.source)
            schema = _schema(theory.sources[root]) if capabilities == "schema" else None
            for premises, conclusion in schema or [(tuple(sorted(step.premises, key=str)),
                                                     step.conclusion)]:
                key = (root, premises, conclusion)
                if key in seen:
                    continue
                seen.add(key)
                rules.append((premises, conclusion))
                sources.append(root)
        self.codec = SurfaceCodec(flavor, rules, sources)
        # Under a briefing: every statement the agent's own steps mention,
        # rendered as its flavor parses them, in sorted surface order.
        mentioned = {instance.query}
        for step in instance.local_steps(agent):
            mentioned.update(step.premises)
            mentioned.add(step.conclusion)
        mentioned.update(ownership.facts_of(theory, agent))
        self._statements = tuple(sorted(self.codec.render_atom(a) for a in mentioned))

        self._initial = tuple(sorted(ownership.facts_of(theory, agent), key=str))
        self._directory = None
        if with_directory and flavor.framing.mode != "none":
            self._directory = build_directory(theory, ownership, flavor.framing,
                                              rename=flavor.renaming.predicate)

    # -- prompt ---------------------------------------------------------

    def _name(self, agent: AgentId) -> str:
        return self._shown.get(agent, agent)

    def _names(self, agents: Sequence[AgentId]) -> List[str]:
        return [self._name(a) for a in agents]

    def build_prompt(self, ctx: AgentContext) -> str:
        if self.prompt_style == "compact":
            return self._compact_prompt(ctx)
        lines: List[str] = ["You are {}.".format(self._name(self.agent))]
        if self._directory and self.agent in self._directory:
            lines.append("Your role: {}.".format(self._directory[self.agent]))
        lines.append("")
        lines.append("The question: is it the case that {}?".format(self._query_text))
        if self._view.is_answering_agent:
            lines.append("You are the participant who must answer it.")
        lines.append("")

        lines.append("What you started with:")
        lines.extend("  " + self.codec.render_atom(a) for a in self._initial)
        if not self._initial:
            lines.append("  nothing")

        if self.briefing is not None:
            lines.append("")
            lines.append("Your briefing:")
            lines.append(self.briefing.strip())
            lines.append("")
            lines.append("Statements you may use, written exactly like this:")
            lines.extend("  " + t for t in self._statements)
        elif self.codec.rule_text:
            lines.append("")
            lines.append("What you can establish:")
            for label in sorted(self.codec.rule_text, key=_label_order):
                lines.append("  {}. {}".format(label, self.codec.rule_text[label]))

        if ctx.inbox:
            lines.append("")
            lines.append("Since your last turn you were told:")
            for sender, a in ctx.inbox:
                lines.append("  {} told you: {}".format(self._name(sender), self.codec.render_atom(a)))

        established = tuple(sorted(set(ctx.held) - set(self._initial), key=str))
        if established:
            lines.append("")
            lines.append("You now also hold:")
            lines.extend("  " + self.codec.render_atom(a) for a in established)

        lines.append("")
        writable = self.recipients if self.recipients is not None else self._view.peers
        lines.append("Other participants: {}.".format(", ".join(self._names(self._view.peers))))
        if self.recipients is not None:
            lines.append("You can send messages only to: {}.".format(
                ", ".join(self._names(writable)) or "nobody"))
        if self._directory:
            for peer in self._view.peers:
                if peer in self._directory:
                    lines.append("  {}: {}".format(self._name(peer), self._directory[peer]))

        if ctx.messages_remaining is not None:
            lines.append("")
            lines.append("You may send {} more message(s) between you.".format(
                ctx.messages_remaining))

        lines.append("")
        lines.append("This is turn {}.".format(ctx.round))
        lines.append(self.format.instructions(self._names(writable)))
        return "\n".join(lines)

    def _compact_prompt(self, ctx: AgentContext) -> str:
        """The same information as the full prompt, in a few short lines."""
        say = lambda atoms: "; ".join(self.codec.render_atom(a).rstrip(".") for a in atoms) or "none"
        writable = self.recipients if self.recipients is not None else self._view.peers
        lines = ["You: {}. Goal: {}{}.".format(
                     self._name(self.agent), self._query_text.rstrip("."),
                     " (you answer)" if self._view.is_answering_agent else ""),
                 "Facts: " + say(self._initial)]
        if self.briefing is not None:
            lines.append("Briefing: " + " ".join(self.briefing.split()))
            lines.append("Statements: " + "; ".join(t.rstrip(".") for t in self._statements))
        else:
            lines.append("Rules: " + ("; ".join("{} {}".format(label, self.codec.rule_text[label].rstrip("."))
                                                for label in sorted(self.codec.rule_text, key=_label_order))
                                      or "none"))
        if ctx.inbox:
            lines.append("Got: " + "; ".join("{}: {}".format(
                self._name(sender), self.codec.render_atom(a).rstrip(".")) for sender, a in ctx.inbox))
        established = tuple(sorted(set(ctx.held) - set(self._initial), key=str))
        if established:
            lines.append("Also hold: " + say(established))
        for note in getattr(self, 'notes', None) or ():
            lines.append(note)
        lines.append("Send to: " + (", ".join(self._names(writable)) or "nobody"))
        lines.append("Turn {}. {}".format(ctx.round, self.format.instructions(self._names(writable))))
        return "\n".join(lines)

    # -- policy ---------------------------------------------------------

    def act(self, ctx: AgentContext) -> AgentAction:
        # ``skip_idle`` is a declared cost control: an agent that has already
        # answered once and has received and gained nothing since is not
        # prompted again. It changes the condition, so it is logged.
        # A malformed last reply, or a claim the verifier rejected (it is not
        # held now), is retried rather than skipped.
        state = (frozenset(ctx.held), ctx.inbox)
        rejected = any(a not in ctx.held for a in self._last_claims)
        if self.skip_idle and self._last_state is not None and not ctx.inbox \
                and frozenset(ctx.held) == self._last_state[0] and self._last_clean and not rejected:
            self.log.skipped_idle += 1
            return AgentAction()
        self._last_state = state
        prompt = self.build_prompt(ctx)
        self.client.last_usage = None
        reply = self.client.complete(prompt, system=self.system,
                                     max_tokens=self.max_tokens)
        self.log.calls += 1
        self.log.exchanges.append((ctx.round, prompt, reply))
        self.log.usage.append(getattr(self.client, "last_usage", None))

        parsed = self.format.parse(reply, self.codec)
        self._last_clean = parsed.clean
        self._last_claims = tuple(i.atom for i in parsed.inferences)
        if parsed.clean:
            self.log.parsed_clean += 1
        else:
            self.log.replies_with_unparsed += 1
            self.log.unparsed.extend(parsed.unparsed)

        sends = tuple(Send(self._base_agent.get(s.recipient, s.recipient), s.atom)
                      for s in parsed.sends)
        return AgentAction(inferences=parsed.inferences, sends=sends,
                           halt=parsed.halt)

    @property
    def model_calls(self) -> int:
        return self.log.calls


def _label_order(label: str) -> Tuple[int, str]:
    match = re.match(r"^R(\d+)$", label)
    return (int(match.group(1)), label) if match else (10 ** 6, label)


def llm_agents(instance: Instance, flavor: Flavor, client: LLMClient,
               response_format: Optional[ResponseFormat] = None,
               model: str = "unknown", **kwargs) -> Dict[AgentId, LLMAgent]:
    """One :class:`LLMAgent` per agent, all sharing a client and a flavor."""
    return {
        agent: LLMAgent(instance, agent, flavor, client, response_format,
                        model=model, **kwargs)
        for agent in instance.agents
    }


def parser_coverage(agents: Mapping[AgentId, LLMAgent]) -> Optional[float]:
    """Replies that parsed cleanly, over every reply any agent produced."""
    calls = sum(a.log.calls for a in agents.values())
    if calls == 0:
        return None
    return sum(a.log.parsed_clean for a in agents.values()) / calls
