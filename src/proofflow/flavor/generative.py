"""Optional generative flavor, with the certification it cannot have.

There is a hard line: a controlled renderer can satisfy a strict
invariance contract, but "unrestricted prose requires semantic review;
generating it from a logical AST does not certify equivalence".  This module
respects that line rather than working around it.

What a generative rendering gets instead is a *back-translation check*.  The
model is asked to express the theory as prose, then asked to translate its own
prose back into the controlled language, and that translation is parsed and
compared with the theory.  A pass is evidence, not a proof: the same model
produced both directions, so it can agree with itself about a meaning the text
does not carry.  A failure, on the other hand, is conclusive -- something was
lost -- which is why the check is worth running even though it cannot certify.

Every rendering therefore carries its verification status, the exact prompts,
the raw response and the model identifier, and the status travels with any
result computed from it.  A generative flavor whose check did not pass is
usable only in a condition that is reported as uncertified.

No provider SDK is imported here.  :class:`LLMClient` is a one-method protocol;
:class:`OpenAICompatibleClient` talks to any chat-completions endpoint with
the standard library, and :class:`ScriptedClient` makes every test run offline.
"""

from __future__ import annotations

import abc
import hashlib
import json
import os
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Mapping, Optional, Sequence, Tuple

from ..logics.horn import HornTheory
from .flavor import Flavor
from .language import ParseError, Parser
from .renaming import Renaming


class LLMClient(abc.ABC):
    """Provider-neutral text completion.

    After each call, ``last_usage`` holds what the provider reported for it
    (token counts, stop reason, serving model), or ``None`` when the client
    has no usage information. Usage is never estimated and labelled measured.
    """

    name = "client"
    last_usage: Optional[Dict] = None

    @abc.abstractmethod
    def complete(self, prompt: str, system: str = "", max_tokens: int = 2048) -> str:
        ...


class ScriptedClient(LLMClient):
    """Returns canned responses.  For tests and for replaying a saved run."""

    name = "scripted"

    def __init__(self, responses: Sequence[str]) -> None:
        self._responses = list(responses)
        self.calls: List[Tuple[str, str]] = []

    def complete(self, prompt: str, system: str = "", max_tokens: int = 2048) -> str:
        self.calls.append((system, prompt))
        if not self._responses:
            raise RuntimeError("ScriptedClient ran out of responses")
        return self._responses.pop(0)


class OpenAICompatibleClient(LLMClient):
    """Chat-completions client for any OpenAI-compatible server, stdlib only.

    Covers local open-weight models (Ollama, vLLM, LM Studio, llama.cpp
    server) and hosted open-model APIs. The default targets a local Ollama.
    ``reasoning_effort`` is passed through when set (Ollama: ``"none"``
    disables thinking for reasoning models); the reply's ``content`` is used
    and any separate ``reasoning`` field is ignored, while inline
    ``<think>...</think>`` blocks are stripped. Usage is what the server
    reports; ``finish_reason == "length"`` is recorded as ``max_tokens``.
    """

    name = "openai-compatible"

    def __init__(self, model: str = "qwen3.5:9b",
                 base_url: str = "http://localhost:11434/v1",
                 api_key: Optional[str] = None, reasoning_effort: Optional[str] = None,
                 temperature: Optional[float] = None, seed: Optional[int] = None,
                 timeout: float = 900.0, extra: Optional[Dict] = None, retries: int = 4,
                 routing: Optional[Dict] = None) -> None:
        """``extra`` is merged into every request body (e.g. OpenRouter's
        ``{"reasoning": {"effort": "low"}}``). Hosted endpoints read the key
        from ``api_key`` or, for OpenRouter, ``OPENROUTER_API_KEY``."""
        self.model = model
        self.extra = dict(extra or {})
        # ``routing`` is merged into the body after ``extra`` but is not part of the
        # request envelope: which provider serves a call does not change what is
        # asked (every call records the provider that served it).
        self.routing = dict(routing or {})
        self.retries = retries
        if api_key is None and "openrouter.ai" in base_url:
            api_key = os.environ.get("OPENROUTER_API_KEY") or None
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.reasoning_effort = reasoning_effort
        self.temperature = temperature
        self.seed = seed
        self.timeout = timeout

    def request(self, prompt: str, system: str, max_tokens: int) -> Dict:
        messages = ([{"role": "system", "content": system}] if system else []) + \
            [{"role": "user", "content": prompt}]
        body: Dict = {"model": self.model, "messages": messages, "max_tokens": max_tokens}
        for key in ("reasoning_effort", "temperature", "seed"):
            if getattr(self, key) is not None:
                body[key] = getattr(self, key)
        if "openrouter.ai" in self.base_url:
            body["usage"] = {"include": True}  # report the billed cost per call
        body.update(self.extra)
        for key, value in self.routing.items():
            if isinstance(value, dict) and isinstance(body.get(key), dict):
                merged = dict(body[key])
                for k, v in value.items():
                    merged[k] = sorted(set(merged.get(k, [])) | set(v)) if isinstance(v, list) else v
                body[key] = merged
            else:
                body[key] = value
        return body

    def complete(self, prompt: str, system: str = "",
                 max_tokens: int = 16000) -> str:  # pragma: no cover - network
        import time
        import urllib.request
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = "Bearer " + self.api_key
        req = urllib.request.Request(
            self.base_url + "/chat/completions", headers=headers, method="POST",
            data=json.dumps(self.request(prompt, system, max_tokens)).encode("utf-8"))
        import http.client
        import urllib.error
        started = time.perf_counter()
        for attempt in range(self.retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as response:
                    payload = json.loads(response.read().decode("utf-8"))
                if "choices" not in payload:  # some providers report errors in a 200
                    raise RuntimeError("no choices in response: {}".format(str(payload)[:300]))
                break
            except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError, RuntimeError,
                    http.client.HTTPException, ConnectionError, ValueError) as exc:
                # HTTPException covers a response cut off mid-stream (IncompleteRead), and
                # ValueError a body that is not JSON: both are retried like network errors.
                code = getattr(exc, "code", None)
                if attempt == self.retries or (code is not None and code < 500 and code != 429):
                    if isinstance(exc, urllib.error.HTTPError):
                        detail = exc.read().decode("utf-8", "replace")[:500]
                        raise RuntimeError("HTTP {} from {}: {}".format(code, self.base_url, detail)) from exc
                    if isinstance(exc, RuntimeError):
                        raise
                    raise RuntimeError("{} from {}: {}".format(type(exc).__name__, self.base_url, exc)) from exc
                time.sleep(min(60, 2 ** attempt * 2))
        choice = payload["choices"][0]
        usage = payload.get("usage") or {}
        finish = choice.get("finish_reason")
        self.last_usage = {
            "input_tokens": usage.get("prompt_tokens", 0),
            "output_tokens": usage.get("completion_tokens", 0),
            "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0,
            "stop_reason": "max_tokens" if finish == "length" else finish,
            "requested_model": self.model, "served_model": payload.get("model"),
            "provider": payload.get("provider"), "cost_usd": usage.get("cost"),
            "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens"),
            "seconds": round(time.perf_counter() - started, 3),
        } if usage else None
        return strip_thinking(choice["message"].get("content") or "")


class BudgetExceeded(RuntimeError):
    pass


class BudgetClient(LLMClient):
    """Refuses to send a call once the provider-reported spend reaches ``budget_usd``.

    Spend is the sum of ``cost_usd`` in each call's usage; when a provider
    reports no cost, ``prices`` ($ per million input and output tokens) is
    used instead. Cached replays (``from_cache``) cost nothing.
    """

    name = "budget"

    def __init__(self, inner: LLMClient, budget_usd: float,
                 prices: Optional[Tuple[float, float]] = None) -> None:
        self.inner = inner
        self.budget_usd = budget_usd
        self.prices = prices
        self.spent_usd = 0.0

    def complete(self, prompt: str, system: str = "", max_tokens: int = 2048) -> str:
        if self.spent_usd >= self.budget_usd:
            raise BudgetExceeded("spent ${:.4f} of ${:.4f}".format(self.spent_usd, self.budget_usd))
        text = self.inner.complete(prompt, system=system, max_tokens=max_tokens)
        self.last_usage = getattr(self.inner, "last_usage", None)
        usage = self.last_usage or {}
        if not usage.get("from_cache"):
            if usage.get("cost_usd") is not None:
                self.spent_usd += float(usage["cost_usd"])
            elif self.prices and usage:
                self.spent_usd += (usage.get("input_tokens", 0) * self.prices[0]
                                   + usage.get("output_tokens", 0) * self.prices[1]) / 1e6
        return text


def load_env(path: str) -> None:
    """Read KEY=VALUE lines into the environment without overriding it."""
    if not os.path.exists(path):
        return
    with open(path, "r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                if value.strip() and not os.environ.get(key.strip()):
                    os.environ[key.strip()] = value.strip().strip('"').strip("'")


def strip_thinking(text: str) -> str:
    """Remove inline ``<think>...</think>`` blocks some open models emit."""
    import re
    return re.sub(r"<think>.*?</think>", "", text, flags=re.S).strip()


#: Version of the request envelope stored with new cache entries.
REQUEST_SCHEMA = 1
_ENVELOPE_FIELDS = ("model", "base_url", "reasoning_effort", "effort", "temperature",
                    "seed", "extra", "fallbacks")


def request_envelope(client: LLMClient, sample_id: Optional[object] = None) -> Dict:
    """The request identity of ``client`` beyond the prompt, without credentials.

    Records the client kind, model, endpoint, reasoning and sampling settings,
    provider options (``extra``), the independent sample id and the schema
    version. Unknown attributes are simply absent.
    """
    env: Dict = {"schema": REQUEST_SCHEMA, "client": getattr(client, "name", type(client).__name__),
                 "sample_id": sample_id}
    for key in _ENVELOPE_FIELDS:
        value = getattr(client, key, None)
        if value is not None and value != {}:
            env[key] = value
    return json.loads(json.dumps(env, sort_keys=True, default=str))


class CachingClient(LLMClient):
    """Wraps a client with an on-disk cache keyed by the exact request.

    Prompts and responses are stored so a trace can be
    replayed.  Caching gives that for free and makes a rendering sweep
    idempotent, but it does not make provider output reproducible: a cache miss
    on a later run can return different text, and the stored record is what the
    experiment actually used.

    Request identity. Legacy entries are keyed by ``(system, prompt,
    max_tokens)`` only and carry no envelope; they are still replayed (so
    saved runs reproduce) but counted in ``legacy_hits`` and flagged by
    ``last_source == "legacy"``, because their model, endpoint and sampling
    settings are not recorded. Every *new* entry stores a
    :func:`request_envelope` and is keyed by prompt and envelope, so a request
    with a different model, endpoint, reasoning/sampling setting or sample id
    never reuses it. ``reuse_legacy=False`` refuses legacy entries too.
    ``sample_id`` separates deliberate repetitions: ``None`` (the default)
    replays or memoises the same response, a distinct id draws a fresh
    sample. It can be changed between calls.
    """

    name = "caching"

    def __init__(self, inner: LLMClient, path: str, sample_id: Optional[object] = None,
                 reuse_legacy: bool = True) -> None:
        self.inner = inner
        self.path = path
        self.sample_id = sample_id
        self.reuse_legacy = reuse_legacy
        self._cache: Dict[str, object] = {}
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as fh:
                self._cache = json.load(fh)
        self.hits = 0
        self.misses = 0
        self.legacy_hits = 0
        #: ``"legacy"``, ``"envelope"`` (a hit) or ``"miss"`` for the last call.
        self.last_source: Optional[str] = None

    @staticmethod
    def _key(system: str, prompt: str, max_tokens: int) -> str:
        """The legacy key. Unchanged so that existing caches replay."""
        blob = json.dumps([system, prompt, max_tokens], sort_keys=True)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    @staticmethod
    def _envelope_key(system: str, prompt: str, max_tokens: int, envelope: Mapping) -> str:
        blob = json.dumps([system, prompt, max_tokens, envelope], sort_keys=True)
        return "env{}-".format(REQUEST_SCHEMA) + hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def envelope(self) -> Dict:
        return request_envelope(self.inner, self.sample_id)

    def _replay(self, entry) -> str:
        if isinstance(entry, str):  # entries written before usage was recorded
            self.last_usage = None
            return entry
        # The tokens were spent when the entry was recorded, not now.
        self.last_usage = dict(entry["usage"], from_cache=True) if entry.get("usage") else None
        return entry["text"]

    def complete(self, prompt: str, system: str = "", max_tokens: int = 2048) -> str:
        envelope = self.envelope()
        key = self._envelope_key(system, prompt, max_tokens, envelope)
        entry = self._cache.get(key)
        if isinstance(entry, dict) and entry.get("envelope") == envelope:
            self.hits += 1
            self.last_source = "envelope"
            return self._replay(entry)
        legacy = self._cache.get(self._key(system, prompt, max_tokens))
        if (legacy is not None and self.reuse_legacy and self.sample_id is None
                and not (isinstance(legacy, dict) and "envelope" in legacy)):
            self.hits += 1
            self.legacy_hits += 1
            self.last_source = "legacy"
            return self._replay(legacy)
        self.misses += 1
        self.last_source = "miss"
        text = self.inner.complete(prompt, system=system, max_tokens=max_tokens)
        self.last_usage = getattr(self.inner, "last_usage", None)
        self._cache[key] = {"text": text, "usage": self.last_usage, "envelope": envelope}
        directory = os.path.dirname(self.path)
        if directory:
            os.makedirs(directory, exist_ok=True)
        with open(self.path, "w", encoding="utf-8") as fh:
            json.dump(self._cache, fh, indent=1, sort_keys=True)
        return text


RENDER_SYSTEM = (
    "You rewrite a small formal theory as natural prose. You must preserve "
    "every stated fact and every stated rule exactly, add no new facts or "
    "rules, and state nothing the theory does not state. Do not solve the "
    "problem, do not draw conclusions, and do not mention logic, rules, "
    "premises or proofs as such."
)

BACKTRANSLATE_SYSTEM = (
    "You translate prose back into a restricted formal notation. Output only "
    "the notation, one statement per line, and nothing else. Translate what "
    "the prose states, not what you infer from it."
)


@dataclass(frozen=True)
class GenerativeRendering:
    """A generated rendering, with its provenance and its verification status.

    ``verified`` is three-valued in effect: ``True`` means the back-translation
    round trip reproduced the theory, ``False`` means it did not, and a
    rendering produced with ``verify=False`` carries ``checked=False`` so that
    an unchecked rendering is never mistaken for a passing one.
    """

    text: str
    base_text: str
    flavor: str
    model: str
    checked: bool
    verified: bool
    mismatches: Tuple[str, ...]
    render_prompt: str
    backtranslation: str = ""
    backtranslate_prompt: str = ""

    @property
    def certified(self) -> bool:
        """Always false.  Prose equivalence is reviewed, never certified."""
        return False

    def status(self) -> str:
        if not self.checked:
            return "unchecked: no back-translation was run"
        if self.verified:
            return ("back-translation round trip reproduced the theory; this is "
                    "evidence of preservation, not a certificate")
        return "back-translation FAILED: {}".format("; ".join(self.mismatches[:3]))


class GenerativeFlavor:
    """Prose rendering on top of a verified controlled flavor."""

    def __init__(self, base: Flavor, client: LLMClient,
                 style: str = "a short factual briefing",
                 model: str = "unknown", verify: bool = True,
                 max_tokens: int = 2048) -> None:
        self.base = base
        self.client = client
        self.style = style
        self.model = model
        self.verify = verify
        self.max_tokens = max_tokens

    def _render_prompt(self, base_text: str) -> str:
        return (
            "Rewrite the following statements as {style}. Preserve every "
            "statement exactly; add nothing.\n\n{body}".format(
                style=self.style, body=base_text))

    def _backtranslate_prompt(self, prose: str, base_text: str) -> str:
        return (
            "Here is the notation used, by example:\n\n{example}\n\n"
            "Translate the following prose into that notation, one statement "
            "per line, in the same order.\n\n{prose}".format(
                example=base_text, prose=prose))

    def render_theory(self, theory: HornTheory) -> GenerativeRendering:
        renamed = self.base.renaming.theory(theory)
        base_text = self.base.renderer.theory(renamed)
        prompt = self._render_prompt(base_text)
        prose = self.client.complete(prompt, system=RENDER_SYSTEM,
                                     max_tokens=self.max_tokens).strip()

        if not self.verify:
            return GenerativeRendering(
                text=prose, base_text=base_text, flavor=self.base.name,
                model=self.model, checked=False, verified=False, mismatches=(),
                render_prompt=prompt)

        bt_prompt = self._backtranslate_prompt(prose, base_text)
        back = self.client.complete(bt_prompt, system=BACKTRANSLATE_SYSTEM,
                                    max_tokens=self.max_tokens).strip()
        mismatches = self._compare(renamed, back)
        return GenerativeRendering(
            text=prose, base_text=base_text, flavor=self.base.name,
            model=self.model, checked=True, verified=not mismatches,
            mismatches=tuple(mismatches), render_prompt=prompt,
            backtranslation=back, backtranslate_prompt=bt_prompt)

    def _compare(self, expected: HornTheory, back: str) -> List[str]:
        """Parse the back-translation and compare content, ignoring order.

        Order is ignored deliberately: a prose rendering may reorder statements
        for readability, and presentation order is
        randomised anyway, so order is a manipulated variable rather than part
        of the content.
        """
        try:
            recovered = self.base.parser.theory(
                back,
                fact_ids=["bf{}".format(i) for i in range(len(back.splitlines()) + 1)],
                rule_ids=["br{}".format(i) for i in range(len(back.splitlines()) + 1)],
            )
        except (ParseError, IndexError, ValueError) as exc:
            return ["back-translation did not parse: {}".format(exc)]

        want_facts = {f.atom for f in expected.facts}
        got_facts = {f.atom for f in recovered.facts}
        want_rules = {(frozenset(r.premises), r.conclusion) for r in expected.rules}
        got_rules = {(frozenset(r.premises), r.conclusion) for r in recovered.rules}

        problems: List[str] = []
        for a in sorted(want_facts - got_facts, key=str):
            problems.append("fact {} did not survive the round trip".format(a))
        for a in sorted(got_facts - want_facts, key=str):
            problems.append("fact {} appeared that the theory does not state".format(a))
        for premises, conclusion in sorted(want_rules - got_rules, key=str):
            problems.append("rule concluding {} did not survive".format(conclusion))
        for premises, conclusion in sorted(got_rules - want_rules, key=str):
            problems.append("rule concluding {} appeared that the theory does "
                            "not state".format(conclusion))
        return problems
