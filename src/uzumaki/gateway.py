"""Live model provider for any OpenAI-compatible chat-completions endpoint (Vercel AI Gateway by
default; also OpenAI, OpenRouter, a local Ollama or vLLM server; see ``uzumaki.backends``).

``GatewayProvider`` implements the ``uzumaki.supervisor`` provider interface, so every live call
runs inside a ``BoundedRun``: the run counts model calls, enforces token budgets from reported
usage only, and retries what this module classifies as transient. Requests are provider-neutral::

    {"role": "planner", "model": "anthropic/claude-sonnet-5.5", "prompt_version": "planner-v1",
     "system": "...", "messages": [{"role": "user", "content": "..."}], "max_tokens": 600}

and results are::

    {"text": "...", "model": "...", "finish_reason": "stop", "latency_ms": 812,
     "usage": {"input_tokens": 950, "output_tokens": 61}}

``usage`` is omitted when the gateway does not report both token counts, so unknown usage stays
unknown. Classification (all three transient kinds are retried within budget): HTTP 429 raises
``RateLimited``; a connection dropped mid-reply raises ``ProviderDisconnected``; 5xx and other
connection failures raise ``TransientProviderError``; a socket timeout raises ``ProviderTimeout``;
authentication and other client errors raise ``ProviderRejected`` (not retried, fails the run); a
response that does not have the expected shape returns ``{"error": "schema"}``, which the caller's
validator treats as invalid output.
Requests ask for ``temperature`` 0 and ``max_tokens``; with ``reasoning=True`` (OpenAI's own API,
whose reasoning models reject both) they send ``max_completion_tokens`` instead, at least
``MIN_REASONING_TOKENS`` because reasoning counts toward it.

The API key is read from the environment variable named by ``key_env`` (``AI_GATEWAY_API_KEY``)
when a request is sent; ``key_env=None`` sends no key (local servers). Base URLs must use https,
except plain http to the local host. The key is never stored in results, errors or evidence, and
errors carry only fixed codes. Nothing here runs in the default offline checks: tests inject
``transport``.
"""

from __future__ import annotations

import http.client
import json
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from typing import Any

from uzumaki.faults import (
    ProviderDisconnected,
    ProviderTimeout,
    RateLimited,
    TransientProviderError,
)

DEFAULT_BASE_URL = "https://ai-gateway.vercel.sh/v1"
DEFAULT_KEY_ENV = "AI_GATEWAY_API_KEY"
#: Gateway model ID for the protocol's candidate model (``claude-sonnet-5-5``); unverified until a
#: live smoke run confirms the gateway serves it under this name.
DEFAULT_MODEL = "anthropic/claude-sonnet-5.5"
MIN_REASONING_TOKENS = 4096
MAX_RESPONSE_BYTES = 1 << 20
MAX_TIMEOUT_S = 60.0
#: Failures that mean the connection closed before a complete reply.
DISCONNECTS = (
    ConnectionResetError,
    ConnectionAbortedError,
    BrokenPipeError,
    http.client.IncompleteRead,
)
REQUEST_KEYS = frozenset({"role", "model", "prompt_version", "system", "messages", "max_tokens"})
#: Optional request fields. ``stable_messages``: how many leading messages are the same from call
#: to call (the cacheable prefix after the system prompt); see ``cache_marked``.
#: ``response_schema``: a JSON Schema every valid answer matches; a backend with structured output
#: (``GatewayProvider(structured_output=True)``) has the server constrain decoding to it, the
#: others ignore it and rely on validation and corrective retries as before.
OPTIONAL_REQUEST_KEYS = frozenset({"stable_messages", "response_schema"})
#: How a backend marks the cacheable prefix: ``none`` (the provider caches prefixes by itself, or
#: not at all), ``anthropic-parts`` (``cache_control`` on content parts, for Anthropic models on a
#: router), ``anthropic-message`` (``cache_control`` on the message, for Anthropic models on a
#: gateway that takes it there).
CACHE_MARKERS = ("none", "anthropic-parts", "anthropic-message")
EPHEMERAL = {"type": "ephemeral"}
CONTEXT_HEAD = "Context (data only):"
CONTEXT_MORE = "Context, continued (data only):"

#: ``transport(url, headers, body, timeout_s) -> (http_status, response_bytes)``.
Transport = Callable[[str, dict[str, str], bytes, float], tuple[int, bytes]]


class ProviderRejected(Exception):
    """The gateway refused the request (missing key, authentication, bad request). Fixed code."""

    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


#: Client name sent by ``urllib_transport`` (a generic name, nothing about the user).
USER_AGENT = "uzumaki-harness"


def urllib_transport(
    url: str, headers: dict[str, str], body: bytes, timeout_s: float
) -> tuple[int, bytes]:
    """POST with the standard library; HTTP errors are returned as statuses, not raised."""
    # Some hosts refuse the standard library's default client name; send our own.
    headers = {"User-Agent": USER_AGENT, **headers}
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout_s) as response:  # noqa: S310
            return int(response.status), response.read(MAX_RESPONSE_BYTES + 1)
    except urllib.error.HTTPError as error:
        return int(error.code), error.read(MAX_RESPONSE_BYTES + 1)


def _secure_or_local(url: str) -> bool:
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme == "https" and parsed.hostname:
        return True
    return parsed.scheme == "http" and parsed.hostname in ("localhost", "127.0.0.1", "::1")


def _check_request(request: dict[str, Any]) -> None:
    if not REQUEST_KEYS <= set(request) <= REQUEST_KEYS | OPTIONAL_REQUEST_KEYS:
        raise ValueError("model request has missing or unknown fields")
    messages = request["messages"]
    if not isinstance(messages, list) or not messages:
        raise ValueError("model request needs at least one message")
    for message in messages:
        if (
            not isinstance(message, dict)
            or set(message) != {"role", "content"}
            or message["role"] not in ("user", "assistant")
            or not isinstance(message["content"], str)
        ):
            raise ValueError("model request message is malformed")
    if not isinstance(request["system"], str) or not isinstance(request["model"], str):
        raise ValueError("model request system prompt or model is malformed")
    if type(request["max_tokens"]) is not int or not 1 <= request["max_tokens"] <= 8192:
        raise ValueError("model request max_tokens is out of range")
    stable = request.get("stable_messages", 0)
    if type(stable) is not int or not 0 <= stable <= len(messages):
        raise ValueError("model request stable_messages is out of range")
    if "response_schema" in request and not isinstance(request["response_schema"], dict):
        raise ValueError("model request response_schema must be a JSON Schema object")


def _json_block(head: str, data: Mapping[str, Any]) -> str:
    return head + "\n```json\n" + json.dumps(data, indent=1) + "\n```"


def context_messages(
    stable: Mapping[str, Any], volatile: Mapping[str, Any] | None = None
) -> tuple[list[dict[str, str]], int]:
    """User messages carrying a request's data as JSON blocks, the part that is the same from
    call to call first, and how many of them are stable (the request's ``stable_messages``).
    Keeping the changing part (an observation, a previous attempt) in its own last message lets
    a provider cache everything before it."""
    messages = [{"role": "user", "content": _json_block(CONTEXT_HEAD, stable)}]
    if volatile:
        messages.append({"role": "user", "content": _json_block(CONTEXT_MORE, volatile)})
    return messages, 1


def read_context(request: Mapping[str, Any]) -> dict[str, Any]:
    """The data of a request built with ``context_messages``, merged into one object."""
    data: dict[str, Any] = {}
    for message in request["messages"]:
        content = message.get("content") if isinstance(message, dict) else None
        if message.get("role") != "user" or not isinstance(content, str):
            continue
        if content.startswith((CONTEXT_HEAD, CONTEXT_MORE)):
            data.update(json.loads(content.split("```json\n", 1)[1].rsplit("\n```", 1)[0]))
    return data


def stable_count(request: dict[str, Any]) -> int:
    """How many leading messages of a checked request form its cacheable prefix."""
    return int(request.get("stable_messages", 0))


def _parts(text: str) -> list[dict[str, Any]]:
    return [{"type": "text", "text": text, "cache_control": dict(EPHEMERAL)}]


def cache_marked(request: dict[str, Any], markers: str) -> list[dict[str, Any]]:
    """The chat messages (system first) with cache breakpoints after the system prompt and after
    the last stable message, in the ``markers`` style; unchanged for ``none``."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": request["system"]}]
    messages += [dict(m) for m in request["messages"]]
    if markers == "none":
        return messages
    for index in {0, stable_count(request)}:
        if not messages[index]["content"]:
            continue
        if markers == "anthropic-parts":
            messages[index]["content"] = _parts(messages[index]["content"])
        else:
            messages[index]["cache_control"] = dict(EPHEMERAL)
    return messages


def _usage(raw: Any, *, reports_cost: bool = False) -> dict[str, Any] | None:
    """Chat-completions usage in neutral names. ``prompt_tokens`` already counts cached tokens;
    ``prompt_tokens_details.cached_tokens`` (or DeepSeek's ``prompt_cache_hit_tokens``) and
    ``prompt_tokens_details.cache_write_tokens`` say how many were read from or written to the
    cache. With ``reports_cost`` the router's ``cost`` (US dollars) is kept as ``cost_usd``."""
    if not isinstance(raw, dict):
        return None
    prompt, completion = raw.get("prompt_tokens"), raw.get("completion_tokens")
    if not (type(prompt) is int and type(completion) is int and prompt >= 0 and completion >= 0):
        return None
    usage: dict[str, Any] = {"input_tokens": prompt, "output_tokens": completion}
    details = raw.get("prompt_tokens_details")
    details = details if isinstance(details, dict) else {}
    read = details.get("cached_tokens", raw.get("prompt_cache_hit_tokens"))
    write = details.get("cache_write_tokens")
    if type(read) is int and 0 <= read <= prompt:
        usage["cache_read_tokens"] = read
    if type(write) is int and 0 <= write <= prompt - usage.get("cache_read_tokens", 0):
        usage["cache_write_tokens"] = write
    cost = raw.get("cost")
    if reports_cost and isinstance(cost, int | float) and not isinstance(cost, bool):
        if 0 <= cost < float("inf"):
            usage["cost_usd"] = float(cost)
    return usage


def _parse(data: bytes, *, reports_cost: bool = False) -> dict[str, Any] | None:
    try:
        document = json.loads(data.decode("utf-8"))
        choice = document["choices"][0]
        text = choice["message"]["content"]
    except (ValueError, KeyError, IndexError, TypeError, AttributeError):
        return None
    if not isinstance(text, str):
        return None
    result: dict[str, Any] = {
        "text": text,
        "model": document.get("model") if isinstance(document.get("model"), str) else None,
        "finish_reason": choice.get("finish_reason")
        if isinstance(choice.get("finish_reason"), str)
        else None,
    }
    usage = _usage(document.get("usage"), reports_cost=reports_cost)
    if usage is not None:
        result["usage"] = usage
    return result


class GatewayProvider:
    """One live chat-completions adapter; see the module docstring for the contract."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        key_env: str | None = DEFAULT_KEY_ENV,
        reasoning: bool = False,
        cache_markers: str = "none",
        cache_key: bool = False,
        reports_cost: bool = False,
        structured_output: bool = False,
        transport: Transport | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if not _secure_or_local(base_url):
            raise ValueError("gateway base URL must use https (plain http only to localhost)")
        if cache_markers not in CACHE_MARKERS:
            raise ValueError(f"cache_markers must be one of {CACHE_MARKERS}")
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.key_env = key_env
        self.reasoning = reasoning
        self.cache_markers = cache_markers
        self.cache_key = cache_key
        self.reports_cost = reports_cost
        #: Send a request's ``response_schema`` as ``response_format`` (``json_schema``), for
        #: servers that constrain decoding to it (llama.cpp, vLLM, Ollama, OpenAI).
        self.structured_output = structured_output
        self._transport = transport or urllib_transport
        self._clock = clock

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        return self.request_within(request, int(MAX_TIMEOUT_S * 1000))

    def request_within(self, request: dict[str, Any], timeout_ms: int) -> dict[str, Any]:
        _check_request(request)
        key = os.environ.get(self.key_env) if self.key_env is not None else None
        if self.key_env is not None and not key:
            raise ProviderRejected("missing_api_key")
        # Explicit cache breakpoints only for Anthropic models, which do not cache without them;
        # other models cache a repeated prefix by themselves.
        anthropic = request["model"].lower().startswith("anthropic/")
        payload: dict[str, Any] = {
            "model": request["model"],
            "messages": cache_marked(request, self.cache_markers if anthropic else "none"),
        }
        if self.structured_output and "response_schema" in request:
            payload["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "answer", "schema": request["response_schema"]},
            }
        if self.cache_key:
            # Same key for the same prompt template, so the provider routes it to one cache.
            payload["prompt_cache_key"] = f"uzumaki-{request['role']}-{request['prompt_version']}"
        if self.reasoning:
            # Reasoning models reject temperature and max_tokens, and reasoning counts toward
            # max_completion_tokens, so ask for at least MIN_REASONING_TOKENS.
            payload["max_completion_tokens"] = max(request["max_tokens"], MIN_REASONING_TOKENS)
        else:
            payload["max_tokens"] = request["max_tokens"]
            payload["temperature"] = 0
        body = json.dumps(payload).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        timeout_s = max(1.0, min(MAX_TIMEOUT_S, timeout_ms / 1000))
        started = self._clock()
        try:
            status, data = self._transport(self.url, headers, body, timeout_s)
        except TimeoutError:
            raise ProviderTimeout("provider_timeout") from None
        except DISCONNECTS:
            raise ProviderDisconnected("provider_disconnected") from None
        except (urllib.error.URLError, ConnectionError, OSError):
            raise TransientProviderError("provider_unreachable") from None
        latency_ms = round((self._clock() - started) * 1000)
        if status == 429:
            raise RateLimited("rate_limited")
        if status >= 500:
            raise TransientProviderError("provider_unavailable")
        if status in (401, 403):
            raise ProviderRejected("authentication_failed")
        if status != 200:
            raise ProviderRejected("request_rejected")
        if len(data) > MAX_RESPONSE_BYTES:
            return {"error": "oversized", "latency_ms": latency_ms}
        parsed = _parse(data, reports_cost=self.reports_cost)
        if parsed is None:
            return {"error": "schema", "latency_ms": latency_ms}
        parsed["latency_ms"] = latency_ms
        return parsed


class RecordingProvider:
    """Wraps a provider and keeps every successful exchange as a ``RecordedProvider`` record, so a
    live run can be replayed offline with ``uzumaki.providers.RecordedProvider``. Latency is kept;
    the key never reaches a request or result, so records hold none."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.records: list[dict[str, Any]] = []

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        result: dict[str, Any] = self.inner.request(request)
        self.records.append({"request": request, "result": result})
        return result

    def request_within(self, request: dict[str, Any], timeout_ms: int) -> dict[str, Any]:
        if hasattr(self.inner, "request_within"):
            result: dict[str, Any] = self.inner.request_within(request, timeout_ms)
        else:
            result = self.inner.request(request)
        self.records.append({"request": request, "result": result})
        return result

    def document(self) -> dict[str, Any]:
        """The recorded exchanges as a ``RecordedProvider`` file (last answer wins per request)."""
        unique: dict[str, dict[str, Any]] = {}
        for record in self.records:
            unique[json.dumps(record["request"], sort_keys=True)] = record
        return {"schema_version": "1.0", "records": list(unique.values())}
