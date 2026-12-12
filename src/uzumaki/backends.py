"""Model backends: one registry, so the planner and generator run on any supported model.

The harness only depends on the provider interface (``request(dict) -> dict``, optionally
``request_within``) and provider-neutral requests (see ``uzumaki.gateway``). Which model answers
is configuration:

- ``--provider NAME`` (or ``UZUMAKI_PROVIDER``) picks a backend from ``BACKENDS``;
- ``--model ID`` (or ``UZUMAKI_MODEL``) overrides its default model;
- ``--base-url URL`` / ``--api-key-env VAR`` (or ``UZUMAKI_BASE_URL`` / ``UZUMAKI_API_KEY_ENV``)
  point a backend at another endpoint, for example any OpenAI-compatible server with
  ``--provider openai-compatible``.

Backend kinds: ``openai`` (OpenAI-compatible chat completions: ``GatewayProvider``), ``anthropic``
(the Messages API: ``AnthropicProvider``), ``codex`` (the Codex CLI with its own sign-in:
``CodexProvider``) and ``acp`` (Claude Code with its Claude sign-in, over the Agent Client Protocol:
``ClaudeAcpProvider``). Adding a backend is one ``BACKENDS`` entry, or a new kind with an adapter
that implements the same interface. ``--record`` keeps exchanges and ``--replay`` answers from them
with no model at all. Every model call, live or replayed, is also logged as a ``model_provenance``
record (``uzumaki.provenance``) in ``<out>/model-provenance.json``, with its cached and uncached
tokens and its dollar cost. Keys are read from the environment only, never from flags.

Cost and caching (``uzumaki.pricing``): every call is priced from the usage it reported and an
overridable price table (``--prices FILE`` or ``UZUMAKI_PRICES``), and a live command stops
cleanly once it has spent ``--max-cost-usd`` (``UZUMAKI_MAX_COST_USD``, default
``DEFAULT_MAX_COST_USD``; ``none`` turns the cap off). A model with no price can only run under
the default cap, which then cannot apply (a warning says so); naming a cap for it is an error.
Subscription backends have no per-call charge, so no dollar cap applies to them. Requests put
their stable parts first (system prompt, then ``stable_messages``); ``--prompt-cache off``
(``UZUMAKI_PROMPT_CACHE``) stops sending explicit cache breakpoints.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uzumaki.anthropic_api import ANTHROPIC_DEFAULT_MODEL, AnthropicProvider
from uzumaki.claude_acp import ACP_DEFAULT_MODEL, ClaudeAcpProvider
from uzumaki.codex import CODEX_DEFAULT_MODEL, CodexProvider
from uzumaki.gateway import (
    CACHE_MARKERS,
    DEFAULT_BASE_URL,
    DEFAULT_KEY_ENV,
    DEFAULT_MODEL,
    GatewayProvider,
    RecordingProvider,
)
from uzumaki.pricing import (
    BILLING_KINDS,
    DEFAULT_MAX_COST_USD,
    CostMeter,
    PriceTable,
    load_prices,
)
from uzumaki.provenance import ProvenanceLog
from uzumaki.providers import RecordedProvider

KINDS = ("openai", "anthropic", "codex", "acp")


@dataclass(frozen=True)
class Backend:
    """A named model backend. ``key_env`` None means no key (local servers or a CLI sign-in)."""

    name: str
    kind: str
    base_url: str | None
    key_env: str | None
    default_model: str | None
    about: str
    #: OpenAI-style reasoning models: no temperature, ``max_completion_tokens``.
    reasoning: bool = False
    #: ``metered`` (priced per token), ``local`` (free) or ``subscription`` (no per-call charge).
    billing: str = "metered"
    #: How explicit cache breakpoints are sent (``uzumaki.gateway.CACHE_MARKERS``); the
    #: ``anthropic`` kind always sends its own.
    cache_markers: str = "none"
    #: Send a ``prompt_cache_key`` per prompt template (OpenAI's own API).
    cache_key: bool = False
    #: The endpoint reports each call's charge in US dollars as ``usage.cost``.
    reports_cost: bool = False

    def __post_init__(self) -> None:
        if self.billing not in BILLING_KINDS or self.cache_markers not in CACHE_MARKERS:
            raise ValueError(f"backend {self.name!r} has an unknown billing or cache setting")


BACKENDS: dict[str, Backend] = {
    b.name: b
    for b in (
        Backend(
            "vercel",
            "openai",
            DEFAULT_BASE_URL,
            DEFAULT_KEY_ENV,
            DEFAULT_MODEL,
            "Vercel AI Gateway (many vendors' models behind one key)",
            cache_markers="anthropic-message",
        ),
        Backend(
            "anthropic",
            "anthropic",
            "https://api.anthropic.com",
            "ANTHROPIC_API_KEY",
            ANTHROPIC_DEFAULT_MODEL,
            "Anthropic Messages API (Claude)",
        ),
        Backend(
            "openai",
            "openai",
            "https://api.openai.com/v1",
            "OPENAI_API_KEY",
            None,
            "OpenAI API",
            reasoning=True,
            cache_key=True,
        ),
        Backend(
            "openrouter",
            "openai",
            "https://openrouter.ai/api/v1",
            "OPENROUTER_API_KEY",
            None,
            "OpenRouter (many vendors' models behind one key)",
            cache_markers="anthropic-parts",
            reports_cost=True,
        ),
        Backend(
            "ollama",
            "openai",
            "http://localhost:11434/v1",
            None,
            None,
            "a local Ollama server (no key)",
            billing="local",
        ),
        Backend(
            "openai-compatible",
            "openai",
            None,
            None,
            None,
            "any OpenAI-compatible endpoint: needs --base-url, optional --api-key-env",
        ),
        Backend(
            "codex",
            "codex",
            None,
            None,
            CODEX_DEFAULT_MODEL,
            "the Codex CLI with its ChatGPT sign-in (codex login)",
            billing="subscription",
        ),
        Backend(
            "claude",
            "acp",
            None,
            None,
            ACP_DEFAULT_MODEL,
            "Claude Code with its Claude sign-in (claude login), via claude-code-acp",
            billing="subscription",
        ),
    )
}
#: Older names kept working.
ALIASES = {"gateway": "vercel"}
DEFAULT_BACKEND = "vercel"


class BackendError(ValueError):
    """The requested backend cannot be used as configured. The message says what is missing."""


def resolve(name: str) -> Backend:
    backend = BACKENDS.get(ALIASES.get(name, name))
    if backend is None:
        raise BackendError(f"unknown provider {name!r}; known: {', '.join(sorted(BACKENDS))}")
    return backend


def build_provider(
    name: str,
    *,
    model: str | None = None,
    base_url: str | None = None,
    api_key_env: str | None = None,
    prompt_cache: bool = True,
) -> tuple[Any, str]:
    """A live provider and the model ID to request from it. ``prompt_cache=False`` sends no
    explicit cache breakpoints."""
    backend = resolve(name)
    chosen = model or backend.default_model
    if not chosen:
        raise BackendError(f"provider {backend.name!r} needs --model (or UZUMAKI_MODEL)")
    url = base_url or backend.base_url
    key_env = api_key_env or backend.key_env
    if key_env is not None and not os.environ.get(key_env):
        raise BackendError(f"provider {backend.name!r} needs {key_env} in the environment")
    if backend.kind == "codex":
        return CodexProvider(), chosen
    if backend.kind == "acp":
        return ClaudeAcpProvider(), chosen
    if url is None:
        raise BackendError(f"provider {backend.name!r} needs --base-url (or UZUMAKI_BASE_URL)")
    if backend.kind == "anthropic":
        assert key_env is not None
        return AnthropicProvider(base_url=url, key_env=key_env, prompt_cache=prompt_cache), chosen
    gateway = GatewayProvider(
        base_url=url,
        key_env=key_env,
        reasoning=backend.reasoning,
        cache_markers=backend.cache_markers if prompt_cache else "none",
        cache_key=backend.cache_key and prompt_cache,
        reports_cost=backend.reports_cost,
    )
    return gateway, chosen


# ---------------------------------------------------------------------- command lines
def add_model_options(parser: argparse.ArgumentParser) -> None:
    """``--provider``, ``--model``, ``--base-url``, ``--api-key-env`` and ``--record``/``--replay``,
    shared by every command that calls a model."""
    names = ", ".join(f"{b.name} ({b.about})" for b in BACKENDS.values())
    parser.add_argument(
        "--provider",
        default=os.environ.get("UZUMAKI_PROVIDER", DEFAULT_BACKEND),
        help=f"model backend: {names}",
    )
    parser.add_argument("--model", default=os.environ.get("UZUMAKI_MODEL") or None)
    parser.add_argument("--base-url", default=os.environ.get("UZUMAKI_BASE_URL") or None)
    parser.add_argument(
        "--api-key-env",
        default=os.environ.get("UZUMAKI_API_KEY_ENV") or None,
        help="name of the environment variable holding the key (never the key itself)",
    )
    parser.add_argument(
        "--max-cost-usd",
        default=os.environ.get("UZUMAKI_MAX_COST_USD") or None,
        help=f"stop the run once model calls have cost this many US dollars (default"
        f" {DEFAULT_MAX_COST_USD:g} for live runs; 'none' for no cap)",
    )
    parser.add_argument(
        "--prices",
        type=Path,
        default=os.environ.get("UZUMAKI_PRICES") or None,
        help="JSON file of model prices merged over the built-in table (uzumaki.pricing)",
    )
    parser.add_argument(
        "--prompt-cache",
        choices=("on", "off"),
        default=os.environ.get("UZUMAKI_PROMPT_CACHE", "on"),
        help="send explicit prompt-cache breakpoints where the provider needs them",
    )
    exchanges = parser.add_mutually_exclusive_group()
    exchanges.add_argument("--record", type=Path, help="keep model exchanges in this file")
    exchanges.add_argument("--replay", type=Path, help="answer from recorded model exchanges")


def _cost_limit(value: str | None) -> tuple[int | None, bool]:
    """The cap in micro-dollars (``None``: no cap) and whether it was asked for explicitly."""
    if value is None:
        return round(DEFAULT_MAX_COST_USD * 1_000_000), False
    if value.strip().lower() in ("none", "off"):
        return None, True
    try:
        dollars = float(value)
    except ValueError:
        raise BackendError(f"--max-cost-usd must be a number or 'none': {value!r}") from None
    if not 0 <= dollars < 1e6:
        raise BackendError("--max-cost-usd must be from 0 to 1000000")
    return round(dollars * 1_000_000), True


def _meter(options: argparse.Namespace, inner: Any, *, live: bool) -> CostMeter:
    """Prices calls for this backend; on a live run, with the spending cap the options ask for."""
    prices: PriceTable = load_prices(getattr(options, "prices", None))
    try:
        billing = resolve(options.provider).billing
    except BackendError:
        billing = "metered"
    meter = CostMeter(inner, prices, billing=billing)
    if not live:
        return meter  # replays spend nothing
    limit, explicit = _cost_limit(getattr(options, "max_cost_usd", None))
    if limit is None or billing == "local":
        return meter
    if billing == "subscription":
        if explicit:
            print(
                f"note: {options.provider} has no per-call charge; --max-cost-usd does not apply",
                file=sys.stderr,
            )
        return meter
    if meter.price_for(options.model) is None:
        if explicit:
            raise BackendError(
                f"no price for model {options.model!r}, so a cost cap cannot be enforced; add it"
                " with --prices FILE (see uzumaki.pricing) or pass --max-cost-usd none"
            )
        print(
            f"warning: no price for model {options.model!r}; its cost is not limited"
            " (add a price with --prices FILE, see uzumaki.pricing)",
            file=sys.stderr,
        )
        return meter
    meter.limit_micro_usd = limit
    return meter


def model_provider(options: argparse.Namespace) -> Any:
    """The provider the options ask for, or ``None`` after printing why it is unavailable.
    Sets ``options.model`` to the model actually requested. The provider is a ``ProvenanceLog``
    around a ``CostMeter`` (``meter_of``)."""
    if options.replay is not None:
        if options.model is None:
            try:
                options.model = resolve(options.provider).default_model
            except BackendError:
                options.model = None
        if options.model is None:
            print("--replay needs the --model the exchanges were recorded with", file=sys.stderr)
            return None
        try:
            recorded = RecordedProvider.from_path(options.replay)
            meter = _meter(options, recorded, live=False)
        except ValueError as error:
            print(error, file=sys.stderr)
            return None
        return ProvenanceLog(meter, options.provider, replay_mode="recorded")
    try:
        provider, options.model = build_provider(
            options.provider,
            model=options.model,
            base_url=options.base_url,
            api_key_env=options.api_key_env,
            prompt_cache=getattr(options, "prompt_cache", "on") != "off",
        )
        if options.record is not None:
            provider = RecordingProvider(provider)
        meter = _meter(options, provider, live=True)
    except (BackendError, ValueError) as error:
        print(error, file=sys.stderr)
        return None
    return ProvenanceLog(meter, options.provider)


def meter_of(provider: Any) -> CostMeter | None:
    """The ``CostMeter`` inside a provider built by ``model_provider``."""
    while provider is not None and not isinstance(provider, CostMeter):
        provider = getattr(provider, "inner", None)
    return provider


def cost_limit_reached(provider: Any) -> bool:
    """Whether the spending cap has refused a call, so a command should stop starting work."""
    meter = meter_of(provider)
    return meter is not None and meter.stopped is not None


def report_cost(provider: Any) -> None:
    """Print the run's model cost and cache use on one line (stderr)."""
    meter = meter_of(provider)
    if meter is not None:
        print(meter.describe(), file=sys.stderr)


def save_exchanges(options: argparse.Namespace, provider: Any) -> None:
    """Write ``--record`` exchanges and ``<out>/model-provenance.json`` (when ``--out`` exists)."""
    log = provider if isinstance(provider, ProvenanceLog) else None
    inner = log.inner if log is not None else provider
    while inner is not None and not isinstance(inner, RecordingProvider):
        inner = getattr(inner, "inner", None)
    if isinstance(inner, RecordingProvider) and options.record is not None:
        options.record.write_text(json.dumps(inner.document(), indent=1) + "\n")
    out = getattr(options, "out", None)
    if log is not None and isinstance(out, Path) and out.is_dir():
        document = log.document()
        meter = meter_of(log)
        if meter is not None:
            document["cost_limit"] = meter.summary()
        (out / "model-provenance.json").write_text(json.dumps(document, indent=1) + "\n")
