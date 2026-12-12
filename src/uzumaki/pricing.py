"""What model calls cost: an overridable price table and a meter with a spending cap.

Providers report usage in neutral names (``uzumaki.gateway``)::

    {"input_tokens": 5200, "output_tokens": 310,
     "cache_read_tokens": 4800, "cache_write_tokens": 0}

``input_tokens`` counts every prompt token the model processed, cached or not; the two cache
counts say how many of them were read from or written to the provider's prompt cache (absent:
not reported). A provider that reports its own charge adds ``cost_usd``.

``Price`` holds one model's rates in US dollars per million tokens, so a price in micro-dollars
per token is the same number: a call costs ``uncached * input + cache_read * cache_read_rate +
cache_write * cache_write_rate + output * output`` micro-dollars, rounded up. ``DEFAULT_PRICES``
are list prices checked on ``PRICES_AS_OF``; prices change, so ``load_prices`` merges a JSON file
over them (``--prices FILE`` or ``UZUMAKI_PRICES``)::

    {"format": "uzumaki.prices/1",
     "prices": {"claude-opus-5-5": {"input": 4, "output": 20, "cache_read": 0.2,
                                     "cache_write": 5}}}

A model is looked up by its exact ID first, then by a normalized key (lower case, the part after
the last ``/``, dots as dashes), so ``anthropic/claude-sonnet-5.5`` on a gateway finds
``claude-sonnet-5-5``.

``CostMeter`` wraps any provider. It prices each call from the usage the provider reported (or
takes the provider's own ``cost_usd``), adds ``cost_micro_usd`` and ``cost_source`` to the
result's usage, so ``uzumaki.budgets`` can enforce a per-run cost limit too, and keeps the total.
With ``limit_micro_usd`` set it refuses the next call once the total reaches the limit, or once a
call's cost could not be known, by raising ``uzumaki.faults.CostLimitReached``; a bounded run
stops on it as ``budget_exhausted`` (detail ``cost`` or ``cost_unknown``), the same way it stops
on its other budgets. A call already sent is never cut off, so the total can pass the limit by at
most one call.

Billing kinds: ``metered`` backends charge per token (priced from the table); ``local`` ones are
free (cost 0); ``subscription`` ones run on a plan with no per-call charge, so their cost stays
unknown and a dollar cap cannot apply.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uzumaki.faults import CostLimitReached

PRICES_FORMAT = "uzumaki.prices/1"
#: When ``DEFAULT_PRICES`` were last checked against the providers' published price lists.
PRICES_AS_OF = "2026-12-12"
BILLING_KINDS = ("metered", "local", "subscription")
#: Default spending cap for one live command, in US dollars (``--max-cost-usd``).
DEFAULT_MAX_COST_USD = 5.0
_MAX_PRICE = 10_000.0
_MAX_MODEL = 128


@dataclass(frozen=True)
class Price:
    """One model's rates in US dollars per million tokens. A cache rate left ``None`` is the
    plain input rate (a provider that does not discount or surcharge cached tokens)."""

    input: float
    output: float
    cache_read: float | None = None
    cache_write: float | None = None

    def __post_init__(self) -> None:
        for name in ("input", "output", "cache_read", "cache_write"):
            value = getattr(self, name)
            if value is None and name in ("cache_read", "cache_write"):
                continue
            if (
                type(value) not in (int, float)
                or not math.isfinite(value)
                or not 0 <= value <= _MAX_PRICE
            ):
                raise ValueError(f"price {name} must be a number from 0 to {_MAX_PRICE:g}")

    def cost_micro_usd(self, tokens: TokenCounts) -> int:
        """The cost of one call in micro-dollars, rounded up."""
        read = self.input if self.cache_read is None else self.cache_read
        write = self.input if self.cache_write is None else self.cache_write
        total = (
            tokens.uncached_input * self.input
            + tokens.cache_read * read
            + tokens.cache_write * write
            + tokens.output * self.output
        )
        return math.ceil(total - 1e-9)

    def document(self) -> dict[str, float | None]:
        return {
            "input": self.input,
            "output": self.output,
            "cache_read": self.cache_read,
            "cache_write": self.cache_write,
        }


#: List prices in USD per million tokens, standard tier, 5-minute (or shortest) cache writes,
#: checked on ``PRICES_AS_OF``: Anthropic's pricing page and OpenAI's pricing page. Override or
#: extend them with a prices file; a model that is not here has no price (its cost is unknown).
DEFAULT_PRICES: dict[str, Price] = {
    # Anthropic (cache hits 0.025x/0.05x/0.1x of input depending on the model; writes 1.25x).
    "claude-fable-5-2": Price(8, 40, 0.20, 10),
    "claude-fable-5-1": Price(10, 50, 0.25, 12.5),
    "claude-fable-5": Price(10, 50, 1, 12.5),
    "claude-opus-5-5": Price(4, 20, 0.20, 5),
    "claude-opus-5": Price(5, 25, 0.50, 6.25),
    "claude-opus-4-8": Price(5, 25, 0.50, 6.25),
    "claude-opus-4-7": Price(5, 25, 0.50, 6.25),
    "claude-opus-4-6": Price(5, 25, 0.50, 6.25),
    "claude-sonnet-5-5": Price(2, 10, 0.10, 2.5),
    "claude-sonnet-5": Price(2, 10, 0.20, 2.5),
    "claude-sonnet-4-6": Price(3, 15, 0.30, 3.75),
    # Up to 100,000 prompt tokens; longer prompts cost more (add an override if you send them).
    "claude-haiku-5-5": Price(0.10, 0.50, 0.01, 0.125),
    "claude-haiku-4-5": Price(1, 5, 0.10, 1.25),
    # OpenAI (cached input and 30-minute cache writes).
    "gpt-6-3-astra": Price(8, 40, 0.40, 10),
    "gpt-6-2-sol": Price(2, 10, 0.10, 2.5),
    "gpt-6-1-terra": Price(1, 5, 0.05, 1.25),
    "gpt-6-luna": Price(0.10, 0.50, 0.01, 0.125),
}


def model_key(model: str) -> str:
    """The normalized lookup key of a model ID (``anthropic/claude-sonnet-5.5`` ->
    ``claude-sonnet-5-5``)."""
    return model.strip().lower().rsplit("/", 1)[-1].replace(".", "-")


class PriceTable:
    """Prices by model ID; see the module docstring for lookup and overrides."""

    def __init__(self, prices: Mapping[str, Price] | None = None) -> None:
        self._exact: dict[str, Price] = {}
        self._normal: dict[str, Price] = {}
        for model, price in (DEFAULT_PRICES if prices is None else prices).items():
            self.set(model, price)

    def set(self, model: str, price: Price) -> None:
        self._exact[model] = price
        self._normal[model_key(model)] = price

    def get(self, model: str) -> Price | None:
        return self._exact.get(model) or self._normal.get(model_key(model))

    def models(self) -> list[str]:
        return sorted(self._exact)


def _price(entry: Any, model: str) -> Price:
    if not isinstance(entry, dict) or not {"input", "output"} <= set(entry):
        raise ValueError(f"price for {model!r} needs 'input' and 'output' (USD per 1M tokens)")
    unknown = set(entry) - {"input", "output", "cache_read", "cache_write"}
    if unknown:
        raise ValueError(f"price for {model!r} has unknown fields {sorted(unknown)}")
    return Price(entry["input"], entry["output"], entry.get("cache_read"), entry.get("cache_write"))


def load_prices(path: str | Path | None = None) -> PriceTable:
    """``DEFAULT_PRICES`` with the file at ``path`` (or ``UZUMAKI_PRICES``) merged over them."""
    table = PriceTable()
    chosen = path if path is not None else os.environ.get("UZUMAKI_PRICES") or None
    if chosen is None:
        return table
    try:
        data = json.loads(Path(chosen).read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise ValueError(f"prices file not found: {chosen}") from None
    except (OSError, UnicodeDecodeError, ValueError):
        raise ValueError(f"prices file is not readable JSON: {chosen}") from None
    if (
        not isinstance(data, dict)
        or data.get("format") != PRICES_FORMAT
        or not isinstance(data.get("prices"), dict)
    ):
        raise ValueError(f"prices file needs format {PRICES_FORMAT!r} and a 'prices' object")
    for model, entry in data["prices"].items():
        if not isinstance(model, str) or not 0 < len(model) <= _MAX_MODEL:
            raise ValueError("prices file has an invalid model ID")
        table.set(model, _price(entry, model))
    return table


# ------------------------------------------------------------------------------ usage
@dataclass(frozen=True)
class TokenCounts:
    """One call's tokens. ``uncached_input`` excludes the cache reads and writes."""

    input: int
    output: int
    cache_read: int
    cache_write: int
    cache_reported: bool

    @property
    def uncached_input(self) -> int:
        return max(0, self.input - self.cache_read - self.cache_write)


def _count(value: Any) -> int | None:
    return value if type(value) is int and value >= 0 else None


def token_counts(result: Any) -> TokenCounts | None:
    """The neutral usage of a provider result, or ``None`` when input or output is unknown.
    Cache counts that were not reported are taken as zero and flagged."""
    usage = result.get("usage") if isinstance(result, dict) else None
    if not isinstance(usage, dict):
        return None
    prompt, completion = _count(usage.get("input_tokens")), _count(usage.get("output_tokens"))
    if prompt is None or completion is None:
        return None
    read, write = _count(usage.get("cache_read_tokens")), _count(usage.get("cache_write_tokens"))
    return TokenCounts(
        prompt,
        completion,
        read or 0,
        write or 0,
        cache_reported=read is not None or write is not None,
    )


def reported_cost_usd(result: Any) -> float | None:
    """The provider's own charge for the call, when it reported one."""
    usage = result.get("usage") if isinstance(result, dict) else None
    value = usage.get("cost_usd") if isinstance(usage, dict) else None
    if isinstance(value, int | float) and not isinstance(value, bool):
        if math.isfinite(value) and value >= 0:
            return float(value)
    return None


# ------------------------------------------------------------------------------ meter
class CostMeter:
    """Wraps a provider, prices each call and enforces an optional spending cap (see the module
    docstring). ``billing`` is one of ``BILLING_KINDS``."""

    def __init__(
        self,
        inner: Any,
        prices: PriceTable | None = None,
        *,
        billing: str = "metered",
        limit_micro_usd: int | None = None,
    ) -> None:
        if billing not in BILLING_KINDS:
            raise ValueError(f"billing must be one of {BILLING_KINDS}")
        if limit_micro_usd is not None and (
            type(limit_micro_usd) is not int or limit_micro_usd < 0
        ):
            raise ValueError("cost limit must be a non-negative integer of micro-dollars")
        self.inner = inner
        self.prices = prices or PriceTable()
        self.billing = billing
        self.limit_micro_usd = limit_micro_usd
        self.spent_micro_usd = 0
        self.calls = 0
        self.unknown_cost_calls = 0
        self.input_tokens = 0
        self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self.output_tokens = 0
        #: Why the cap refused a call (``cost`` or ``cost_unknown``), once it has.
        self.stopped: str | None = None

    def request(self, request: dict[str, Any]) -> Any:
        return self._metered(request, lambda: self.inner.request(request))

    def request_within(self, request: dict[str, Any], timeout_ms: int) -> Any:
        if hasattr(self.inner, "request_within"):
            return self._metered(request, lambda: self.inner.request_within(request, timeout_ms))
        return self.request(request)

    def price_for(self, model: str) -> Price | None:
        if self.billing == "local":
            return Price(0, 0, 0, 0)
        if self.billing == "subscription":
            return None
        return self.prices.get(model)

    def _check(self) -> None:
        if self.limit_micro_usd is None:
            return
        if self.unknown_cost_calls:
            self.stopped = "cost_unknown"
        elif self.spent_micro_usd >= self.limit_micro_usd:
            self.stopped = "cost"
        if self.stopped is not None:
            raise CostLimitReached(self.stopped)

    def _metered(self, request: dict[str, Any], call: Callable[[], Any]) -> Any:
        self._check()
        result = call()
        self.calls += 1
        model = request.get("model") if isinstance(request, dict) else None
        return self._account(model if isinstance(model, str) else "", result)

    def _account(self, model: str, result: Any) -> Any:
        """Counts the call and returns the result with its cost added to a copy of its usage
        (the inner provider's own result, which a recording may keep, is left as it was)."""
        tokens = token_counts(result)
        if tokens is not None:
            self.input_tokens += tokens.input
            self.cache_read_tokens += tokens.cache_read
            self.cache_write_tokens += tokens.cache_write
            self.output_tokens += tokens.output
        reported = reported_cost_usd(result)
        price = self.price_for(model)
        cost: int | None
        if reported is not None:
            cost, source = math.ceil(reported * 1_000_000 - 1e-9), "reported"
        elif tokens is not None and price is not None:
            cost = price.cost_micro_usd(tokens)
            source = "free" if self.billing == "local" else "price_table"
        else:
            cost, source = None, None
        if cost is None:
            self.unknown_cost_calls += 1
            return result
        self.spent_micro_usd += cost
        usage = result.get("usage") if isinstance(result, dict) else None
        if not isinstance(usage, dict):
            return result
        return {**result, "usage": {**usage, "cost_micro_usd": cost, "cost_source": source}}

    def summary(self) -> dict[str, Any]:
        """Totals for a report: tokens, dollars and the cap."""
        return {
            "calls": self.calls,
            "input_tokens": self.input_tokens,
            "cache_read_tokens": self.cache_read_tokens,
            "cache_write_tokens": self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.spent_micro_usd / 1_000_000, 6),
            "unknown_cost_calls": self.unknown_cost_calls,
            "billing": self.billing,
            "limit_usd": None
            if self.limit_micro_usd is None
            else round(self.limit_micro_usd / 1_000_000, 6),
            "stopped": self.stopped,
        }

    def describe(self) -> str:
        """One line for the console."""
        s = self.summary()
        cached = s["cache_read_tokens"]
        share = f" ({cached:,} of {s['input_tokens']:,} input tokens from cache)"
        if s["billing"] == "subscription":
            money = "no per-call charge (subscription)"
        elif s["unknown_cost_calls"]:
            money = f"at least ${s['cost_usd']:.4f} ({s['unknown_cost_calls']} calls unpriced)"
        else:
            money = f"${s['cost_usd']:.4f}"
        limit = "" if s["limit_usd"] is None else f", limit ${s['limit_usd']:g}"
        stop = "; stopped at the cost limit" if s["stopped"] else ""
        return f"model calls: {s['calls']}, cost {money}{limit}{share}{stop}"
