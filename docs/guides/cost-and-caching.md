# Cost and prompt caching

Every model call the harness makes is priced, cached tokens are counted apart from uncached ones, and a live command stops cleanly once it has spent its cap. This page explains how, and what to change when prices or providers change.

## The spending cap

Every command that calls a model (`python -m uzumaki.sim --planner model`, `python -m uzumaki.skillgen`, `python -m uzumaki.sim.demo`, `python -m uzumaki.memgrid --planner model`) runs under a cap of **5 US dollars** by default.

```
python -m uzumaki.sim.demo --provider anthropic --max-cost-usd 1.50
UZUMAKI_MAX_COST_USD=20 python -m uzumaki.skillgen --embodiment tidybot --provider openrouter --model anthropic/claude-sonnet-5.5
python -m uzumaki.sim --planner model --max-cost-usd none   # no cap
```

When the run has spent the cap, the next model call is refused before it is sent. The bounded run stops as `budget_exhausted` with detail `cost`, exactly as it stops on its other budgets (model calls, retries, wall time), and the command stops starting new cases, prints what was spent and writes its evidence. A call that was already sent is never cut off, so the total can pass the cap by at most one call.

If a call's cost cannot be known (the provider did not report usage), staying under the cap can no longer be shown, so the next call is refused with detail `cost_unknown`.

What the cap does depends on how the backend bills:

| Billing | Backends | Cap |
|---|---|---|
| Per token | `anthropic`, `vercel`, `openai`, `openrouter`, `openai-compatible` | enforced, if the model has a price |
| Free (local) | `ollama` | every call costs $0 |
| Subscription | `codex`, `claude` | no per-call charge, so no dollar cap; the other budgets still apply |

A per-token model with no price in the list cannot be capped. With the default cap the command warns and runs without one; if you named a cap yourself, it refuses to start until you add a price (below) or pass `--max-cost-usd none`.

## The price list

`uzumaki.pricing.DEFAULT_PRICES` holds list prices in US dollars per million tokens: input, output, cache reads and cache writes (the 5-minute or shortest cache). They were checked against the providers' published price pages on the date in `PRICES_AS_OF`. A model is found by its exact ID, or by a normalized one (lower case, the part after the last `/`, dots as dashes), so `anthropic/claude-sonnet-5.5` on a gateway uses the `claude-sonnet-5-5` price.

Prices change. Override or extend them with a JSON file, given as `--prices FILE` or `UZUMAKI_PRICES`:

```json
{
  "format": "uzumaki.prices/1",
  "prices": {
    "claude-opus-5-5": {"input": 4, "output": 20, "cache_read": 0.2, "cache_write": 5},
    "my-hosted-model": {"input": 0.6, "output": 2.4}
  }
}
```

`input` and `output` are required; a cache rate you leave out is charged at the input rate. Entries in the file replace the built-in ones for the same model. Prices that depend on the prompt length (a long-context tier) or on options the harness does not send (batch, fast mode, a regional surcharge) are not modelled; add an override with the rate you actually pay.

When a provider reports its own charge for a call (OpenRouter does), that figure is used instead of the price list.

## What a run records

`<out>/model-provenance.json` has one entry per model call. Next to the contract record, `cost` holds:

```json
{"input_tokens": 5200, "uncached_input_tokens": 400, "cache_read_tokens": 4800,
 "cache_write_tokens": 0, "output_tokens": 310, "cost_usd": 0.00502,
 "cost_source": "price_table"}
```

`cost_source` is `reported` (the provider's own charge), `price_table`, `free`, or null when the cost is unknown. The file starts with `totals` over all calls and `cost_limit` (the cap, what was spent, and whether the run stopped on it). The contract record's own `usage.cost_usd` holds only a charge the provider reported, never an estimate. Each command also prints one line at the end, for example:

```
model calls: 5, cost $0.0057, limit $5 (2,800 of 4,500 input tokens from cache)
```

`input_tokens` always counts every prompt token the model processed, cached or not, whatever the provider's own accounting. The token budgets count the same way.

## How prompts are cached

Providers cache the start of a prompt that repeats byte for byte. The harness builds every request so that what repeats comes first:

1. the system prompt (the task pack's planner or generator card), the same for every call of a role;
2. a first data message that repeats from call to call: for the planner, the task and the eligible skills; for the generator, the task protocol, the robot card and the capability;
3. a last data message with what changes: the planner's fresh observation, or the generator's previous program and its results.

The request says how many messages are stable (`stable_messages`), and each adapter turns that into whatever its provider needs:

| Provider | What the harness sends |
|---|---|
| Anthropic Messages API | a `cache_control` breakpoint after the system prompt and after the stable message |
| Anthropic models through a router (`vercel`, `openrouter`, model IDs starting `anthropic/`) | the same breakpoints, in the router's form |
| OpenAI | nothing extra (caching is automatic) and a `prompt_cache_key` per prompt template, so similar requests reach the same cache |
| Other models through a router, `ollama`, `openai-compatible` | nothing extra; the provider caches repeated prefixes by itself if it can |
| Command-line and ACP clients | nothing extra; the prompt keeps the same order |

Cache reads and writes are parsed from each provider's usage (`cache_read_input_tokens`/`cache_creation_input_tokens`, `prompt_tokens_details.cached_tokens`/`cache_write_tokens`, `cached_input_tokens`, ACP `cachedReadTokens`/`cachedWriteTokens`) into the neutral `cache_read_tokens` and `cache_write_tokens`.

`--prompt-cache off` (or `UZUMAKI_PROMPT_CACHE=off`) stops sending breakpoints and cache keys, for example to compare cost with and without them. The prompt order stays the same.

Things to know:

- A prefix shorter than the model's minimum (from about 512 to 4,096 tokens, depending on the model) is not cached, and nothing fails.
- Cache writes cost more than plain input on some providers (1.25 times for Anthropic's 5-minute cache), and a cache entry lives for minutes, so caching pays off when calls with the same prefix follow each other, as they do across a run's cases and a generation session's rounds.
- Changing the skill library, the robot card or a task card changes the prefix, so the next call writes a new cache entry.

## Limitations

- The price list is a snapshot. Check it against your provider before relying on a cap, and keep your own prices in a file.
- Caching and cost accounting are tested offline against the usage shapes the providers document; no live run has confirmed a cache hit yet.
