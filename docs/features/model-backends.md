# Model backends: any model for the planner and the generator

Status: implemented and tested offline with injected transports or a scripted local client (`uzumaki.backends`, `uzumaki.gateway`, `uzumaki.anthropic_api`, `uzumaki.codex`, `uzumaki.claude_acp`), with one record per call (`uzumaki.provenance`). Only one backend, the local command-line client, has answered a live run in this repository: on 2026-10-22 it completed the [one-command demo](end-to-end-demo.md#live-runs) and the planner smoke test, and a live planner run wrote a valid `model-provenance.json` record with reported usage. The other backends are untested live.

The harness depends only on the provider interface: `request(dict) -> dict`, and optionally `request_within(request, timeout_ms)`. Requests and results are provider-neutral (see `uzumaki.gateway`), and every call runs inside `BoundedRun`, whatever answers it. Which model answers is configuration.

## Choosing a backend

Every command that calls a model (`python -m uzumaki.sim --planner model`, `uzumaki.sim.generate`, `uzumaki.sim.demo`) takes the same options. Each option can also be set from an environment variable:

| Option | Environment | Meaning |
|---|---|---|
| `--provider NAME` | `UZUMAKI_PROVIDER` | a backend from the table below (default `vercel`) |
| `--model ID` | `UZUMAKI_MODEL` | the model ID, in the backend's own naming |
| `--base-url URL` | `UZUMAKI_BASE_URL` | another endpoint for the backend |
| `--api-key-env VAR` | `UZUMAKI_API_KEY_ENV` | the *name* of the variable holding the key |
| `--record FILE` / `--replay FILE` | | keep exchanges, or answer from them with no model |
| `--max-cost-usd N` | `UZUMAKI_MAX_COST_USD` | stop the run once its model calls have cost N US dollars (default 5 for live runs; `none` for no cap) |
| `--prices FILE` | `UZUMAKI_PRICES` | a JSON price list merged over the built-in one |
| `--prompt-cache on\|off` | `UZUMAKI_PROMPT_CACHE` | send explicit prompt-cache breakpoints where the provider needs them (default `on`) |

| Backend | Adapter | Key | Default model | Billing | Prompt caching |
|---|---|---|---|---|---|
| `vercel` (alias `gateway`) | OpenAI-compatible | `AI_GATEWAY_API_KEY` | `anthropic/claude-sonnet-5.5` | per token | breakpoints for `anthropic/*` models; others cache by themselves |
| `anthropic` | Messages API | `ANTHROPIC_API_KEY` | `claude-opus-5-5` | per token | explicit breakpoints |
| `openai` | OpenAI-compatible, reasoning dialect | `OPENAI_API_KEY` | none; `--model` needed | per token | automatic, with a `prompt_cache_key` per prompt template |
| `openrouter` | OpenAI-compatible | `OPENROUTER_API_KEY` | none | per token, charge reported by the router | breakpoints for `anthropic/*` models; others cache by themselves |
| `ollama` | OpenAI-compatible at `http://localhost:11434/v1` | none | none | free (local) | the server's own |
| `openai-compatible` | OpenAI-compatible at `--base-url` | optional, `--api-key-env` | none | per token, if you give a price | the server's own |
| `codex` | a local command-line client | the client's own sign-in | the client's default | subscription | the client's own |
| `claude` | a local client over ACP (`UZUMAKI_ACP_COMMAND`) | the client's own sign-in; never an API key | the client's current model | subscription | the client's own |

`openai-compatible` covers vLLM, LM Studio, llama.cpp, LiteLLM, Groq, Together, DeepSeek and any other server that speaks chat completions. Plain http is accepted only for localhost; everything else must use https.

The make targets take the same choice:

```
make demo-live PROVIDER=anthropic
make demo-live PROVIDER=openai MODEL=gpt-5
make demo-live PROVIDER=ollama MODEL=qwen3
make demo-live PROVIDER=openai-compatible BASE_URL=https://host/v1 MODEL=m API_KEY_ENV=MY_KEY
```

`live-smoke` and `generate-live` work the same way.

## Adapters

- **OpenAI-compatible (`GatewayProvider`)**: `POST {base}/chat/completions`, with the system prompt as the first message, `temperature` 0 and `max_tokens`. With `reasoning=True` (used for the `openai` backend), it sends `max_completion_tokens` instead, at least 4096, and no temperature, since OpenAI's reasoning models reject both.
- **Anthropic (`AnthropicProvider`)**: `POST {base}/v1/messages` with `x-api-key` and `anthropic-version: 2023-06-01`. It sends no sampling parameters, which current models reject. It asks for at least 4096 output tokens, because adaptive thinking counts toward `max_tokens`. Text blocks are joined and thinking blocks are skipped. A `refusal` stop reason is treated as invalid output. 429, 529 and 5xx responses are transient.
- **Command-line client (`CodexProvider`)**: runs each request as one read-only, ephemeral turn of a local command-line client with its own sign-in.
- **ACP client (`ClaudeAcpProvider`)**: starts a fresh [ACP](https://agentclientprotocol.com) client process per request (set `UZUMAKI_ACP_COMMAND` for its command line). It uses the client's own sign-in, so calls count against that subscription, not API billing. The process gets only an allowlist of environment variables, never `ANTHROPIC_API_KEY` or other billing settings, and the adapter never calls ACP `authenticate`. It starts in an empty directory, its permission, file and terminal requests are refused, and a watchdog kills it at the deadline. `--model` must be one the client offers, or the call fails with `model_unavailable`. Ported from the issue-09 draft (#35).

All adapters classify failures the same way. These are retried within budget: `RateLimited` (HTTP 429, Anthropic's 529, a client usage limit), `ProviderDisconnected` (the connection closed mid-reply), other transient errors, and `ProviderTimeout`. Authentication and other client errors fail the run with a fixed code. Keys are read from the environment when a request is sent. They are never taken from flags, and never written to results, errors, evidence or exchanges.

## A record of every model call

Every model command wraps its backend in `ProvenanceLog` (`uzumaki.provenance`), which keeps one contract v1.0 `model_provenance` record per call, failed and retried calls included, and writes them to `<out>/model-provenance.json`. Each record holds the backend name, requested and reported model, role, `live` or `recorded`, SHA-256 digests of the prompt template, request messages and result, start time, latency and the usage the backend reported, with unreported usage left null rather than zero. A failed call has a null result digest and a fixed error code (`rate_limited`, `provider_timeout`, `authentication_failed`, `schema`, ...) next to the record. Records never hold prompt, context or reply text, or a key. Next to each record, `cost` splits the input tokens into uncached, cache reads and cache writes and gives the call's dollar cost and where it came from (`reported`, `price_table`, `free`, or null when unknown); the file starts with `totals` and the run's `cost_limit`. The contract record's own `cost_usd` holds only a charge the provider itself reported.

## Cost and prompt caching

Every call is priced from the usage it reported, cached and uncached tokens apart, and a live command stops cleanly once it has spent its cap (5 US dollars unless you set `--max-cost-usd`). Requests put their stable parts first so providers can cache them. The [cost and caching guide](../guides/cost-and-caching.md) explains the price list, how to override it, what each backend reports, and what the cap does when a price is missing.

## Adding a backend

A new endpoint for an existing protocol is one `Backend` entry in `uzumaki.backends.BACKENDS`. A new protocol needs an adapter that implements `request`/`request_within` with the same classification, plus a new `kind`.

## Limitations

- Prompts were written and tested against a scripted model. Different models may need different numbers of repair rounds, or may fail the output contract more often; the run records this rather than hiding it.
- Default model IDs are unverified until a live run confirms that the backend serves them under those names.
- Tool calling and streaming are not used; every call is one plain request and one response.
- Prompt caching and the per-call cost are tested offline against recorded usage shapes; no live run has confirmed a cache hit yet.
