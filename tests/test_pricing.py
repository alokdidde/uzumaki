"""Cost and prompt caching (``uzumaki.pricing`` and the adapters): prices, cache-token parsing,
cache breakpoints, the spending cap and the per-call cost in the provenance log. No network."""

import argparse
import json
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from test_gateway import Transport as ChatTransport
from test_gateway import completion
from uzumaki import backends
from uzumaki.anthropic_api import AnthropicProvider, cached_prompt
from uzumaki.baseline import MODEL_BUDGETS
from uzumaki.claude_acp import _usage as acp_usage
from uzumaki.codex import _usage as codex_usage
from uzumaki.faults import CostLimitReached
from uzumaki.gateway import (
    GatewayProvider,
    RecordingProvider,
    cache_marked,
    context_messages,
    read_context,
)
from uzumaki.pricing import (
    DEFAULT_MAX_COST_USD,
    DEFAULT_PRICES,
    PRICES_FORMAT,
    CostMeter,
    Price,
    PriceTable,
    TokenCounts,
    load_prices,
    model_key,
)
from uzumaki.provenance import ProvenanceLog
from uzumaki.supervisor import BoundedRun, RunStopped

CONTRACT = Path(__file__).resolve().parents[1] / "docs/contracts/v1.json"
SCHEMA = json.loads(CONTRACT.read_text(encoding="utf-8"))["records"]["model_provenance"]
EPHEMERAL = {"type": "ephemeral"}
STABLE, _ = context_messages({"task": "t", "skills": ["a"]}, {"observation": 1})
REQUEST = {
    "role": "planner",
    "model": "claude-opus-5-5",
    "prompt_version": "planner-v3",
    "system": "rules",
    "messages": STABLE,
    "stable_messages": 1,
    "max_tokens": 50,
}


@pytest.fixture(autouse=True)
def clean_env(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in ("UZUMAKI_PRICES", "UZUMAKI_MAX_COST_USD", "UZUMAKI_PROMPT_CACHE"):
        monkeypatch.delenv(name, raising=False)


# ------------------------------------------------------------------------------ prices
def test_price_arithmetic_rounds_up_to_a_micro_dollar() -> None:
    price = Price(4, 20, 0.2, 5)  # claude-opus-5-5
    tokens = TokenCounts(
        input=10_000, output=1_000, cache_read=8_000, cache_write=0, cache_reported=True
    )
    # 2,000 uncached x $4 + 8,000 x $0.20 + 1,000 x $20 per million = $0.0296
    assert price.cost_micro_usd(tokens) == 8_000 + 1_600 + 20_000
    assert Price(0.1, 0.5).cost_micro_usd(TokenCounts(3, 0, 0, 0, False)) == 1  # 0.3 -> 1
    assert Price(2, 10).cost_micro_usd(TokenCounts(100, 0, 100, 0, True)) == 200  # no discount


def test_lookup_by_exact_or_normalized_id() -> None:
    table = PriceTable()
    assert model_key("anthropic/claude-sonnet-5.5") == "claude-sonnet-5-5"
    assert table.get("anthropic/claude-sonnet-5.5") == DEFAULT_PRICES["claude-sonnet-5-5"]
    assert table.get("openai/gpt-6.2-sol") == DEFAULT_PRICES["gpt-6-2-sol"]
    assert table.get("some-unpriced-model") is None
    # Cache discounts differ by model: 0.05x on Opus 5.5, 0.1x on Opus 5.
    assert DEFAULT_PRICES["claude-opus-5-5"].cache_read == 0.2
    assert DEFAULT_PRICES["claude-opus-5"].cache_read == 0.5


def test_a_prices_file_overrides_and_extends(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "prices.json"
    path.write_text(
        json.dumps(
            {
                "format": PRICES_FORMAT,
                "prices": {
                    "claude-opus-5-5": {"input": 3, "output": 15},
                    "my-local-finetune": {"input": 0.5, "output": 1, "cache_read": 0.05},
                },
            }
        ),
        encoding="utf-8",
    )
    table = load_prices(path)
    assert table.get("claude-opus-5-5") == Price(3, 15)
    assert table.get("my-local-finetune") == Price(0.5, 1, 0.05)
    assert table.get("claude-sonnet-5-5") == DEFAULT_PRICES["claude-sonnet-5-5"]
    monkeypatch.setenv("UZUMAKI_PRICES", str(path))
    assert load_prices().get("claude-opus-5-5") == Price(3, 15)


@pytest.mark.parametrize(
    "document",
    [
        {"prices": {}},
        {"format": PRICES_FORMAT, "prices": {"m": {"input": 1}}},
        {"format": PRICES_FORMAT, "prices": {"m": {"input": -1, "output": 1}}},
        {"format": PRICES_FORMAT, "prices": {"m": {"input": 1, "output": 1, "batch": 1}}},
        {"format": PRICES_FORMAT, "prices": {"m": {"input": "1", "output": 1}}},
    ],
)
def test_bad_prices_files_are_refused(tmp_path: Path, document: Any) -> None:
    path = tmp_path / "prices.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(ValueError):
        load_prices(path)
    with pytest.raises(ValueError, match="not found"):
        load_prices(tmp_path / "missing.json")


# ------------------------------------------------------------------------------ meter
class Scripted:
    def __init__(self, *answers: Any) -> None:
        self.answers = list(answers)
        self.requests: list[dict[str, Any]] = []

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        item = self.answers.pop(0)
        if isinstance(item, BaseException):
            raise item
        return item  # type: ignore[no-any-return]


def usage(prompt: int, output: int, read: int = 0, write: int = 0, **extra: Any) -> dict[str, Any]:
    return {
        "text": "ok",
        "usage": {
            "input_tokens": prompt,
            "output_tokens": output,
            "cache_read_tokens": read,
            "cache_write_tokens": write,
            **extra,
        },
    }


def test_the_meter_prices_reported_usage_and_prefers_a_reported_charge() -> None:
    meter = CostMeter(Scripted(usage(10_000, 1_000, read=8_000), usage(10, 1, cost_usd=0.5)))
    first = meter.request(REQUEST)
    assert first["usage"]["cost_micro_usd"] == 29_600
    assert first["usage"]["cost_source"] == "price_table"
    second = meter.request(REQUEST)
    assert second["usage"]["cost_micro_usd"] == 500_000
    assert second["usage"]["cost_source"] == "reported"
    summary = meter.summary()
    assert summary["cost_usd"] == 0.5296 and summary["cache_read_tokens"] == 8_000
    assert "8,000 of 10,010 input tokens from cache" in meter.describe()


def test_local_is_free_and_subscriptions_stay_unknown() -> None:
    local = CostMeter(Scripted(usage(500, 50)), billing="local")
    assert local.request({**REQUEST, "model": "llama3.3"})["usage"]["cost_source"] == "free"
    assert local.summary()["cost_usd"] == 0
    plan = CostMeter(Scripted(usage(500, 50)), billing="subscription")
    assert "cost_micro_usd" not in plan.request(REQUEST)["usage"]
    assert plan.unknown_cost_calls == 1
    assert "no per-call charge" in plan.describe()


def test_the_meter_never_changes_what_a_recording_keeps() -> None:
    recording = RecordingProvider(Scripted(usage(100, 10)))
    CostMeter(recording).request(REQUEST)
    assert "cost_micro_usd" not in recording.records[0]["result"]["usage"]


def test_the_cap_refuses_the_next_call_once_reached() -> None:
    inner = Scripted(usage(100_000, 10_000), usage(100_000, 10_000), usage(1, 1))
    meter = CostMeter(inner, limit_micro_usd=500_000)  # $0.50; each call costs $0.60
    meter.request(REQUEST)  # under the cap when sent
    with pytest.raises(CostLimitReached) as stop:
        meter.request(REQUEST)
    assert stop.value.code == "cost" and meter.stopped == "cost"
    assert len(inner.requests) == 1  # nothing was sent after the cap


def test_unknown_cost_under_a_cap_stops_the_next_call() -> None:
    meter = CostMeter(Scripted({"text": "no usage"}, usage(1, 1)), limit_micro_usd=10**6)
    meter.request(REQUEST)
    with pytest.raises(CostLimitReached, match="cost_unknown"):
        meter.request(REQUEST)


def test_a_bounded_run_stops_cleanly_on_the_cap() -> None:
    provenance = ProvenanceLog(
        CostMeter(Scripted(usage(100_000, 10_000), usage(1, 1)), limit_micro_usd=100_000),
        "anthropic",
    )
    run = BoundedRun(run_id="r1", budgets=MODEL_BUDGETS, provider=provenance)
    run.start()
    run.call_model("planner", REQUEST)
    with pytest.raises(RunStopped) as stopped:
        run.call_model("planner", REQUEST)
    assert (stopped.value.status, stopped.value.detail) == ("budget_exhausted", "cost")
    assert run.report().status == "budget_exhausted"
    assert len(provenance.calls) == 1  # the refused call was never made, so it has no record


# ------------------------------------------------------------------------------ provenance
def test_provenance_keeps_cached_and_uncached_tokens_and_dollars() -> None:
    provenance = ProvenanceLog(
        CostMeter(
            Scripted(usage(10_000, 1_000, read=8_000), usage(10, 1, cost_usd=0.5), {"text": "x"})
        ),
        "openrouter",
    )
    for _ in range(3):
        provenance.request(REQUEST)
    for call in provenance.calls:
        jsonschema.Draft202012Validator(SCHEMA).validate(call["record"])
    first, second, third = provenance.calls
    assert first["cost"] == {
        "input_tokens": 10_000,
        "uncached_input_tokens": 2_000,
        "cache_read_tokens": 8_000,
        "cache_write_tokens": 0,
        "output_tokens": 1_000,
        "cost_usd": 0.0296,
        "cost_source": "price_table",
    }
    # The contract's cost_usd is only what the provider itself reported.
    assert first["record"]["payload"]["usage"]["cost_usd"] is None
    assert second["record"]["payload"]["usage"]["cost_usd"] == 0.5
    assert third["cost"]["cost_usd"] is None
    totals = provenance.totals()
    assert totals["cost_usd"] == 0.5296 and totals["unknown_cost_calls"] == 1
    assert totals["cache_read_tokens"] == 8_000 and totals["uncached_input_tokens"] == 2_010


# ------------------------------------------------------------------------------ adapters
def test_anthropic_marks_the_system_prompt_and_the_stable_prefix() -> None:
    prompt = cached_prompt(REQUEST)
    assert prompt["system"] == [{"type": "text", "text": "rules", "cache_control": EPHEMERAL}]
    stable, changing = prompt["messages"]
    assert stable["content"][0]["cache_control"] == EPHEMERAL
    assert changing == REQUEST["messages"][1]  # the observation stays after the breakpoint
    assert cached_prompt(REQUEST, cache=False) == {"system": "rules", "messages": STABLE}


def test_anthropic_cache_usage_is_neutral(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    raw = {
        "input_tokens": 50,
        "output_tokens": 7,
        "cache_read_input_tokens": 900,
        "cache_creation_input_tokens": 100,
    }
    body = {"content": [{"type": "text", "text": "ok"}], "stop_reason": "end_turn", "usage": raw}
    transport = ChatTransport((200, json.dumps(body).encode()))
    result = AnthropicProvider(transport=transport).request(REQUEST)
    assert result["usage"] == {
        "input_tokens": 1050,
        "output_tokens": 7,
        "cache_read_tokens": 900,
        "cache_write_tokens": 100,
    }


def chat(
    markers: str = "none", model: str = "anthropic/claude-sonnet-5.5", **kwargs: Any
) -> dict[str, Any]:
    transport = ChatTransport((200, completion()))
    GatewayProvider(
        key_env=None,
        base_url="http://localhost:1/v1",
        cache_markers=markers,
        transport=transport,
        **kwargs,
    ).request({**REQUEST, "model": model})
    return transport.calls[0][2]


def test_routers_mark_anthropic_models_only() -> None:
    parts = chat("anthropic-parts")["messages"]
    assert parts[0]["content"] == [{"type": "text", "text": "rules", "cache_control": EPHEMERAL}]
    assert parts[1]["content"][0]["cache_control"] == EPHEMERAL
    assert parts[2] == REQUEST["messages"][1]
    message = chat("anthropic-message")["messages"]
    assert message[0]["cache_control"] == EPHEMERAL and message[1]["cache_control"] == EPHEMERAL
    assert "cache_control" not in message[2]
    # Other vendors cache a repeated prefix by themselves; their requests stay plain.
    plain = chat("anthropic-parts", model="openai/gpt-6.2-sol")["messages"]
    assert plain == cache_marked({**REQUEST, "model": "x"}, "none")
    assert all(isinstance(m["content"], str) for m in plain)


def test_openai_gets_a_stable_prompt_cache_key() -> None:
    body = chat(model="gpt-6.2-sol", cache_key=True)
    assert body["prompt_cache_key"] == "uzumaki-planner-planner-v3"
    assert "prompt_cache_key" not in chat(model="gpt-6.2-sol")


def test_chat_cache_usage_and_router_cost_are_parsed() -> None:
    raw = {
        "prompt_tokens": 1000,
        "completion_tokens": 20,
        "prompt_tokens_details": {"cached_tokens": 800, "cache_write_tokens": 150},
        "cost": 0.0021,
    }
    transport = ChatTransport((200, completion(usage=raw)), (200, completion(usage=raw)))
    routed = GatewayProvider(
        key_env=None, base_url="http://localhost:1/v1", reports_cost=True, transport=transport
    )
    assert routed.request(REQUEST)["usage"] == {
        "input_tokens": 1000,
        "output_tokens": 20,
        "cache_read_tokens": 800,
        "cache_write_tokens": 150,
        "cost_usd": 0.0021,
    }
    plain = GatewayProvider(key_env=None, base_url="http://localhost:1/v1", transport=transport)
    assert "cost_usd" not in plain.request(REQUEST)["usage"]  # only a router's cost is trusted


def test_cli_and_acp_cache_counts() -> None:
    assert codex_usage({"input_tokens": 900, "cached_input_tokens": 600, "output_tokens": 9}) == {
        "input_tokens": 900,
        "output_tokens": 9,
        "cache_read_tokens": 600,
    }
    separate = {
        "inputTokens": 40,
        "outputTokens": 5,
        "cachedReadTokens": 900,
        "cachedWriteTokens": 60,
    }
    assert acp_usage(separate) == {
        "input_tokens": 1000,
        "output_tokens": 5,
        "cache_read_tokens": 900,
        "cache_write_tokens": 60,
    }
    inclusive = {**separate, "inputTokens": 1000, "totalTokens": 1005}
    assert acp_usage(inclusive)["input_tokens"] == 1000


def test_context_messages_put_the_changing_part_last() -> None:
    messages, stable = context_messages({"task": 1}, {"observation": 2})
    assert stable == 1 and len(messages) == 2
    assert read_context({"messages": messages}) == {"task": 1, "observation": 2}
    assert len(context_messages({"task": 1})[0]) == 1


# ------------------------------------------------------------------------------ backends
def parse(*argv: str) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    backends.add_model_options(parser)
    return parser.parse_args(list(argv))


def test_live_runs_get_the_default_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    provider = backends.model_provider(parse("--provider", "anthropic"))
    meter = backends.meter_of(provider)
    assert meter is not None and meter.limit_micro_usd == DEFAULT_MAX_COST_USD * 1_000_000
    meter = backends.meter_of(
        backends.model_provider(parse("--provider", "anthropic", "--max-cost-usd", "0.25"))
    )
    assert meter is not None and meter.limit_micro_usd == 250_000
    meter = backends.meter_of(
        backends.model_provider(parse("--provider", "anthropic", "--max-cost-usd", "none"))
    )
    assert meter is not None and meter.limit_micro_usd is None


def test_an_unpriced_model_warns_or_refuses(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "k")
    meter = backends.meter_of(
        backends.model_provider(parse("--provider", "openai", "--model", "new-model"))
    )
    assert meter is not None and meter.limit_micro_usd is None
    assert "no price for model 'new-model'" in capsys.readouterr().err
    assert (
        backends.model_provider(
            parse("--provider", "openai", "--model", "new-model", "--max-cost-usd", "1")
        )
        is None
    )
    assert "cost cap cannot be enforced" in capsys.readouterr().err
    assert (
        backends.model_provider(
            parse("--provider", "openai", "--model", "m", "--max-cost-usd", "lots")
        )
        is None
    )


def test_subscriptions_and_local_models_have_no_dollar_cap() -> None:
    for name in ("codex", "claude"):
        meter = backends.meter_of(backends.model_provider(parse("--provider", name)))
        assert (
            meter is not None and meter.billing == "subscription" and meter.limit_micro_usd is None
        )
    meter = backends.meter_of(
        backends.model_provider(parse("--provider", "ollama", "--model", "m"))
    )
    assert meter is not None and meter.billing == "local"


def test_prompt_cache_can_be_turned_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    monkeypatch.setenv("OPENROUTER_API_KEY", "k")
    provider, _ = backends.build_provider("anthropic", prompt_cache=False)
    assert not provider.prompt_cache
    provider, _ = backends.build_provider("openrouter", model="m", prompt_cache=False)
    assert provider.cache_markers == "none"
    provider, _ = backends.build_provider("openrouter", model="m")
    assert provider.cache_markers == "anthropic-parts" and provider.reports_cost
    monkeypatch.setenv("UZUMAKI_PROMPT_CACHE", "off")
    assert parse().prompt_cache == "off"


def test_the_written_log_carries_the_cap(tmp_path: Path) -> None:
    meter = CostMeter(Scripted(usage(100, 10)), limit_micro_usd=1_000_000)
    provenance = ProvenanceLog(meter, "anthropic")
    provenance.request(REQUEST)
    backends.save_exchanges(argparse.Namespace(record=None, out=tmp_path), provenance)
    document = json.loads((tmp_path / "model-provenance.json").read_text(encoding="utf-8"))
    assert document["totals"]["calls"] == 1 and document["cost_limit"]["limit_usd"] == 1.0
