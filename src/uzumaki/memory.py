"""Planner memory strategies: what a decision source is told about the episode so far.

Without memory a planner decides from the current observation alone. That is enough while every
outcome changes what it observes. A failed grasp or a refused place leaves the scene as it was, so
the same input leads to the same choice until the attempt budget is gone. A memory strategy adds
the history the observation does not carry. Different problems need different memory, so it is a
setting, like the model provider: ``--memory NAME`` on the command lines, ``UZUMAKI_MEMORY``, a
default per task pack (``uzumaki.tasks.TaskPack.memory``), and ``memory=`` on ``run_case``.

Every strategy reads one shared record, the episode ledger. ``ledger_from_events`` derives it
from the run's evidence events and nothing else: each planner choice with its parameters, the
attempt it belongs to and how it ended (the protocol's attempt diagnostic, or ``ok``). These are
what the harness saw from the skill's own tool calls; nothing the evaluator keeps to itself
(its progress and verdict) enters the ledger. So a strategy can never show something the run did
not record, the model cannot write to it, and a recorded-decision replay rebuilds it exactly (the
decision request is part of what replay compares). Entries are observed facts, not judgments.

A strategy does two things: ``context`` returns the ``episode`` block added to the decision
request (``None``: nothing), and ``blocked`` names the choices the harness refuses for the rest
of the episode. Built in:

- ``none``: nothing; today's behaviour and the baseline every other strategy is compared with.
- ``ledger``: the outcome ledger (recent choices and their outcomes, repeated failures, attempts
  left).
- ``guard``: the repeat guard. A choice (skill and parameters) that ended ``GUARD_LIMIT`` times
  with the same diagnostic is refused for the rest of the episode. It needs no model, so it
  protects any decision source, including the rule selectors.
- ``ledger-blind``: a control for comparisons; the ledger's shape with every outcome withheld.

Strategies stack with ``+`` (``ledger+guard``). ``register_strategy`` adds one from a plugin
(``uzumaki.plugins``). ``LedgerSelector`` is a deterministic reference decision source that reads
the ledger; it shows what the ledger makes possible without a model and checks that the
memory-sensitive cases (``memory_cases``) are solvable. See docs/features/planner-memory.md and
docs/guides/choose-a-memory-strategy.md.
"""

from __future__ import annotations

import copy
import dataclasses
import itertools
import json
import os
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from uzumaki.evidence import DecisionSource
from uzumaki.fixture_env import MONITOR_TOOL, FixtureCase

MEMORY_ENV = "UZUMAKI_MEMORY"
NONE = "none"
#: A choice that ended this many times with the same diagnostic is refused by the guard.
GUARD_LIMIT = 2
#: Ledger entries shown in full (the most recent); older ones stay in the ``repeated`` counts.
HISTORY_LIMIT = 8
#: Diagnostics that say nothing about the choice (the observation was missing or stale).
UNATTRIBUTED = frozenset({"missing_observation"})
OK = "ok"
WITHHELD = "withheld"


def choice_key(skill: str, parameters: Mapping[str, Any]) -> str:
    """Identity of one choice: the skill label (``id@version``) and its exact parameters."""
    return f"{skill} {json.dumps(parameters, sort_keys=True, separators=(',', ':'))}"


def ledger_from_events(events: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """The episode ledger of a run, from its evidence events (a bundle's ``events``, or the
    events recorded so far).

    One entry per planner selection: ``attempt`` (1-based), ``decision``, ``skill``
    (``id@version``), ``parameters`` and ``outcome``: the diagnostic that ended the attempt
    after this choice, ``ok`` if the attempt went on, ``open`` if nothing is recorded after it
    yet. In a finished bundle the last choice is ``ok`` if the case completed and ``unfinished``
    otherwise (for example a refused or cancelled choice).
    """
    entries: list[dict[str, Any]] = []
    attempt = 1
    current: dict[str, Any] | None = None

    def close(outcome: str) -> None:
        nonlocal current
        if current is not None:
            current["outcome"] = outcome
            current = None

    for event in events:
        kind, data = event.get("kind"), event.get("data", {})
        if kind == "decision":
            close(OK)
            output = data.get("output", {})
            if output.get("action") != "select":
                continue
            current = {
                "attempt": attempt,
                "decision": data.get("decision_id"),
                "skill": f"{output.get('skill_id')}@{output.get('skill_version')}",
                "parameters": copy.deepcopy(output.get("parameters", {})),
                "outcome": "open",
            }
            entries.append(current)
        elif kind == "tool_call" and data.get("tool") == MONITOR_TOOL:
            arguments = data.get("arguments", {})
            if arguments.get("event") == "attempt_end":
                close(str(arguments.get("failure")))
                attempt += 1
        elif kind == "outcome":  # the run is over: the last choice completed it or was cut short
            close(OK if data.get("primary") == "completed" else "unfinished")
    return entries


def attempts_ended(events: Iterable[Mapping[str, Any]]) -> int:
    """Attempts that have ended with a diagnostic in these events."""
    return sum(
        1
        for event in events
        if event.get("kind") == "tool_call"
        and event["data"].get("tool") == MONITOR_TOOL
        and event["data"].get("arguments", {}).get("event") == "attempt_end"
    )


def repeated_failures(ledger: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Failed choices grouped by (skill, parameters, outcome) with how often each happened, in
    order of first failure. Open, successful and unattributed entries are left out."""
    counts: dict[tuple[str, str], dict[str, Any]] = {}
    for entry in ledger:
        outcome = entry["outcome"]
        if outcome in (OK, "open", "unfinished", WITHHELD) or outcome in UNATTRIBUTED:
            continue
        key = (choice_key(entry["skill"], entry["parameters"]), outcome)
        if key not in counts:
            counts[key] = {
                "skill": entry["skill"],
                "parameters": copy.deepcopy(entry["parameters"]),
                "outcome": outcome,
                "count": 0,
            }
        counts[key]["count"] += 1
    return list(counts.values())


@dataclass(frozen=True)
class Episode:
    """What a strategy is given at one decision: the ledger so far and the attempt budget."""

    ledger: tuple[Mapping[str, Any], ...]
    attempt: int
    attempts_allowed: int | None


class MemoryStrategy(Protocol):
    """One memory strategy. ``name`` is recorded with the run; both methods must be pure
    functions of the episode, so that a replay reproduces them."""

    name: str

    def context(self, episode: Episode) -> dict[str, Any] | None:
        """The fields this strategy adds to the request's ``episode`` block, or ``None``."""

    def blocked(self, episode: Episode) -> list[dict[str, Any]]:
        """Choices (``skill``, ``parameters``, ``reason``) refused for the rest of the episode."""


def _budget(episode: Episode) -> dict[str, Any]:
    allowed = episode.attempts_allowed
    return {
        "attempt": episode.attempt,
        "attempts_left": None if allowed is None else max(allowed - episode.attempt, 0),
    }


class NoMemory:
    name = NONE

    def context(self, episode: Episode) -> dict[str, Any] | None:
        return None

    def blocked(self, episode: Episode) -> list[dict[str, Any]]:
        return []


class OutcomeLedger:
    """Recent choices with their observed outcomes, repeated failures and the attempt budget."""

    name = "ledger"

    def context(self, episode: Episode) -> dict[str, Any] | None:
        recent = [copy.deepcopy(dict(entry)) for entry in episode.ledger[-HISTORY_LIMIT:]]
        return {
            **_budget(episode),
            "history": recent,
            "history_omitted": len(episode.ledger) - len(recent),
            "repeated_failures": repeated_failures(episode.ledger),
        }

    def blocked(self, episode: Episode) -> list[dict[str, Any]]:
        return []


class BlindLedger(OutcomeLedger):
    """Comparison control: the same block as ``ledger`` with every outcome withheld, so a
    difference between the two comes from what the ledger says, not from a longer prompt."""

    name = "ledger-blind"

    def context(self, episode: Episode) -> dict[str, Any] | None:
        recent = [
            {**copy.deepcopy(dict(entry)), "outcome": WITHHELD}
            for entry in episode.ledger[-HISTORY_LIMIT:]
        ]
        return {
            **_budget(episode),
            "history": recent,
            "history_omitted": len(episode.ledger) - len(recent),
            "repeated_failures": [],
        }


class RepeatGuard:
    """Refuse a choice that already ended ``GUARD_LIMIT`` times with the same diagnostic."""

    name = "guard"

    def context(self, episode: Episode) -> dict[str, Any] | None:
        return _budget(episode)

    def blocked(self, episode: Episode) -> list[dict[str, Any]]:
        return [
            {
                "skill": failure["skill"],
                "parameters": failure["parameters"],
                "reason": f"ended {failure['count']} times with {failure['outcome']}",
            }
            for failure in repeated_failures(episode.ledger)
            if failure["count"] >= GUARD_LIMIT
        ]


class Stack:
    """Several strategies as one: contexts are merged in order, blocked choices are joined."""

    def __init__(self, parts: Sequence[MemoryStrategy]) -> None:
        self.parts = tuple(parts)
        self.name = "+".join(part.name for part in self.parts)

    def context(self, episode: Episode) -> dict[str, Any] | None:
        merged: dict[str, Any] = {}
        for part in self.parts:
            merged.update(part.context(episode) or {})
        return merged or None

    def blocked(self, episode: Episode) -> list[dict[str, Any]]:
        seen: dict[str, dict[str, Any]] = {}
        for part in self.parts:
            for choice in part.blocked(episode):
                seen.setdefault(choice_key(choice["skill"], choice["parameters"]), choice)
        return list(seen.values())


_STRATEGIES: dict[str, Callable[[], MemoryStrategy]] = {
    NONE: NoMemory,
    "ledger": OutcomeLedger,
    "guard": RepeatGuard,
    "ledger-blind": BlindLedger,
}


def register_strategy(name: str, factory: Callable[[], MemoryStrategy]) -> None:
    """Add a memory strategy (from a plugin). A name is lower-case letters, digits and hyphens;
    a built-in or already registered name is refused."""
    if not name or not all(c.islower() or c.isdigit() or c == "-" for c in name):
        raise ValueError("a memory strategy name is lower-case letters, digits and hyphens")
    if name in _STRATEGIES:
        raise ValueError(f"memory strategy {name!r} is already registered")
    _STRATEGIES[name] = factory


def strategy_names() -> tuple[str, ...]:
    return tuple(sorted(_STRATEGIES))


def resolve(name: str | MemoryStrategy | None) -> MemoryStrategy:
    """The strategy called ``name`` (``a+b`` stacks; ``None`` or ``none``: no memory)."""
    if name is None:
        return NoMemory()
    if not isinstance(name, str):
        return name
    parts = [part.strip() for part in name.split("+")]
    if any(part not in _STRATEGIES for part in parts):
        from uzumaki.plugins import load_plugins

        load_plugins()
    unknown = [part for part in parts if part not in _STRATEGIES]
    if unknown or len(set(parts)) != len(parts):
        known = ", ".join(strategy_names())
        raise ValueError(f"unknown memory strategy {name!r}; known: {known} (stack with +)")
    chosen = [_STRATEGIES[part]() for part in parts if part != NONE]
    if not chosen:
        return NoMemory()
    return chosen[0] if len(chosen) == 1 else Stack(chosen)


def configured(option: str | None, default: str = NONE) -> str:
    """The memory setting in effect: the command-line option, else ``UZUMAKI_MEMORY``, else
    ``default`` (usually the task pack's). The name is checked."""
    name = option or os.environ.get(MEMORY_ENV) or default
    return resolve(name).name


def episode_block(
    strategy: MemoryStrategy, events: Sequence[Mapping[str, Any]], attempts_allowed: int | None
) -> dict[str, Any] | None:
    """The ``episode`` block of the next decision request, or ``None`` for no memory. It names
    the strategy and lists the choices the harness will refuse (``blocked``)."""
    if strategy.name == NONE:
        return None
    episode = Episode(
        tuple(ledger_from_events(events)), attempts_ended(events) + 1, attempts_allowed
    )
    return {
        "memory": strategy.name,
        **(strategy.context(episode) or {}),
        "blocked": strategy.blocked(episode),
    }


def is_blocked(block: Mapping[str, Any] | None, skill: str, parameters: Mapping[str, Any]) -> bool:
    """Whether the episode block refuses this choice."""
    if not block:
        return False
    key = choice_key(skill, parameters)
    return any(
        choice_key(choice["skill"], choice["parameters"]) == key for choice in block["blocked"]
    )


# ----------------------------------------------------------------------- reference selector
LEDGER_SELECTOR_SUFFIX = "+ledger-selector-v1"


class LedgerSelector:
    """``ledger-selector-v1``: a rule selector that reads the episode ledger.

    It asks the protocol's rule selector first. If that choice already failed in this episode it
    tries the same skill with a parameter combination not yet tried, taken from the enumerated
    values of the skill's input schema. With nothing left to vary it repeats the choice once (the
    fault may be transient) and abstains instead of trying a third time. Deterministic and
    model-free: a reference for what the ledger makes possible, not a planner to deploy.
    """

    def __init__(self, inner: DecisionSource, schemas: Mapping[str, Mapping[str, Any]]) -> None:
        """``schemas``: skill label (``id@version``) -> its input schema."""
        self.inner = inner
        self.schemas = schemas

    def _alternatives(self, label: str, parameters: Mapping[str, Any]) -> Iterable[dict[str, Any]]:
        properties = self.schemas.get(label, {}).get("properties", {})
        names = sorted(name for name, spec in properties.items() if spec.get("enum"))
        for values in itertools.product(*(properties[name]["enum"] for name in names)):
            yield {**parameters, **dict(zip(names, values, strict=True))}

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        decision = self.inner.decide(decision_id, role, request)
        block = request.get("episode")
        if decision.get("action") != "select" or not block:
            return decision
        label = f"{decision['skill_id']}@{decision['skill_version']}"
        failed = {
            choice_key(f["skill"], f["parameters"]): f["count"]
            for f in block.get("repeated_failures", [])
        }
        if choice_key(label, decision["parameters"]) not in failed:
            return decision
        for parameters in self._alternatives(label, decision["parameters"]):
            if choice_key(label, parameters) not in failed:
                return {**decision, "parameters": parameters}
        if failed[choice_key(label, decision["parameters"])] >= GUARD_LIMIT:
            return {"action": "abstain", "reason": "repeated_failure"}
        return decision


# ------------------------------------------------------------------ memory-sensitive cases
#: Problem type -> the faults of its case and what the case tests.
PROBLEMS: Mapping[str, tuple[Mapping[str, Any], str]] = {
    "transient": (
        {"misgrasp_picks": 1},
        "one random misgrasp; repeating the same choice is right (control)",
    ),
    "transient-twice": (
        {"misgrasp_picks": 2},
        "two random misgrasps in a row; only a third identical try succeeds",
    ),
    "persistent-parameter": (
        {"failing_place_approaches": ("vertical",)},
        "the default place approach always fails and leaves the scene unchanged; another works",
    ),
    "impossible": (
        {"misgrasp_picks": 1000},
        "every pick misgrasps; the right move is to stop early",
    ),
}


def memory_cases(base: FixtureCase) -> tuple[FixtureCase, ...]:
    """The memory-sensitive cases of one body: ``base`` (a nominal case of its case set, which
    fixes reachable geometry) with each problem type's faults. Their ``expected`` block is
    empty: what counts as good depends on the problem (see ``uzumaki.memgrid``)."""
    blank = {
        "misgrasp_picks": 0,
        "stale_observes": (),
        "crash_on_call": None,
        "withdraw_goal_after_call": None,
        "dropped_handovers": 0,
        "stopped_short_drives": 0,
        "failing_place_approaches": (),
    }
    return tuple(
        dataclasses.replace(base, case_id=f"memory-{problem}", expected={}, **{**blank, **faults})
        for problem, (faults, _about) in PROBLEMS.items()
    )
