"""Memory grid: every memory strategy on every kind of problem, per body.

The frozen case sets cannot tell a planner with memory from one without: their faults fire on a
count ("the first N picks misgrasp") whatever the planner chose, so repeating the same choice
always works in the end. This runner uses the memory-sensitive cases of ``uzumaki.memory``
(``memory_cases``: a body's nominal geometry with one fault per problem type) and runs each one
under each arm, a decision source plus a memory strategy:

- ``memoryless``: the protocol's rule selector with no memory (today's behaviour);
- ``guard``: the rule selector with the repeat guard;
- ``ledger``: the reference ledger reader (``uzumaki.memory.LedgerSelector``) with the ledger;
- ``ledger+guard``: the same with the guard.

With ``--planner model`` the arms are the model planner with ``none``, ``ledger-blind`` (the
control), ``ledger`` and ``ledger+guard``, through the backend chosen with ``--provider`` and
``--model`` (or ``--replay FILE``); that spends model calls and is never run in CI.

Command line::

    python -m uzumaki.memgrid [--robot fixture|so101|...|all ...] [--planner offline|model]
        [--out DIR] [--provider NAME] [--model ID] [--record FILE | --replay FILE]

``--robot fixture`` (default) runs the three scripted worlds (pick-place, handover, fetch) and
needs no simulator. A robot name runs it in MuJoCo; ``all`` runs the eight simulated bodies. It
prints a table per problem and, with ``--out``, writes ``grid.json`` (every run) and ``grid.md``
(the tables). What counts as good depends on the problem: completing it where it can be solved,
and stopping early, with fewer actuations, where it cannot.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from uzumaki.backends import (
    add_model_options,
    meter_of,
    model_provider,
    report_cost,
    save_exchanges,
)
from uzumaki.baseline import (
    BASELINE_SKILL_BODIES,
    MODEL_BUDGETS,
    RULE_SELECTORS,
    CaseRun,
    fixture_environment,
    run_case,
)
from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
from uzumaki.fetch_env import fetch_environment
from uzumaki.fixture_env import (
    FETCH_PROTOCOL,
    HANDOVER_PROTOCOL,
    PROTOCOL_TOOLS,
    TASK_PROTOCOL,
    FixtureCase,
    load_cases,
)
from uzumaki.handover_env import handover_environment
from uzumaki.memory import (
    LEDGER_SELECTOR_SUFFIX,
    PROBLEMS,
    UNATTRIBUTED,
    LedgerSelector,
    choice_key,
    ledger_from_events,
    memory_cases,
)
from uzumaki.planner import (
    FETCH_CARD,
    HANDOVER_CARD,
    PICK_PLACE_CARD,
    PROMPT_VERSION,
    ModelPlanner,
    TaskCard,
)
from uzumaki.registry import RegistrySnapshot, load_snapshot

#: Arm name -> (decision source, memory strategy).
OFFLINE_ARMS: Mapping[str, tuple[str, str]] = {
    "memoryless": ("rule", "none"),
    "guard": ("rule", "guard"),
    "ledger": ("reader", "ledger"),
    "ledger+guard": ("reader", "ledger+guard"),
}
MODEL_ARMS: Mapping[str, tuple[str, str]] = {
    "model memoryless": ("model", "none"),
    "model ledger-blind": ("model", "ledger-blind"),
    "model ledger": ("model", "ledger"),
    "model ledger+guard": ("model", "ledger+guard"),
}
SIM_ROBOTS = ("so101", "panda", "spot", "g1", "go1", "aloha", "tidybot", "go1_walk")
#: Scripted world name -> protocol, environment, skill set, planner card, frozen case file.
_FIXTURES: Mapping[str, tuple[str, Any, str, TaskCard, str]] = {
    "fixture-pick-place": (
        TASK_PROTOCOL,
        fixture_environment,
        "tests/fixtures/skills_pick_place_v1.json",
        PICK_PLACE_CARD,
        "tests/fixtures/baseline_cases_v1.json",
    ),
    "fixture-handover": (
        HANDOVER_PROTOCOL,
        handover_environment,
        "tests/fixtures/skills_handover_v1.json",
        HANDOVER_CARD,
        "src/uzumaki/sim/data/aloha_cases_v1.json",
    ),
    "fixture-fetch": (
        FETCH_PROTOCOL,
        fetch_environment,
        "tests/fixtures/skills_fetch_v1.json",
        FETCH_CARD,
        "src/uzumaki/sim/data/tidybot_cases_v1.json",
    ),
}

Runner = Callable[..., CaseRun]


@dataclass(frozen=True)
class Body:
    """One body the grid runs on: its protocol, skills, planner card, nominal case and how to
    run a case on it (``run_case`` keyword arguments are passed through)."""

    name: str
    protocol: str
    snapshot: RegistrySnapshot
    card: TaskCard
    base: FixtureCase
    run: Runner


def _nominal(cases: Sequence[FixtureCase]) -> FixtureCase:
    return next(case for case in cases if case.case_id == "nominal")


def fixture_body(name: str, root: Path = Path(".")) -> Body:
    """A scripted world (no simulator), with the pack's skill set and nominal case."""
    protocol, environment, skills, card, cases = _FIXTURES[name]
    tools = {tool: PICK_PLACE_V1_TOOL_VERSION for tool in PROTOCOL_TOOLS[protocol]}
    snapshot = load_snapshot(root / skills, tools)

    def run(case: FixtureCase, **options: Any) -> CaseRun:
        return run_case(case, snapshot, environment, protocol=protocol, **options)

    return Body(name, protocol, snapshot, card, _nominal(load_cases(root / cases, protocol)), run)


def sim_body(robot: str, root: Path = Path(".")) -> Body:
    """A simulated robot in MuJoCo (needs the simulator and the robot's assets)."""
    from uzumaki.sim.run import robot_setup, run_sim_case

    rig, protocol, card, skills = robot_setup(robot)
    asset_dir = rig.assets.verify()
    tools = {tool: PICK_PLACE_V1_TOOL_VERSION for tool in PROTOCOL_TOOLS[protocol]}
    snapshot = load_snapshot(root / skills, tools)

    def run(case: FixtureCase, **options: Any) -> CaseRun:
        return run_sim_case(
            case, snapshot, asset_dir=asset_dir, rig=rig, protocol=protocol, **options
        )[0]

    return Body(robot, protocol, snapshot, card, _nominal(rig.cases()), run)


def run_arm(
    body: Body,
    case: FixtureCase,
    source: str,
    memory: str,
    *,
    model: str = "",
    provider: Any = None,
) -> CaseRun:
    """One case on one body under one arm (decision source ``rule``, ``reader`` or ``model``)."""
    rule_id, rule = RULE_SELECTORS[body.protocol]
    if source == "rule":
        return body.run(case, memory=memory)
    if source == "reader":
        schemas = {skill.label: skill.inputs for skill in body.snapshot.eligible(body.protocol)}
        return body.run(
            case,
            selector=LedgerSelector(rule(), schemas),
            planner_id=rule_id + LEDGER_SELECTOR_SUFFIX,
            memory=memory,
        )
    planner = ModelPlanner(body.snapshot, model, frozenset(BASELINE_SKILL_BODIES), card=body.card)
    return body.run(
        case,
        selector=planner,
        planner_id=planner.model_version,
        budgets=MODEL_BUDGETS,
        provider=provider,
        memory=memory,
    )


def measure(run: CaseRun) -> dict[str, Any]:
    """What the grid reports about one run. ``repeated_failures`` counts choices that failed the
    same way as an identical earlier choice of the episode."""
    seen: set[tuple[str, str]] = set()
    repeats = 0
    for entry in ledger_from_events(run.bundle["events"]):
        outcome = entry["outcome"]
        if outcome in ("ok", "open", "unfinished") or outcome in UNATTRIBUTED:
            continue
        key = (choice_key(entry["skill"], entry["parameters"]), outcome)
        repeats += key in seen
        seen.add(key)
    verdict = run.verdict or {}
    usage = run.report.usage
    return {
        "completed": verdict.get("primary") == "completed",
        "primary": verdict.get("primary"),
        "status": run.report.status,
        "attempts": usage["attempts"]["used"],
        "actuations": sum(run.audit.get("admitted", {}).values()),
        "repeated_failures": repeats,
        "model_calls": usage["model_calls"]["used"],
        "tokens": usage["tokens"]["total"],
    }


def run_grid(
    bodies: Sequence[Body],
    arms: Mapping[str, tuple[str, str]] = OFFLINE_ARMS,
    *,
    model: str = "",
    provider: Any = None,
    progress: Callable[[str], None] | None = None,
) -> list[dict[str, Any]]:
    """Every problem under every arm on every body; one row per run."""
    rows: list[dict[str, Any]] = []
    for body in bodies:
        for case in memory_cases(body.base):
            problem = case.case_id.removeprefix("memory-")
            for arm, (source, memory) in arms.items():
                run = run_arm(body, case, source, memory, model=model, provider=provider)
                row = {"body": body.name, "problem": problem, "arm": arm, **measure(run)}
                rows.append(row)
                if progress is not None:
                    progress(
                        f"{body.name:20} {problem:22} {arm:20} {row['primary']:18} "
                        f"attempts={row['attempts']} actuations={row['actuations']}"
                    )
    return rows


def summarize(rows: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """One line per problem and arm across bodies: how many bodies completed, and the mean
    attempts, actuations and repeated failures."""
    groups: dict[tuple[str, str], list[Mapping[str, Any]]] = {}
    for row in rows:
        groups.setdefault((row["problem"], row["arm"]), []).append(row)
    lines = []
    for (problem, arm), group in groups.items():
        count = len(group)

        def mean(field: str, group: Sequence[Mapping[str, Any]] = group) -> float:
            return round(float(sum(row[field] for row in group)) / len(group), 2)

        lines.append(
            {
                "problem": problem,
                "arm": arm,
                "bodies": count,
                "completed": sum(1 for row in group if row["completed"]),
                "attempts": mean("attempts"),
                "actuations": mean("actuations"),
                "repeated_failures": mean("repeated_failures"),
                "model_calls": mean("model_calls"),
            }
        )
    return lines


def markdown(rows: Sequence[Mapping[str, Any]]) -> str:
    """The summary as one Markdown table per problem."""
    out: list[str] = []
    lines = summarize(rows)
    for problem, (_faults, about) in PROBLEMS.items():
        part = [line for line in lines if line["problem"] == problem]
        if not part:
            continue
        out += [
            f"**{problem}**: {about}.",
            "",
            "| Arm | Completed | Attempts | Actuations | Repeated failures | Model calls |",
            "| --- | --- | --- | --- | --- | --- |",
        ]
        out += [
            f"| {line['arm']} | {line['completed']}/{line['bodies']} | {line['attempts']} | "
            f"{line['actuations']} | {line['repeated_failures']} | {line['model_calls']} |"
            for line in part
        ]
        out.append("")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m uzumaki.memgrid", description=__doc__)
    parser.add_argument(
        "--robot",
        action="append",
        choices=("fixture", "all", *SIM_ROBOTS),
        help="where to run (repeatable; default: fixture, the scripted worlds)",
    )
    parser.add_argument("--planner", choices=("offline", "model"), default="offline")
    parser.add_argument("--out", type=Path, help="directory for grid.json and grid.md")
    add_model_options(parser)
    options = parser.parse_args(argv)
    provider: Any = None
    if options.planner == "model":
        provider = model_provider(options)
        if provider is None:
            return 1
    elif options.record or options.replay:
        parser.error("--record and --replay need --planner model")
    names: list[str] = []
    for robot in options.robot or ["fixture"]:
        names += (
            list(_FIXTURES) if robot == "fixture" else SIM_ROBOTS if robot == "all" else [robot]
        )
    try:
        bodies = [
            fixture_body(name) if name in _FIXTURES else sim_body(name)
            for name in dict.fromkeys(names)
        ]
    except (ImportError, RuntimeError) as error:
        print(f"simulator not available: {error}", file=sys.stderr)
        return 1
    try:
        rows = run_grid(
            bodies,
            MODEL_ARMS if provider is not None else OFFLINE_ARMS,
            model=options.model,
            provider=provider,
            progress=print,
        )
    finally:
        save_exchanges(options, provider)
        report_cost(provider)
    table = markdown(rows)
    print("\n" + table)
    if options.out is not None:
        options.out.mkdir(parents=True, exist_ok=True)
        planner = f"{options.model}+{PROMPT_VERSION}" if provider is not None else "offline"
        document: dict[str, Any] = {"planner": planner, "summary": summarize(rows), "runs": rows}
        meter = meter_of(provider)
        if meter is not None:
            document["model_cost"] = meter.summary()
        (options.out / "grid.json").write_text(json.dumps(document, indent=2) + "\n")
        (options.out / "grid.md").write_text(table + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
