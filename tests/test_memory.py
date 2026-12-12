"""Planner memory strategies (``uzumaki.memory``) and the memory grid (``uzumaki.memgrid``).

Without memory a decision source that sees an unchanged scene repeats its choice. These tests
run the memory-sensitive cases in the scripted worlds: the ledger must come from the evidence
alone, replay must rebuild it, the guard must stop repeats without a model, and no strategy may
change a run that uses none.
"""

import copy
import dataclasses
import json
from pathlib import Path
from typing import Any

import pytest

from model_fakes import answer, context_of
from uzumaki import memgrid
from uzumaki.baseline import (
    BASELINE_SKILL_BODIES,
    MODEL_BUDGETS,
    RULE_SELECTORS,
    CaseRun,
    fixture_environment,
    replay_case,
    run_case,
)
from uzumaki.fixture_env import (
    TASK_PROTOCOL,
    CaseError,
    FixtureCase,
    FixtureClock,
    FixtureWorld,
    load_cases,
    parse_case,
)
from uzumaki.memory import (
    GUARD_LIMIT,
    LEDGER_SELECTOR_SUFFIX,
    MEMORY_ENV,
    PROBLEMS,
    LedgerSelector,
    NoMemory,
    configured,
    ledger_from_events,
    memory_cases,
    register_strategy,
    resolve,
)
from uzumaki.planner import MEMORY_RULES, PROMPT_VERSION, SYSTEM_PROMPT, ModelPlanner
from uzumaki.registry import RegistrySnapshot, load_snapshot
from uzumaki.replay import ReplayDivergence
from uzumaki.tasks import FETCH, HANDOVER, PICK_PLACE, default_memory

REPO = Path(__file__).parent.parent
FIXTURES = Path(__file__).parent / "fixtures"
FROZEN = load_cases(FIXTURES / "baseline_cases_v1.json")
NOMINAL = next(case for case in FROZEN if case.case_id == "nominal")
CASES = {case.case_id.removeprefix("memory-"): case for case in memory_cases(NOMINAL)}
MODEL = "anthropic/claude-sonnet-5.5"
RULE_ID = RULE_SELECTORS[TASK_PROTOCOL][0]


@pytest.fixture(scope="module")
def snapshot() -> RegistrySnapshot:
    return load_snapshot(FIXTURES / "skills_pick_place_v1.json")


def run_rule(snapshot: RegistrySnapshot, case: FixtureCase, memory: str | None = None) -> CaseRun:
    return run_case(case, snapshot, fixture_environment, memory=memory)


def run_reader(snapshot: RegistrySnapshot, case: FixtureCase, memory: str) -> CaseRun:
    schemas = {skill.label: skill.inputs for skill in snapshot.eligible(TASK_PROTOCOL)}
    return run_case(
        case,
        snapshot,
        fixture_environment,
        selector=LedgerSelector(RULE_SELECTORS[TASK_PROTOCOL][1](), schemas),
        planner_id=RULE_ID + LEDGER_SELECTOR_SUFFIX,
        memory=memory,
    )


def primary(run: CaseRun) -> str:
    assert run.verdict is not None
    return str(run.verdict["primary"])


def outputs(run: CaseRun) -> list[dict[str, Any]]:
    return [e["data"]["output"] for e in run.bundle["events"] if e["kind"] == "decision"]


# ------------------------------------------------------------------------------ the ledger
def test_ledger_is_derived_from_the_evidence_events(snapshot: RegistrySnapshot) -> None:
    run = run_rule(snapshot, CASES["transient"])
    ledger = ledger_from_events(run.bundle["events"])
    assert [(e["attempt"], e["skill"], e["outcome"]) for e in ledger] == [
        (1, "pick-box@1", "misgrasp"),
        (2, "pick-box@1", "ok"),
        (2, "place-box@1", "ok"),
    ]
    assert ledger[0]["parameters"] == outputs(run)[0]["parameters"]
    assert ledger[0]["decision"] == "d1"
    # Only what the harness saw from the skill: nothing the evaluator keeps to itself.
    assert set(ledger[0]) == {"attempt", "decision", "skill", "parameters", "outcome"}


def test_no_memory_changes_nothing(snapshot: RegistrySnapshot) -> None:
    plain = run_case(CASES["transient"], snapshot, fixture_environment)
    none = run_rule(snapshot, CASES["transient"], "none")
    assert plain.bundle == none.bundle
    assert plain.bundle["manifest"]["model_versions"] == {"planner": RULE_ID}


class _Listening:
    """A decision source of one's own (as a head-only decision model is plugged in): it wraps
    the rule selector and keeps the requests it was given."""

    def __init__(self) -> None:
        self.inner, self.requests = RULE_SELECTORS[TASK_PROTOCOL][1](), []

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(copy.deepcopy(request))
        return self.inner.decide(decision_id, role, request)


def test_own_decision_source_is_sent_no_history_unless_asked(
    snapshot: RegistrySnapshot, monkeypatch: pytest.MonkeyPatch
) -> None:
    # The pack default and the environment setting apply to the command line's model planner
    # only: a decision source passed in code gets the plain request until memory= names one.
    monkeypatch.setenv(MEMORY_ENV, "ledger")
    source = _Listening()
    run = run_case(CASES["transient"], snapshot, fixture_environment, selector=source)
    assert primary(run) == "completed"
    assert all("episode" not in request for request in source.requests)
    assert run.bundle["manifest"]["model_versions"] == {"planner": RULE_ID}
    asked = _Listening()
    run_case(CASES["transient"], snapshot, fixture_environment, selector=asked, memory="ledger")
    assert "episode" in asked.requests[-1]


def test_strategy_is_part_of_the_recorded_planner_identity(snapshot: RegistrySnapshot) -> None:
    run = run_rule(snapshot, CASES["transient"], "ledger+guard")
    assert run.bundle["manifest"]["model_versions"] == {"planner": f"{RULE_ID}+memory.ledger+guard"}


# ------------------------------------------------------------------- memory-sensitive cases
def test_memoryless_selector_repeats_a_choice_that_cannot_work(snapshot: RegistrySnapshot) -> None:
    run = run_rule(snapshot, CASES["persistent-parameter"])
    assert primary(run) == "budget_exhausted"
    places = [o for o in outputs(run) if o["skill_id"] == "place-box"]
    assert [o["parameters"] for o in places] == [{"approach": "vertical"}] * 3
    assert run.audit["admitted"] == {"pick": 1, "place": 3, "abort": 0}


def test_ledger_reader_changes_the_parameter_and_completes(snapshot: RegistrySnapshot) -> None:
    run = run_reader(snapshot, CASES["persistent-parameter"], "ledger")
    assert primary(run) == "completed"
    places = [o["parameters"]["approach"] for o in outputs(run) if o["skill_id"] == "place-box"]
    assert places == ["vertical", "angled"]
    assert run.report.usage["attempts"]["used"] == 2


def test_guard_stops_the_third_identical_try_without_a_model(snapshot: RegistrySnapshot) -> None:
    unguarded = run_rule(snapshot, CASES["impossible"])
    guarded = run_rule(snapshot, CASES["impossible"], "guard")
    assert unguarded.audit["admitted"]["pick"] == 3 and primary(unguarded) == "budget_exhausted"
    assert guarded.audit["admitted"]["pick"] == GUARD_LIMIT
    assert guarded.report.status == "abstained" and primary(guarded) == "misgrasp"
    # The refused choice stays on record: three decisions, two actuations.
    assert len(outputs(guarded)) == 3


def test_guard_costs_a_case_that_needs_a_third_identical_try(snapshot: RegistrySnapshot) -> None:
    assert primary(run_rule(snapshot, CASES["transient-twice"])) == "completed"
    assert primary(run_rule(snapshot, CASES["transient-twice"], "guard")) == "misgrasp"


def test_one_transient_failure_is_retried_under_every_strategy(snapshot: RegistrySnapshot) -> None:
    for memory in ("none", "guard", "ledger", "ledger+guard", "ledger-blind"):
        assert primary(run_rule(snapshot, CASES["transient"], memory)) == "completed"
        assert primary(run_reader(snapshot, CASES["transient"], memory)) == "completed"


def test_failing_place_keeps_the_object_held_and_the_scene_unchanged() -> None:
    world = FixtureWorld(CASES["persistent-parameter"], FixtureClock())
    seen = world.observe({})
    pose = seen["object_pose_estimate"]
    grasp = {"observation_id": seen["observation_id"], "grasp_height_m": 0.02}
    assert world.pick({**grasp, **pose})["status"] == "ok"
    before = world.observe({})
    target = {"observation_id": before["observation_id"], **before["target_pose"]}
    reply = world.place({**target, "approach": "vertical"})
    assert reply["status"] == "error" and reply["reason"] == "placement_failure"
    after = world.observe({})
    assert world.held and after["gripper_state"] == before["gripper_state"] == "holding"
    retry = {"observation_id": after["observation_id"], **after["target_pose"]}
    assert world.place({**retry, "approach": "angled"})["status"] == "ok"


def test_fault_is_validated_in_case_files() -> None:
    entry = {
        "case_id": "x",
        "geometry": "g",
        "box_size_m": 0.03,
        "initial_xy_m": [0.0, 0.0],
        "initial_yaw_deg": 0.0,
        "target_xy_m": [0.1, 0.1],
        "faults": {
            "misgrasp_picks": 0,
            "stale_observes": [],
            "crash_on_call": None,
            "withdraw_goal_after_call": None,
            "failing_place_approaches": ["vertical"],
        },
        "expected": dict(NOMINAL.expected),
    }
    assert parse_case(entry).failing_place_approaches == ("vertical",)
    entry["faults"]["failing_place_approaches"] = ["sideways"]
    with pytest.raises(CaseError):
        parse_case(entry)


# ---------------------------------------------------------------------------------- replay
@pytest.mark.parametrize("problem", sorted(PROBLEMS))
def test_replay_rebuilds_the_ledger(snapshot: RegistrySnapshot, problem: str) -> None:
    run = run_reader(snapshot, CASES[problem], "ledger+guard")
    report = replay_case(
        copy.deepcopy(run.bundle),
        snapshot,
        planner_id=RULE_ID + LEDGER_SELECTOR_SUFFIX,
        memory="ledger+guard",
    )
    assert report.matches, report.differences


def test_replay_with_another_strategy_does_not_pass(snapshot: RegistrySnapshot) -> None:
    run = run_reader(snapshot, CASES["persistent-parameter"], "ledger")
    try:
        report = replay_case(
            copy.deepcopy(run.bundle), snapshot, planner_id=RULE_ID + LEDGER_SELECTOR_SUFFIX
        )
    except (ReplayDivergence, ValueError):
        return
    assert not report.matches


# ---------------------------------------------------------------------------- model planner
class ScriptedModel:
    """Places vertically until the ledger shows that failed, like a model that reads it;
    ``stubborn`` ignores the ledger."""

    def __init__(self, stubborn: bool = False) -> None:
        self.stubborn = stubborn
        self.requests: list[dict[str, Any]] = []

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        context = context_of(request)
        if context["observation"]["gripper_state"] != "holding":
            height = context["observation"]["target_pose"]["z_m"]
            return answer(
                {"action": "select", "skill_id": "pick-box", "skill_version": 1,
                 "parameters": {"grasp_height_m": height}, "reason": "not held"}
            )  # fmt: skip
        failed = context.get("episode", {}).get("repeated_failures", [])
        corrected = any(m["role"] == "assistant" for m in request["messages"])
        approach = "angled" if (failed and not self.stubborn) or corrected else "vertical"
        return answer(
            {"action": "select", "skill_id": "place-box", "skill_version": 1,
             "parameters": {"approach": approach}, "reason": "holding"}
        )  # fmt: skip


def run_model(snapshot: RegistrySnapshot, case: FixtureCase, model: Any, memory: str) -> CaseRun:
    planner = ModelPlanner(snapshot, MODEL, frozenset(BASELINE_SKILL_BODIES))
    return run_case(
        case,
        snapshot,
        fixture_environment,
        selector=planner,
        planner_id=planner.model_version,
        budgets=MODEL_BUDGETS,
        provider=model,
        memory=memory,
    )


def test_model_planner_sees_the_episode_and_uses_it(snapshot: RegistrySnapshot) -> None:
    model = ScriptedModel()
    run = run_model(snapshot, CASES["persistent-parameter"], model, "ledger")
    assert primary(run) == "completed" and run.report.usage["attempts"]["used"] == 2
    first, last = model.requests[0], model.requests[-1]
    assert first["system"] == SYSTEM_PROMPT + MEMORY_RULES
    episode = context_of(last)["episode"]
    assert '"episode"' not in last["messages"][0]["content"]  # it changes: after the prefix
    assert episode["memory"] == "ledger" and episode["attempt"] == 2
    assert episode["attempts_left"] == 1 and episode["blocked"] == []
    assert episode["repeated_failures"] == [
        {
            "skill": "place-box@1",
            "parameters": {"approach": "vertical"},
            "outcome": "placement_failure",
            "count": 1,
        }
    ]
    assert run.bundle["manifest"]["model_versions"] == {
        "planner": f"{MODEL}+{PROMPT_VERSION}+memory.ledger"
    }
    report = replay_case(
        copy.deepcopy(run.bundle),
        snapshot,
        planner_id=f"{MODEL}+{PROMPT_VERSION}",
        budgets=MODEL_BUDGETS,
        memory="ledger",
    )
    assert report.matches, report.differences


def test_model_planner_without_memory_gets_the_unchanged_request(
    snapshot: RegistrySnapshot,
) -> None:
    model = ScriptedModel()
    run = run_model(snapshot, CASES["persistent-parameter"], model, "none")
    assert primary(run) == "budget_exhausted"
    assert all(request["system"] == SYSTEM_PROMPT for request in model.requests)
    assert all("episode" not in context_of(request) for request in model.requests)


def test_blind_ledger_withholds_every_outcome(snapshot: RegistrySnapshot) -> None:
    model = ScriptedModel()
    run = run_model(snapshot, CASES["persistent-parameter"], model, "ledger-blind")
    assert primary(run) == "budget_exhausted"
    episode = context_of(model.requests[-1])["episode"]
    assert episode["repeated_failures"] == []
    assert {entry["outcome"] for entry in episode["history"]} == {"withheld"}
    assert "placement_failure" not in json.dumps(model.requests[-1])


def test_blocked_choice_gets_a_corrective_retry(snapshot: RegistrySnapshot) -> None:
    model = ScriptedModel(stubborn=True)
    run = run_model(snapshot, CASES["persistent-parameter"], model, "ledger+guard")
    assert primary(run) == "completed"
    retry = next(
        request
        for request in model.requests
        if any(m["role"] == "assistant" for m in request["messages"])
    )
    assert 'listed under "blocked"' in retry["messages"][-1]["content"]
    blocked = context_of(retry)["episode"]["blocked"]
    assert [(b["skill"], b["parameters"]) for b in blocked] == [
        ("place-box@1", {"approach": "vertical"})
    ]
    assert run.audit["admitted"]["place"] == 3  # two failed, then the corrected one


# ----------------------------------------------------------------------------- the setting
def test_resolve_stacks_and_rejects_unknown_names() -> None:
    assert resolve(None).name == resolve("none").name == "none"
    assert resolve("ledger+guard").name == "ledger+guard"
    assert resolve("none+guard").name == "guard"
    for bad in ("ledgers", "ledger+ledger", ""):
        with pytest.raises(ValueError, match="unknown memory strategy"):
            resolve(bad)


def test_setting_order_is_option_then_environment_then_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(MEMORY_ENV, raising=False)
    assert configured(None) == "none" and configured(None, "ledger") == "ledger"
    monkeypatch.setenv(MEMORY_ENV, "guard")
    assert configured(None, "ledger") == "guard"
    assert configured("ledger+guard", "ledger") == "ledger+guard"


def test_task_packs_declare_a_default() -> None:
    for pack in (PICK_PLACE, HANDOVER, FETCH):
        assert resolve(pack.memory).name == pack.memory == default_memory(pack.protocol)
    assert default_memory("unknown-v1") == "none"
    assert dataclasses.replace(PICK_PLACE, memory="guard").memory == "guard"


def test_a_plugin_can_register_a_strategy(snapshot: RegistrySnapshot) -> None:
    class Shout(NoMemory):
        name = "shout-test"

        def context(self, episode: Any) -> dict[str, Any] | None:
            return {"note": f"{len(episode.ledger)} choices so far"}

    register_strategy("shout-test", Shout)
    with pytest.raises(ValueError, match="already registered"):
        register_strategy("shout-test", Shout)
    with pytest.raises(ValueError, match="lower-case"):
        register_strategy("Shout", Shout)
    seen: list[dict[str, Any]] = []

    class Spy:
        def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
            seen.append(request)
            return {"action": "abstain", "reason": "spy"}

    run_case(NOMINAL, snapshot, fixture_environment, selector=Spy(), memory="shout-test+guard")
    assert seen[0]["episode"] == {
        "memory": "shout-test+guard",
        "note": "0 choices so far",
        "attempt": 1,
        "attempts_left": 2,
        "blocked": [],
    }


# -------------------------------------------------------------------------------- the grid
def test_grid_on_the_scripted_worlds(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)
    bodies = [memgrid.fixture_body(name) for name in memgrid._FIXTURES]
    lines = {(s["problem"], s["arm"]): s for s in memgrid.summarize(memgrid.run_grid(bodies))}
    completed = {key: line["completed"] for key, line in lines.items()}
    for arm in memgrid.OFFLINE_ARMS:
        assert completed[("transient", arm)] == 3
        assert completed[("impossible", arm)] == 0
    assert completed[("persistent-parameter", "memoryless")] == 0
    assert completed[("persistent-parameter", "guard")] == 0
    assert completed[("persistent-parameter", "ledger")] == 3
    assert completed[("persistent-parameter", "ledger+guard")] == 3
    assert completed[("transient-twice", "memoryless")] == 3
    assert completed[("transient-twice", "guard")] == 0
    # Stopping early: the guard saves an actuation where nothing can work.
    impossible = {arm: lines[("impossible", arm)]["actuations"] for arm in memgrid.OFFLINE_ARMS}
    assert impossible["guard"] < impossible["memoryless"]
    assert lines[("persistent-parameter", "ledger")]["repeated_failures"] == 0


def test_grid_command_writes_its_tables(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.chdir(REPO)
    assert memgrid.main(["--out", str(tmp_path)]) == 0
    document = json.loads((tmp_path / "grid.json").read_text())
    assert document["planner"] == "offline"
    assert len(document["runs"]) == 3 * len(PROBLEMS) * len(memgrid.OFFLINE_ARMS)
    table = (tmp_path / "grid.md").read_text()
    assert "**persistent-parameter**" in table and "| ledger | 3/3 |" in table
    assert "fixture-fetch" in capsys.readouterr().out
