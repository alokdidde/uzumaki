"""Skill generation for any robot (``uzumaki.skillgen``): configuration instead of code.

The generator reads the task's world from the task pack's ``GeneratorCard`` and the body from the
embodiment, so the same session writes skills for every built-in robot and for robots and task
packs that plugins register. Invalid answers are retried with a correction.

Tests that run programs need an admitted platform for the restricted worker; tests on simulated
robots also need the simulator and that robot's assets. Both skip otherwise (``make sim`` and
``make containment`` turn the skips into failures).
"""

import json
import os
import sys
import textwrap
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from generated_programs import ESCAPE, SOLUTIONS, TRANSFER, DemoModel, ScriptedGenerator
from uzumaki import baseline, embodiments, fixture_env, plugins, tasks
from uzumaki.baseline import fixture_environment
from uzumaki.broker import ToolBroker
from uzumaki.budgets import Budgets
from uzumaki.embodiments import EMBODIMENTS, Embodiment, embodiment, register_embodiment
from uzumaki.fixture_env import load_cases
from uzumaki.generator import (
    FETCH_GENERATOR,
    HANDOVER_GENERATOR,
    PICK_PLACE_GENERATOR,
    TRANSFER_BOX,
    GeneratorCard,
    answer_problem,
    build_context,
    generate_skill,
)
from uzumaki.planner import decision_problem
from uzumaki.registry import SkillRegistry
from uzumaki.sandbox import ContainmentUnavailable, RestrictedWorker, admit, probe_platform
from uzumaki.skillgen import listing, load_registry, resolve, skill_set_path
from uzumaki.supervisor import BoundedRun, corrective_request
from uzumaki.tasks import TASKS, TaskMismatch, register_task, task_pack

FIXTURES = Path(__file__).parent / "fixtures"
FIXTURE_CASES = load_cases(FIXTURES / "baseline_cases_v1.json")
SIM_ROBOTS = ("so101", "panda", "aloha", "tidybot", "spot", "g1", "go1", "go1_walk")


def _containment() -> str | None:
    try:
        admit(probe_platform())
    except ContainmentUnavailable as error:
        return str(error)
    return None


UNSUPPORTED = _containment()


@pytest.fixture
def contained() -> None:
    if UNSUPPORTED is None:
        return
    if os.environ.get("UZUMAKI_REQUIRE_CONTAINMENT") == "1":
        pytest.fail(f"containment requested but unavailable: {UNSUPPORTED}")
    pytest.skip(f"unverified platform for the restricted worker: {UNSUPPORTED}")


@pytest.fixture
def registries() -> Iterator[None]:
    """Undo every registration and plugin load a test makes."""
    stores: list[Any] = [
        embodiments._EMBODIMENTS,
        tasks._TASKS,
        baseline._RULE_SELECTORS,
        baseline._DECISION_FIELDS,
        fixture_env._PROTOCOL_TOOLS,
    ]
    saved = [dict(store) for store in stores]
    loaded = set(plugins._loaded)
    yield
    for store, before in zip(stores, saved, strict=True):
        store.clear()
        store.update(before)
    plugins._loaded.clear()
    plugins._loaded.update(loaded)


def no_worker(broker: ToolBroker) -> RestrictedWorker:
    raise AssertionError("a program reached the restricted worker")


def fixture_registry() -> SkillRegistry:
    return load_registry(FIXTURES / "skills_pick_place_v1.json")


# ------------------------------------------------------------------ configuration, not code
def test_every_task_pack_describes_its_world_to_the_generator() -> None:
    for pack in TASKS.values():
        assert pack.generator is not None and pack.specs
        for spec in pack.specs:
            assert spec.protocol == pack.protocol
            assert set(spec.tools) <= set(pack.tools)
            prompt = pack.generator.system_prompt(spec.tools)
            for tool in spec.tools:
                assert f"\n- {tool} " in prompt
            assert "Answer with exactly one fenced code block" in prompt
            assert "cannot change these" in prompt
    assert "giver" in HANDOVER_GENERATOR.system_prompt()
    assert "within_reach" in FETCH_GENERATOR.system_prompt()
    assert "handover" not in PICK_PLACE_GENERATOR.system_prompt()


def test_a_card_must_describe_every_permitted_tool() -> None:
    card = GeneratorCard("intro", {"observe": "{} -> ..."}, "obs", "rules")
    with pytest.raises(ValueError, match="does not describe tools"):
        card.system_prompt({"observe", "teleport"})


def test_robot_card_names_the_effector_of_each_role_and_the_parts_each_tool_moves() -> None:
    aloha = task_pack("handover").bind(embodiment("aloha").robot.body())
    card = aloha.robot_card()
    assert card["roles"] == {"giver": "left_gripper", "taker": "right_gripper"}
    assert card["tool_moves"]["handover"] == ["left", "right"]
    assert card["tool_moves"]["observe"] == []
    go1 = task_pack("pick-place").bind(embodiment("go1").robot.body()).robot_card("on its neck")
    assert go1["roles"] == {"effector": "jaw"}
    assert go1["effectors"]["jaw"]["kind"] == "jaw"
    assert go1["notes"] == "on its neck"
    walking = task_pack("fetch").bind(embodiment("go1_walk").robot.body()).robot_card()
    assert walking["tool_moves"]["go_to"] == ["legs_1", "legs_2", "legs_3", "legs_4"]


def test_the_generator_context_carries_the_robot_as_data() -> None:
    robot = task_pack("pick-place").bind(embodiment("panda").robot.body()).robot_card()
    context = build_context(TRANSFER_BOX, None, robot)
    assert list(context) == ["task_protocol", "robot", "capability"]
    assert context["robot"]["name"] == "panda"
    assert "robot" not in build_context(TRANSFER_BOX, None)


def test_listing_names_every_robot_and_what_it_can_generate() -> None:
    text = listing()
    for name in EMBODIMENTS:
        assert name in text
    assert "handover (handover-box)" in text
    assert "fetch (fetch-box)" in text


def test_resolve_refuses_tasks_the_robot_does_not_declare() -> None:
    with pytest.raises(KeyError, match="does not declare"):
        resolve("fixture-arm", "fetch")
    with pytest.raises(KeyError, match="unknown embodiment"):
        resolve("no-such-robot")
    with pytest.raises(KeyError, match="no capability"):
        resolve("fixture-arm", skill="no-such-skill")


# --------------------------------------------------------------------- corrective retries
def test_answer_problems_say_what_was_wrong() -> None:
    assert answer_problem("```python\ndef run(tools, payload):\n    pass\n```") is None
    assert "no fenced" in str(answer_problem("def run(tools, payload): pass"))
    assert "2 fenced" in str(answer_problem("```python\na\n```\n```python\nb\n```"))
    assert "empty" in str(answer_problem("```python\n  \n```"))
    assert "empty" in str(answer_problem(None))


def test_an_invalid_generator_answer_is_retried_with_the_reason(tmp_path: Path) -> None:
    model = ScriptedGenerator([{"text": "just prose, no code", "usage": {}}, ESCAPE])
    report = generate_skill(
        TRANSFER_BOX,
        fixture_registry(),
        FIXTURE_CASES,
        fixture_environment,
        provider=model,
        model="test-model",
        worker=no_worker,
        max_rounds=1,
    )
    assert report.status == "rounds_exhausted"
    first, retry = model.requests
    assert retry["system"] == first["system"]
    assert retry["messages"][: len(first["messages"])] == first["messages"]
    assistant, correction = retry["messages"][len(first["messages"]) :]
    assert assistant == {"role": "assistant", "content": "just prose, no code"}
    assert correction["role"] == "user"
    assert "no fenced ```python code block" in correction["content"]
    assert report.session.usage["retries"]["used"] == 1


def test_corrective_retries_stay_bounded_by_the_retry_budget() -> None:
    calls: list[dict[str, Any]] = []

    class Prose:
        def request(self, request: dict[str, Any]) -> dict[str, Any]:
            calls.append(request)
            return {"text": "no", "usage": {}}

    budgets = Budgets(
        wall_ms=60_000,
        model_calls=10,
        steps=0,
        retries=2,
        max_output_bytes=4096,
        max_total_output_bytes=65_536,
        attempts=1,
    )
    run = BoundedRun(run_id="r", budgets=budgets, provider=Prose())
    request = {"role": "planner", "messages": [{"role": "user", "content": "q"}]}

    def logic(bounded: BoundedRun) -> str:
        bounded.call_model("planner", request, lambda _: "it said no", corrective_request)
        return "completed"

    report = run.execute(logic)
    assert report.status == "budget_exhausted"
    assert len(calls) == 3  # the first try and two retries
    # Each retry corrects the original request; corrections never pile up.
    assert all(len(call["messages"]) == 3 for call in calls[1:])
    assert calls[2]["messages"][2]["content"].startswith("That answer was rejected")


def test_corrective_request_quotes_a_bounded_answer() -> None:
    request = {"messages": [{"role": "user", "content": "q"}], "system": "s"}
    retry = corrective_request(request, {"text": "x" * 10_000}, "too long")
    assert len(retry["messages"][1]["content"]) == 2000
    assert "too long" in retry["messages"][2]["content"]
    assert request == {"messages": [{"role": "user", "content": "q"}], "system": "s"}
    assert corrective_request(request, {}, "r")["messages"][1]["content"] == "(no text)"


def test_planner_answers_get_specific_reasons() -> None:
    offered = {("pick-box", 1)}
    assert decision_problem('{"action": "abstain", "reason": "r"}', offered) is None
    assert "not one JSON object" in str(decision_problem("I pick the box", offered))
    assert "eligible: pick-box@1" in str(
        decision_problem(
            '{"action": "select", "skill_id": "x", "skill_version": 1, "parameters": {},'
            ' "reason": "r"}',
            offered,
        )
    )
    assert '"action" must be' in str(decision_problem('{"action": "go", "reason": "r"}', offered))


# ------------------------------------------------------------------------------- plugins
PLUGIN = textwrap.dedent(
    '''
    """A test plugin: a hexapod with a mandible, on the scripted fixture world, plus a pack."""
    from types import MappingProxyType

    from uzumaki.embodiments import Embodiment, register_embodiment
    from uzumaki.robots import Camera, Gripper, Legs, Neck, Robot, Torso
    from uzumaki.generator import capability
    from uzumaki.tasks import PICK_PLACE, TaskPack, register_task

    HEXAPOD = Robot(
        "hexapod",
        body=Torso(),
        legs=Legs(tuple((f"coxa_{i}", f"femur_{i}") for i in range(6)), on="body"),
        neck=Neck(("neck_yaw", "neck_pitch"), on="body"),
        mandible=Gripper(("mandible",), on="neck", kind="jaw"),
        eye=Camera(site="eye", on="body"),
    )
    register_embodiment(
        Embodiment(
            "hexapod-test",
            HEXAPOD,
            "fixture",
            "a hexapod on the scripted fixture world",
            ("pick-place",),
            "uzumaki.embodiments:FixtureAdapter",
            notes="grips with a mandible on a short neck",
        )
    )
    MOVE = capability(
        "move-box",
        "Move the box to the observed target pose and release it there.",
        protocol="tabletop-move-v1",
        tools=("observe", "pick", "place", "abort"),
        applies_when="Box on the table or held, target declared, both poses fresh.",
    )
    register_task(
        TaskPack(
            name="tabletop-move",
            protocol="tabletop-move-v1",
            about="pick-place's world under a protocol of its own",
            requires=PICK_PLACE.requires,
            tools=MappingProxyType(dict(PICK_PLACE.tools)),
            tool_version=PICK_PLACE.tool_version,
            card=PICK_PLACE.card,
            specs=(MOVE,),
            generator=PICK_PLACE.generator,
        )
    )
    '''
)


@pytest.fixture
def plugin(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registries: None) -> str:
    (tmp_path / "hexapod_plugin.py").write_text(PLUGIN, encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.setenv("UZUMAKI_PLUGINS", "hexapod_plugin")
    yield "hexapod_plugin"
    sys.modules.pop("hexapod_plugin", None)


def test_a_plugin_adds_a_robot_and_a_task_pack_without_core_edits(plugin: str) -> None:
    assert "hexapod-test" not in EMBODIMENTS
    hexapod = embodiment("hexapod-test")  # an unknown name loads the plugins
    assert hexapod.backend == "fixture"
    assert plugin in plugins._loaded
    assert task_pack("tabletop-move").generator is PICK_PLACE_GENERATOR
    setup = resolve("hexapod-test")
    assert setup.robot["roles"] == {"effector": "mandible"}
    assert setup.robot["notes"] == "grips with a mandible on a short neck"


def test_a_plugin_task_pack_brings_its_own_protocol(contained: None, plugin: str) -> None:
    """A pack on a new protocol registers it with the driver; the generator then writes and the
    evaluator judges skills for it, with no core edits (here on the fixture world)."""
    pack = task_pack("tabletop-move")
    assert baseline.PROTOCOL_TOOLS["tabletop-move-v1"] == ("observe", "pick", "place", "abort")
    assert baseline.RULE_SELECTORS["tabletop-move-v1"][0] == baseline.NO_RULE_SELECTOR_ID
    report = generate_skill(
        pack.spec(),
        SkillRegistry(pack.tool_catalog),
        FIXTURE_CASES,
        fixture_environment,
        provider=ScriptedGenerator([TRANSFER]),
        model="test-model",
        card=pack.generator,
    )
    assert report.status == "accepted"
    assert report.accepted is not None and report.accepted.skill == "move-box@1"


def test_registration_refuses_duplicates_and_broken_entries(registries: None) -> None:
    so101 = EMBODIMENTS["so101"]
    with pytest.raises(ValueError, match="already registered"):
        register_embodiment(so101)
    with pytest.raises(ValueError, match="already registered"):
        register_embodiment(so101, replace=True)  # built-ins are never replaced
    with pytest.raises(ValueError, match="module:attribute"):
        register_embodiment(Embodiment("x", so101.robot, "b", "about", ("pick-place",), "nope"))
    with pytest.raises(ValueError, match="already registered"):
        register_task(TASKS["fetch"])
    with pytest.raises(TypeError):
        register_task("fetch")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="registered differently"):
        baseline.register_protocol("fetch-v1", tools=("observe",), decision_fields=())


def test_a_broken_plugin_is_reported_by_name(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, registries: None
) -> None:
    (tmp_path / "broken_plugin.py").write_text("raise RuntimeError('boom')\n", encoding="utf-8")
    monkeypatch.syspath_prepend(str(tmp_path))
    with pytest.raises(plugins.PluginError, match="broken_plugin.*boom"):
        plugins.load_plugins(["broken_plugin"])
    sys.modules.pop("broken_plugin", None)


def test_a_plugin_robot_gets_a_generated_skill_from_the_command_line(
    contained: None, plugin: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``python -m uzumaki.skillgen`` on a robot only a plugin knows: the scripted model writes
    one program; it passes the development cases and the frozen confirmation cases."""
    from uzumaki import backends, skillgen

    model = ScriptedGenerator([TRANSFER])
    monkeypatch.setattr(backends, "AnthropicProvider", lambda **_: model)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    out = tmp_path / "out"
    argv = ["--embodiment", "hexapod-test", "--out", str(out), "--provider", "anthropic"]
    assert skillgen.main([*argv, "--development", "5"]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["identity"]["embodiment"] == "hexapod-test"
    assert summary["generation"]["accepted"] == "transfer-box@1"
    assert [row["case_id"] for row in summary["confirmation"]] == [
        case.case_id for case in FIXTURE_CASES[5:]
    ]
    context = model.requests[0]["messages"][0]["content"]
    assert '"name": "hexapod"' in context and "mandible" in context
    assert (out / "model-provenance.json").exists()


# ------------------------------------------------------------------- every simulated robot
def _sim_setup(name: str) -> Any:
    try:
        return resolve(name)
    except ImportError as error:
        problem = f"simulator requirements are not installed: {error}"
    except Exception as error:  # SimUnavailable: assets missing
        problem = str(error)
    if os.environ.get("UZUMAKI_REQUIRE_SIM") == "1":
        pytest.fail(f"simulation requested but unavailable: {problem}")
    pytest.skip(problem)


@pytest.mark.parametrize("name", SIM_ROBOTS)
def test_the_generator_writes_a_skill_for_every_simulated_robot(contained: None, name: str) -> None:
    """The same session on each body, configured only by the embodiment name: the pack's
    solution program passes the first four development cases (the nominal case and three
    faults, the robot's own fault among them for ALOHA and the mobile robots)."""
    setup = _sim_setup(name)
    cases = setup.adapter.cases(setup.pack.name)[:4]
    model = ScriptedGenerator([SOLUTIONS[setup.pack.name]])
    report = generate_skill(
        setup.spec,
        load_registry(skill_set_path(setup.pack), setup.pack.tool_catalog),
        cases,
        setup.environment(),
        provider=model,
        model="test-model",
        card=setup.pack.generator,
        robot=setup.robot,
    )
    assert report.status == "accepted", [r.feedback() for r in report.programs[0].results]
    assert report.accepted is not None and report.accepted.skill == f"{setup.spec.skill_id}@1"
    request = model.requests[0]
    assert request["system"] == setup.pack.generator.system_prompt(setup.spec.tools)
    assert f'"name": "{setup.binding.body.name}"' in request["messages"][0]["content"]


def test_one_command_demo_closes_the_loop_on_aloha(
    contained: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``python -m uzumaki.sim.demo --embodiment aloha``: without the handover skills the planner
    abstains, the generator writes ``handover-box``, it is confirmed, promoted and then chosen."""
    setup = _sim_setup("aloha")
    from uzumaki import backends
    from uzumaki.promotion import load_library
    from uzumaki.sim import demo

    model = DemoModel([SOLUTIONS["handover"]], "handover-box")
    monkeypatch.setattr(backends, "AnthropicProvider", lambda **_: model)
    monkeypatch.setenv("ANTHROPIC_API_KEY", "not-a-key")
    out = tmp_path / "demo"
    argv = ["--embodiment", "aloha", "--out", str(out), "--provider", "anthropic"]
    assert demo.main(argv) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["identity"]["task_pack"] == "handover"
    assert summary["task"] == setup.adapter.cases("handover")[19].case_id
    assert summary["before"]["primary"] == "abstained"
    assert summary["generation"]["accepted"] == "handover-box@1"
    assert all(row["passed"] for row in summary["confirmation"])
    assert summary["after"]["decisions"][0]["skill_id"] == "handover-box"
    assert summary["result"] == "completed"
    registry, bodies = load_library(out / "library", tools=setup.pack.tool_catalog)
    assert registry.state("handover-box", 1) == "validated"
    assert list(bodies) == ["handover-box@1"]


def test_a_body_without_the_task_capabilities_is_refused() -> None:
    with pytest.raises(TaskMismatch):
        task_pack("fetch").bind(embodiment("so101").robot.body())
