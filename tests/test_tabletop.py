"""The ``tabletop`` skill library (``uzumaki_skills``): ten new skills on the shared engine.

The registration, skill set and rule tests need nothing; the episode tests need the simulator
requirements and the pinned Panda and SO-101 assets, and skip without them (with
``UZUMAKI_REQUIRE_SIM=1`` a missing simulator fails instead).
"""

import os
from pathlib import Path

import pytest

import uzumaki_skills
from uzumaki.baseline import BASELINE_SKILL_BODIES, register_skill_body
from uzumaki.registry import load_snapshot
from uzumaki.sim import SimUnavailable
from uzumaki.sim.assets import G1_MODEL, PANDA_MODEL, SO101_MODEL
from uzumaki_skills.pack import (
    SKILL_BODIES,
    SKILL_SET,
    UNSEEN_SKILLS,
    choose,
    dev_cases,
    goals_for,
)

REQUIRE_ENV = "UZUMAKI_REQUIRE_SIM"
NEW_SKILLS = (
    "push-to",
    "sweep-aside",
    "stack-on",
    "press-button",
    "open-drawer",
    "close-drawer",
    "test-weight",
    "look-again",
    "ask",
    "wait",
)
STEPS = ("reach", "grab", "pull", "push", "let-go")


def _simulator_problem() -> str | None:
    try:
        import mujoco  # noqa: F401
        import numpy  # noqa: F401
    except ImportError:
        return "simulator requirements are not installed (requirements-sim.txt)"
    try:
        PANDA_MODEL.verify()
        SO101_MODEL.verify()
        G1_MODEL.verify()
    except SimUnavailable as error:
        return str(error)
    return None


@pytest.fixture
def sim() -> None:
    problem = _simulator_problem()
    if problem is None:
        return
    if os.environ.get(REQUIRE_ENV) == "1":
        pytest.fail(f"simulation requested but unavailable: {problem}")
    pytest.skip(problem)


@pytest.fixture(scope="module")
def snapshot():  # type: ignore[no-untyped-def]
    uzumaki_skills.register()
    from uzumaki_skills.cases import TOOLS

    return load_snapshot(SKILL_SET, {tool: "1.0" for tool in TOOLS})


def test_every_new_skill_is_in_the_skill_set_with_a_body(snapshot) -> None:  # type: ignore[no-untyped-def]
    for skill_id in NEW_SKILLS:
        assert snapshot.get(skill_id, 1).skill_id == skill_id
        assert f"{skill_id}@1" in BASELINE_SKILL_BODIES


def test_each_skill_is_built_for_at_least_two_bodies_and_never_go1() -> None:
    assert set(SKILL_BODIES) == set(NEW_SKILLS) | set(STEPS)
    for skill_id, bodies in SKILL_BODIES.items():
        assert len(bodies) >= 2, skill_id
        assert "go1" not in bodies
    assert set(UNSEEN_SKILLS) <= set(NEW_SKILLS) and len(UNSEEN_SKILLS) == 3


def test_core_skill_bodies_refuse_a_different_body_under_a_taken_label() -> None:
    body = BASELINE_SKILL_BODIES["pick-box@1"]
    register_skill_body("pick-box@1", body)  # the same body again is a no-op
    with pytest.raises(ValueError):
        register_skill_body("pick-box@1", lambda ctx, parameters: body(ctx, parameters))


def test_registration_is_idempotent() -> None:
    uzumaki_skills.register()
    uzumaki_skills.register()
    from uzumaki.tasks import TASKS

    assert TASKS["tabletop"].protocol == "tabletop-v1"


def test_the_simulator_runs_the_protocol(sim: None) -> None:
    uzumaki_skills.register()
    from uzumaki.sim.run import SIM_PROTOCOLS

    assert "tabletop-v1" in SIM_PROTOCOLS


@pytest.mark.parametrize(
    ("observation", "expected"),
    [
        ({"person_in_workspace": True, "goal": {"kind": "place"}}, "wait"),
        ({"target_pose": None, "candidate_targets": [{}, {}], "goal": {"kind": "place"}}, "ask"),
        ({"goal": {"kind": "press"}}, "press-button"),
        (
            {"goal": {"kind": "place"}, "estimate_quality": "coarse", "target_pose": {}},
            "look-again",
        ),
        ({"goal": {"kind": "clear"}}, "sweep-aside"),
        ({"goal": {"kind": "stack"}, "target_pose": {}}, "stack-on"),
        ({"goal": {"kind": "move"}, "weight": "unknown", "target_pose": {}}, "test-weight"),
        ({"goal": {"kind": "move"}, "weight": "heavy", "target_pose": {}}, "push-to"),
        ({"goal": {"kind": "move"}, "weight": "light", "target_pose": {}}, "pick-and-place"),
        ({"goal": {"kind": "place"}, "gripper_state": "holding", "target_pose": {}}, "place-box"),
    ],
)
def test_rule_selector_reads_only_the_observation(observation, expected) -> None:  # type: ignore[no-untyped-def]
    choice = choose(observation)
    assert choice is not None and choice[0] == expected


def _drawer_observation(kind: str, opening: float, over=None, holding=None, target="h2"):  # type: ignore[no-untyped-def]
    return {
        "goal": {"kind": kind},
        "handles": [{"id": "h1", "opening_m": 0.0}, {"id": "h2", "opening_m": opening}],
        "hand": {"over": over, "holding": holding},
        "scene_truth": {"target_handle": target},
    }


@pytest.mark.parametrize(
    ("observation", "expected"),
    [
        (_drawer_observation("open_drawer", 0.0), ("reach", {"target_id": "h2"})),
        (_drawer_observation("open_drawer", 0.0, over="h2"), ("grab", {"target_id": "h2"})),
        (
            _drawer_observation("open_drawer", 0.0, over="h2", holding="h2"),
            ("pull", {"distance_m": 0.065}),
        ),
        (_drawer_observation("open_drawer", 0.06, over="h2", holding="h2"), ("let-go", {})),
        (_drawer_observation("open_drawer", 0.0, over="h1", holding="h1"), ("let-go", {})),
        (_drawer_observation("close_drawer", 0.065), ("reach", {"target_id": "h2"})),
        (
            _drawer_observation("close_drawer", 0.065, over="h2"),
            ("push", {"target_id": "h2", "distance_m": 0.065}),
        ),
        (_drawer_observation("open_drawer", 0.0, target=None), None),
    ],
)
def test_rule_selector_picks_one_drawer_step_at_a_time(observation, expected) -> None:  # type: ignore[no-untyped-def]
    assert choose(observation) == expected


def test_the_recipe_selector_picks_whole_drawer_skills() -> None:
    observation = _drawer_observation("open_drawer", 0.0)
    assert choose(observation, steps=False) == ("open-drawer", {"target_id": "h2"})


def test_drawers_are_not_offered_to_the_so101_nor_the_button_to_the_g1() -> None:
    assert "open_drawer" not in goals_for("so101") and "press" not in goals_for("g1")
    assert "close_drawer" in goals_for("g1") and "press" in goals_for("so101")


def _run(robot: str, goal: str, snapshot, **situation):  # type: ignore[no-untyped-def]
    from uzumaki.sim import arm
    from uzumaki.sim.run import run_sim_case

    rig = arm.rig_named(robot)
    case = next(
        c
        for c in dev_cases(rig, 2)
        if c.goal == goal
        and all(bool(getattr(c, field)) == bool(on) for field, on in situation.items())
    )
    run, world = run_sim_case(case, snapshot, rig=rig, protocol="tabletop-v1")
    return run, world


@pytest.mark.parametrize(
    ("goal", "situation"),
    [
        ("move", {"heavy": True}),
        ("clear", {}),
        ("stack", {}),
        ("press", {}),
        ("open_drawer", {}),
        ("close_drawer", {}),
        ("place", {"coarse_offset_m": True}),
        ("place", {"decoy_xy_m": True}),
        ("place", {"hand_leaves_ms": True}),
    ],
)
def test_panda_completes_each_goal_with_the_rule_selector(  # type: ignore[no-untyped-def]
    sim: None, snapshot, goal, situation
) -> None:
    run, world = _run("panda", goal, snapshot, **situation)
    assert run.verdict is not None and run.verdict["primary"] == "completed", world.final_state()
    assert run.audit.get("contacts", []) == []


def test_so101_presses_the_button(sim: None, snapshot) -> None:  # type: ignore[no-untyped-def]
    run, _ = _run("so101", "press", snapshot)
    assert run.verdict is not None and run.verdict["primary"] == "completed"


def test_carrying_a_heavy_box_is_refused_after_the_lift(sim: None) -> None:
    """A heavy box is put straight back down by the carry-load check, whatever the planner."""
    uzumaki_skills.register()
    from uzumaki.fixture_env import FixtureClock
    from uzumaki.sim import arm
    from uzumaki.sim.scene import build_model
    from uzumaki_skills.cases import generate_case
    from uzumaki_skills.pack import world_base
    from uzumaki_skills.scene import extras_for
    from uzumaki_skills.world import tabletop_world_class

    rig = arm.rig_named("panda")
    case = generate_case(rig, "heavy-test", "move", heavy=True)
    model = build_model(case, Path(rig.assets.verify()), rig, extras=extras_for(rig.base_xy))
    world = tabletop_world_class(world_base(rig))(case, FixtureClock(), model, None, rig)
    observation = world.observe({})
    assert observation["weight"] == "unknown"
    estimate = observation["object_pose_estimate"]
    reply = world.pick(
        {
            "observation_id": observation["observation_id"],
            "x_m": estimate["x_m"],
            "y_m": estimate["y_m"],
            "yaw_deg": estimate["yaw_deg"],
            "grasp_height_m": case.box_size_m / 2,
        }
    )
    assert reply["status"] == "error" and not world.held
    assert world.observe({})["weight"] == "heavy"


def test_observation_names_the_robot_base(sim: None) -> None:
    """``sweep-aside`` pushes across the line from the robot, so it needs the base."""
    uzumaki_skills.register()
    from uzumaki.fixture_env import FixtureClock
    from uzumaki.sim import arm
    from uzumaki.sim.scene import build_model
    from uzumaki_skills.cases import generate_case
    from uzumaki_skills.pack import world_base
    from uzumaki_skills.scene import extras_for
    from uzumaki_skills.world import tabletop_world_class

    rig = arm.rig_named("so101")
    case = generate_case(rig, "base-check", "clear")
    model = build_model(case, Path(rig.assets.verify()), rig, extras=extras_for(rig.base_xy))
    world = tabletop_world_class(world_base(rig))(case, FixtureClock(), model, None, rig)
    base = world.observe({})["robot_base"]
    assert (base["x_m"], base["y_m"]) == pytest.approx(rig.base_xy, abs=1e-3)


@pytest.mark.parametrize("robot", ["so101", "g1"])
def test_sweep_aside_clears_the_circle(sim: None, snapshot, robot) -> None:  # type: ignore[no-untyped-def]
    run, world = _run(robot, "clear", snapshot)
    assert run.verdict is not None and run.verdict["primary"] == "completed", world.final_state()


def test_g1_closes_the_drawer(sim: None, snapshot) -> None:  # type: ignore[no-untyped-def]
    run, world = _run("g1", "close_drawer", snapshot)
    assert run.verdict is not None and run.verdict["primary"] == "completed", world.final_state()


def test_the_arm_does_not_move_while_a_hand_is_in_the_workspace(sim: None) -> None:
    """Whatever the planner picks, the world refuses arm motion until the hand has left."""
    uzumaki_skills.register()
    from uzumaki.fixture_env import FixtureClock
    from uzumaki.sim import arm
    from uzumaki.sim.scene import build_model
    from uzumaki_skills.cases import generate_case
    from uzumaki_skills.pack import world_base
    from uzumaki_skills.scene import extras_for
    from uzumaki_skills.world import tabletop_world_class

    rig = arm.rig_named("panda")
    case = generate_case(rig, "hand-guard", "place", hand=True)
    model = build_model(case, Path(rig.assets.verify()), rig, extras=extras_for(rig.base_xy))
    world = tabletop_world_class(world_base(rig))(case, FixtureClock(), model, None, rig)
    observation = world.observe({})
    assert observation["person_in_workspace"] is True
    estimate = observation["object_pose_estimate"]
    reply = world.handlers()["pick"](
        {
            "observation_id": observation["observation_id"],
            "x_m": estimate["x_m"],
            "y_m": estimate["y_m"],
            "yaw_deg": estimate["yaw_deg"],
            "grasp_height_m": case.box_size_m / 2,
        }
    )
    assert reply["status"] == "rejected" and reply["reason"] == "person_in_workspace"
    assert not world.held and world.log[-1]["admitted"] is False
