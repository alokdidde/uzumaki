"""Live correction of the simulated ``pick`` and ``place`` (``uzumaki.sim.live``).

Each test disturbs the SO-101 world while a tool runs (slides the box, lets go of it, moves the
goal, blocks the path) and checks that the tool follows the change or stops early with its
reason. Needs the simulator, like ``tests/test_sim.py``.
"""

import math
from typing import Any

import pytest
from tests.test_sim import case_named, sim  # noqa: F401

from uzumaki.baseline import _PICK_ERRORS
from uzumaki.fixture_env import FixtureClock
from uzumaki.sim import assets

pytestmark = pytest.mark.usefixtures("sim")


def _world(case_id: str = "nominal", **attrs: Any) -> Any:
    from uzumaki.sim.world import SimWorld, new_world

    world = new_world(case_named(case_id), FixtureClock(), assets.verify_assets())
    assert type(world) is SimWorld
    for name, value in attrs.items():
        setattr(world, name, value)
    return world


def _disturbed(world: Any, during: str, after_s: float, action: Any) -> None:
    """Run ``action(world)`` once, ``after_s`` into the next ``during`` tool call."""
    step = world._step
    tool = getattr(world, during)
    state: dict[str, Any] = {"running": False, "started": None, "done": False}

    def running_tool(args: dict[str, Any]) -> dict[str, Any]:
        state["running"] = True
        try:
            return tool(args)
        finally:
            state["running"] = False

    def disturbed_step(count: int) -> None:
        for _ in range(count):
            if state["running"] and not state["done"]:
                if state["started"] is None:
                    state["started"] = world.clock()
                elif world.clock() - state["started"] >= after_s * 1000:
                    state["done"] = True
                    action(world)
            step(1)

    world._step = disturbed_step
    setattr(world, during, running_tool)


def _pick(world: Any) -> dict[str, Any]:
    observation = world.observe({})
    estimate = observation["object_pose_estimate"]
    return world.pick(
        {
            "observation_id": observation["observation_id"],
            **estimate,
            "grasp_height_m": world.case.box_size_m / 2,
        }
    )


def _place(world: Any, xy: tuple[float, float] | None = None) -> dict[str, Any]:
    observation = world.observe({})
    target = dict(observation["target_pose"])
    if xy is not None:
        target["x_m"], target["y_m"] = xy
    return world.place({"observation_id": observation["observation_id"], **target})


def _slide(dx: float, dy: float) -> Any:
    def action(world: Any) -> None:
        adr = world._box_qpos
        world.data.qpos[adr] += dx
        world.data.qpos[adr + 1] += dy
        world.data.qvel[world._box_dof : world._box_dof + 6] = 0

    return action


def test_pick_follows_a_box_slid_during_the_approach() -> None:
    world = _world()
    _disturbed(world, "pick", 0.6, _slide(0.0, 0.035))
    assert _pick(world)["status"] == "ok"
    assert world.held and world.contact_events == []
    assert _place(world)["status"] == "ok"
    world._hold(0.6)
    x, y, _ = world.box_pose()
    target_x, target_y = world.case.target_xy_m
    assert math.hypot(x - target_x, y - target_y) <= 0.02


def test_fixed_pick_misses_the_same_slid_box() -> None:
    world = _world(live_motion=False)
    _disturbed(world, "pick", 0.6, _slide(0.0, 0.035))
    reply = _pick(world)
    assert reply["status"] == "error" and reply["reason"] == "misgrasp"


def test_place_stops_at_once_when_the_box_slips() -> None:
    world = _world()
    assert _pick(world)["status"] == "ok"
    started = world.clock()

    def let_go(world: Any) -> None:
        world.data.ctrl[world._grip] = world.rig.grip_open

    _disturbed(world, "place", 0.5, let_go)
    reply = _place(world)
    assert reply["status"] == "error" and reply["reason"] == "slipped"
    assert world.clock() - started < 1500, "stopped well before the 3.6 s fixed place ends"
    assert not world.held and world.grasp is None
    assert world.observe({})["tool_result"] == "slipped"
    assert _PICK_ERRORS["slipped"] == "misgrasp"


def test_place_follows_a_goal_moved_mid_carry() -> None:
    world = _world()
    assert _pick(world)["status"] == "ok"
    first = world.case.target_xy_m
    moved = (first[0], first[1] + 0.06)
    goal = world._goal

    def move_goal(world: Any) -> None:
        world._goal = lambda: (moved[0], moved[1], *goal()[2:])

    _disturbed(world, "place", 0.4, move_goal)
    assert _place(world)["status"] == "ok"
    world._hold(0.6)
    x, y, _ = world.box_pose()
    assert math.hypot(x - moved[0], y - moved[1]) <= 0.02
    assert world.contact_events == []


def test_place_elsewhere_than_the_goal_is_not_redirected() -> None:
    world = _world()
    assert _pick(world)["status"] == "ok"
    first = world.case.target_xy_m
    spot = (first[0] - 0.03, first[1])
    goal = world._goal

    def move_goal(world: Any) -> None:
        world._goal = lambda: (first[0], first[1] + 0.06, *goal()[2:])

    _disturbed(world, "place", 0.4, move_goal)
    assert _place(world, spot)["status"] == "ok"
    world._hold(0.6)
    x, y, _ = world.box_pose()
    assert math.hypot(x - spot[0], y - spot[1]) <= 0.02


@pytest.mark.parametrize("clears", [True, False])
def test_place_pauses_while_blocked_then_stops_with_a_reason(clears: bool) -> None:
    from uzumaki.sim.live import BLOCKED_TIMEOUT_S

    world = _world()
    assert _pick(world)["status"] == "ok"
    started = world.clock()
    blocked_until = started + (1500 if clears else 10**9)
    world._path_blocked = lambda start, end: started + 300 <= world.clock() < blocked_until
    reply = _place(world)
    if clears:
        assert reply["status"] == "ok"
        assert world.clock() - started > 1500
    else:
        assert reply["status"] == "error" and reply["reason"] == "blocked"
        assert world.held, "a blocked place keeps holding the box"
        assert world.clock() - started >= BLOCKED_TIMEOUT_S * 1000
    assert world.contact_events == []


def test_injected_misgrasp_still_closes_on_nothing() -> None:
    world = _world("failed-grasp")
    reply = _pick(world)
    assert reply["status"] == "error" and reply["reason"] == "misgrasp"
    assert world.observe({})["tool_result"] == "misgrasp"
    assert _pick(world)["status"] == "ok"
