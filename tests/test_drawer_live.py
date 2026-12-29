"""Live correction in the drawer steps (``reach``, ``grab``, ``pull``): they watch while they
move, follow a handle that moved, wait for a hand to leave, and stop a pull early with its
reason (``stuck``, ``slipped``) instead of playing it to the end."""

from __future__ import annotations

from typing import Any

import pytest

from test_drawer_steps import _Calls, _world
from test_tabletop import sim  # noqa: F401  (fixture)

pytestmark = pytest.mark.usefixtures("sim")


def _scene(live: bool = True, **situation: Any) -> tuple[Any, Any, str]:
    """A Panda scene with one drawer whose handle it can reach and grab."""
    for k in range(12):
        world, case = _world("panda", f"live-drawer{k}", "open_drawer", **situation)
        drawer = case.drawers[0]
        if drawer.levels == 1 or drawer.level == 1:
            world.live_motion = live
            return world, drawer, drawer.handle_id
    pytest.fail("no scene with a handle the top-down gripper can reach")


def _during(world: Any, tool: str, after_s: float, action: Any, keep: bool = False) -> None:
    """Run ``action(world)`` once, ``after_s`` into the next ``tool`` call (with ``keep``,
    before every physics step from then on)."""
    handlers = world.handlers
    step = world._step
    state: dict[str, Any] = {"tool": None, "started": None, "done": False}

    def wrapped() -> dict[str, Any]:
        tools = handlers()
        inner = tools[tool]

        def call(args: dict[str, Any]) -> dict[str, Any]:
            state["tool"] = tool
            try:
                return inner(args)
            finally:
                state["tool"] = None

        return {**tools, tool: call}

    def stepped(count: int) -> None:
        for _ in range(count):
            if state["done"] and keep:
                action(world)
            elif state["tool"] == tool and not state["done"]:
                if state["started"] is None:
                    state["started"] = world.clock()
                elif world.clock() - state["started"] >= after_s * 1000:
                    state["done"] = True
                    action(world)
            step(1)

    world.handlers = wrapped
    world._step = stepped


def _drawer_joint(world: Any, drawer: Any) -> int:
    adr = world._drawer_qpos[drawer.name]
    return next(j for j in range(world.model.njnt) if world.model.jnt_qposadr[j] == adr)


def _jam(world: Any, drawer: Any) -> None:
    world.model.dof_damping[world.model.jnt_dofadr[_drawer_joint(world, drawer)]] = 1e7


def _grabbed(world: Any, handle: str) -> _Calls:
    call = _Calls(world)
    assert call("reach", target={"id": handle})["status"] == "ok"
    assert call("grab", target={"id": handle})["status"] == "ok"
    return call


def _pull_time(live: bool) -> tuple[dict[str, Any], int]:
    world, drawer, handle = _scene(live)
    call = _grabbed(world, handle)
    _jam(world, drawer)
    started = world.clock()
    reply = call("pull", distance_m=0.065)
    return reply, world.clock() - started


def test_a_pull_on_a_stuck_drawer_stops_early() -> None:
    live, live_ms = _pull_time(True)
    fixed, fixed_ms = _pull_time(False)
    # Played to the end, the hand pulls off the jammed handle; stopped early, it says why.
    assert live["status"] == fixed["status"] == "error"
    assert live["reason"] == "stuck"
    assert live_ms < fixed_ms - 400, (live_ms, fixed_ms)


def test_a_pull_that_loses_the_handle_stops_early() -> None:
    world, _drawer, handle = _scene()
    call = _grabbed(world, handle)

    def let_go(world: Any) -> None:
        world.data.ctrl[world._grip] = world.rig.grip_open

    _during(world, "pull", 0.25, let_go, keep=True)
    call.tools = world.handlers()
    started = world.clock()
    reply = call("pull", distance_m=0.065)
    assert reply["status"] == "error" and reply["reason"] == "slipped"
    assert world.clock() - started < 1500
    assert world.handle_held is None
    assert world.contact_events == []


def test_reach_follows_a_handle_that_moves() -> None:
    world, drawer, handle = _scene()
    adr = world._drawer_qpos[drawer.name]

    def slide_open(world: Any) -> None:
        world.data.qpos[adr] += 0.03
        world.model.dof_damping[world.model.jnt_dofadr[_drawer_joint(world, drawer)]] = 1e7

    _during(world, "reach", 0.9, slide_open)
    call = _Calls(world)
    assert call("reach", target={"id": handle})["status"] == "ok"
    assert call.observation["hand"]["over"] == handle
    assert world.reached is not None
    _name, _yaw, above = world.reached
    world._sync()
    hand = world.data.site_xpos[world.kin.site]
    bar = world.handle_pos(drawer)
    assert abs(hand[0] - bar[0]) < 0.02 and abs(hand[1] - bar[1]) < 0.02
    assert world.contact_events == []


@pytest.mark.parametrize("leaves", [True, False])
def test_reach_waits_while_a_hand_is_in_the_way(leaves: bool) -> None:
    from uzumaki.sim.live import BLOCKED_TIMEOUT_S

    world, _drawer, handle = _scene()
    call = _Calls(world)
    started = world.clock()
    until = started + (2000 if leaves else 10**9)
    world.workspace_clear = lambda: not started + 400 <= world.clock() < until
    reply = call("reach", target={"id": handle})
    if leaves:
        assert reply["status"] == "ok"
        assert world.clock() - started > 2000
    else:
        assert reply["status"] == "error" and reply["reason"] == "blocked"
        assert world.clock() - started >= BLOCKED_TIMEOUT_S * 1000
    assert world.contact_events == []
