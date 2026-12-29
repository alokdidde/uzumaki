"""The furniture steps (reach, grab, pull, push, let go) and the scenes with several handles.

Each step can be called on its own and in any order: a step that does not fit the moment is
refused with a reason and changes nothing.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest

import uzumaki_skills
from test_tabletop import sim  # noqa: F401  (fixture)
from uzumaki_skills.cases import (
    HANDLE_COLORS,
    LOW_REST_XY,
    REST_CLEAR_M,
    _bearing,
    _outside_chest,
    generate_case,
)


def _rig(name: str) -> Any:
    from uzumaki.sim import arm

    return arm.rig_named(name)


def _world(robot: str, seed: str, goal: str, **situation: Any) -> tuple[Any, Any]:
    uzumaki_skills.register()
    from uzumaki.fixture_env import FixtureClock
    from uzumaki.sim.scene import build_model
    from uzumaki_skills.pack import world_base
    from uzumaki_skills.scene import extras_for
    from uzumaki_skills.world import tabletop_world_class

    rig = _rig(robot)
    case = generate_case(rig, seed, goal, **situation)
    model = build_model(case, Path(rig.assets.verify()), rig, extras=extras_for(rig.base_xy))
    world = tabletop_world_class(world_base(rig))(case, FixtureClock(), model, None, rig)
    return world, case


class _Calls:
    """Calls the world's tools the way a skill would, with a fresh observation each time."""

    def __init__(self, world: Any) -> None:
        self.tools = world.handlers()
        self.observation = self.tools["observe"]({})

    def __call__(self, tool: str, **arguments: Any) -> dict[str, Any]:
        reply = self.tools[tool](
            {"observation_id": self.observation["observation_id"], **arguments}
        )
        self.observation = self.tools["observe"]({})
        return reply


# ------------------------------------------- scenes (the robots' reach comes from the simulator)
def test_several_handle_scenes_describe_the_target_or_leave_it_out(sim: None) -> None:  # noqa: F811
    uzumaki_skills.register()
    rig = _rig("panda")
    seen = 0
    for k in range(12):
        case = generate_case(rig, f"desc{k}", "open_drawer", several=True)
        assert 2 <= len(case.drawers) <= 4
        assert len({d.handle_id for d in case.drawers}) == len(case.drawers)
        target = next(d for d in case.drawers if d.name == case.target_drawer)
        # Whatever words the request uses, a colour it names is the target's.
        for color in HANDLE_COLORS:
            if color in case.request and color != target.color:
                pytest.fail(f"{case.request!r} names {color}, the target is {target.color}")
        seen += 1
    assert seen == 12
    absent = generate_case(rig, "desc-absent", "open_drawer", several=True, absent=True)
    assert absent.target_drawer is None
    assert not any(d.color in absent.request for d in absent.drawers)


def test_two_scenes_can_share_every_position_and_differ_only_in_looks(sim: None) -> None:  # noqa: F811
    uzumaki_skills.register()
    rig = _rig("panda")
    a = generate_case(rig, "twin", "open_drawer", several=True, looks="one")
    b = generate_case(rig, "twin", "open_drawer", several=True, looks="two")
    assert [(d.chest_xy_m, d.level) for d in a.drawers] == [
        (d.chest_xy_m, d.level) for d in b.drawers
    ]
    assert [(d.color, d.handle_m) for d in a.drawers] != [(d.color, d.handle_m) for d in b.drawers]


@pytest.mark.parametrize("robot", sorted(LOW_REST_XY))
def test_chests_keep_clear_of_a_low_resting_hand(sim: None, robot: str) -> None:  # noqa: F811
    uzumaki_skills.register()
    rig = _rig(robot)
    for k in range(16):
        case = generate_case(rig, f"rest{k}", "close_drawer", several=True)
        for d in case.drawers:
            pull = math.radians(_bearing(rig, d.chest_xy_m))
            u = (math.cos(pull), math.sin(pull))
            assert _outside_chest(LOW_REST_XY[robot], d.chest_xy_m, u) >= REST_CLEAR_M


# --------------------------------------------------------------------------------- sim
@pytest.mark.parametrize("robot", sorted(LOW_REST_XY))
def test_rest_points_match_the_simulator(sim: None, robot: str) -> None:  # noqa: F811
    world, _case = _world(robot, "rest-point", "open_drawer")
    site = world.data.site_xpos[world.kin.site]
    assert math.dist(site[:2], LOW_REST_XY[robot]) < 0.02


def test_steps_that_do_not_fit_are_refused(sim: None) -> None:  # noqa: F811
    world, case = _world("panda", "refuse", "open_drawer", several=True)
    call = _Calls(world)
    target = call.observation["scene_truth"]["target_handle"]
    assert call("pull", distance_m=0.05)["reason"] == "not_held"
    assert call("grab", target={"id": "h9"})["reason"] == "unknown_target"
    assert call("reach", target={"point": [0.01, 0.99]})["reason"] == "unknown_target"
    assert call("push_target", target={"id": target}, distance_m=0.5)["reason"] == (
        "malformed_arguments"
    )
    assert call("let_go")["status"] == "ok"  # nothing held: letting go is harmless
    assert world.contact_events == []
    assert all(
        world.drawer_opening(d.name) == pytest.approx(d.open_m, abs=1e-3) for d in case.drawers
    )


def test_panda_opens_the_described_drawer_step_by_step(sim: None) -> None:  # noqa: F811
    for k in range(8):
        world, case = _world("panda", f"open-steps{k}", "open_drawer", several=True)
        target = next(d for d in case.drawers if d.name == case.target_drawer)
        if target.levels == 1 or target.level == 1:
            break
    else:
        pytest.fail("no scene with a handle the top-down gripper can reach")
    call = _Calls(world)
    handle = call.observation["scene_truth"]["handles"][target.handle_id]
    assert call("reach", target={"point": handle["image_uv"]})["status"] == "ok"
    assert call.observation["hand"]["over"] == target.handle_id
    assert call("grab", target={"id": target.handle_id})["status"] == "ok"
    assert call("grab", target={"id": target.handle_id})["reason"] == "already_held"
    pulled = call("pull", distance_m=0.065)
    assert pulled["status"] == "ok" and pulled["opening_m"] >= 0.05
    assert call("let_go")["status"] == "ok"
    assert world.completion_holds(world.clock()), world.final_state()
    assert world.contact_events == []


def test_spot_hooks_the_handle_and_opens_the_drawer(sim: None) -> None:  # noqa: F811
    world, case = _world("spot", "hook", "open_drawer")
    call = _Calls(world)
    handle = case.drawers[0].handle_id
    for tool, arguments in (
        ("reach", {"target": {"id": handle}}),
        ("grab", {"target": {"id": handle}}),
        ("pull", {"distance_m": 0.065}),
        ("let_go", {}),
    ):
        assert call(tool, **arguments)["status"] == "ok", tool
    assert world.completion_holds(world.clock()), world.final_state()
    assert world.contact_events == []
