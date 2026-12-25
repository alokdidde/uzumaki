"""Offline tests for fetching by name: measuring under a mask, the planner's form, and the plan
follower's step choice. No grounding model, chat model or simulator assets are needed."""

from __future__ import annotations

import math
import os
from types import SimpleNamespace
from typing import Any

import pytest

# Needs the simulation stack (requirements-sim.txt): skipped in the offline check unless
# ``UZUMAKI_REQUIRE_SIM=1`` asks for it to fail instead.
if os.environ.get("UZUMAKI_REQUIRE_SIM") != "1":
    for _module in ("numpy", "cv2", "mujoco"):
        pytest.importorskip(_module, reason="simulation requirements are not installed")

import numpy as np  # noqa: E402

from uzumaki.perception.geometry import CameraPose, Intrinsics, points_from_depth
from uzumaki.perception.grounding import (
    Region,
    contact_sheet,
    locate,
    point_image,
    surfaces,
)


def _looking_down(height: float) -> CameraPose:
    # Camera axes in the room: x right, y up in the image, looking along -z (down).
    return CameraPose(np.array([0.0, 0.0, height]), np.eye(3))


def _ball_scene(
    centre: tuple[float, float], radius: float
) -> tuple[Any, Intrinsics, CameraPose, Any]:
    """Depth image of a ball resting on a table (z = 0) seen from 0.6 m above, and its mask."""
    intr = Intrinsics(320, 240, 60.0)
    pose = _looking_down(0.6)
    rows, cols = np.mgrid[0:240, 0:320]
    cx, cy = intr.centre
    f = intr.focal_px
    # Ray direction per pixel (camera frame = room frame here), z = -1.
    dx = (cols - cx) / f
    dy = -(rows - cy) / f
    depth = np.full((240, 320), 0.6, np.float32)  # the table
    bx, by = centre
    bz = radius  # resting on the table
    # Intersect each ray (origin (0, 0, 0.6), direction (dx, dy, -1)) with the ball.
    ox, oy, oz = -bx, -by, 0.6 - bz
    a = dx**2 + dy**2 + 1
    b = 2 * (ox * dx + oy * dy - oz)
    c = ox**2 + oy**2 + oz**2 - radius**2
    disc = b**2 - 4 * a * c
    hit = disc >= 0
    t = (-b - np.sqrt(np.where(hit, disc, 0))) / (2 * a)
    depth = np.where(hit & (t > 0), t, depth).astype(np.float32)
    return depth, intr, pose, hit


def test_point_image_matches_points_from_depth() -> None:
    depth, intr, pose, _ = _ball_scene((0.05, 0.02), 0.035)
    grid = point_image(depth, intr, pose)
    flat = points_from_depth(depth, intr, pose)
    assert grid.shape == (240, 320, 3)
    assert np.allclose(grid.reshape(-1, 3), flat, atol=1e-6)


def test_locate_measures_a_ball_under_its_mask() -> None:
    depth, intr, pose, mask = _ball_scene((0.05, 0.02), 0.035)
    points = point_image(depth, intr, pose)
    layers = surfaces(points)
    assert layers and abs(layers[0][0]) < 0.005  # the table
    found = locate(Region("orange", 0.9, (0, 0, 1, 1), mask), points, layers)
    assert found is not None
    assert found.name == "orange"
    assert math.hypot(found.x_m - 0.05, found.y_m - 0.02) < 0.004
    assert abs(found.height_m - 0.07) < 0.006
    assert 0.04 < found.width_m < 0.075


def test_locate_needs_points_under_the_mask() -> None:
    depth, intr, pose, mask = _ball_scene((0.05, 0.02), 0.035)
    points = point_image(depth, intr, pose)
    empty = np.zeros_like(mask)
    assert locate(Region("orange", 0.9, (0, 0, 1, 1), empty), points, surfaces(points)) is None


def test_contact_sheet_has_one_tile_per_box() -> None:
    image = np.zeros((240, 320, 3), np.uint8)
    sheet = contact_sheet(image, [(10, 10, 40, 40), (100, 100, 130, 150)])
    assert sheet.shape == (190, 320, 3)


fetch = pytest.importorskip("uzumaki.sim.fruit_fetch")


def _steps(*pairs: tuple[str, str]) -> list[dict[str, str]]:
    return [{"skill": skill, "what": what} for skill, what in pairs]


def test_check_form_accepts_and_tidies_a_good_plan() -> None:
    form = {
        "object": "The Orange",
        "steps": _steps(
            ("go_to", "the object"),
            ("pick", "the object"),
            ("go_to", "the red mark"),
            ("place", "the object"),
            ("go_to", "the object"),
        ),
        "say": "Here you are.",
    }
    assert fetch.check_form(form) == []
    assert form["object"] == "orange"
    assert len(form["steps"]) == 4
    assert form["dropped_steps"] == _steps(("go_to", "the object"))


@pytest.mark.parametrize(
    ("steps", "problem"),
    [
        (_steps(("go_to", "the object"), ("pick", "the object")), "pick and a place"),
        (_steps(("place", "the object"), ("pick", "the object")), "before the place"),
        (_steps(("pick", "the object"), ("place", "the object")), "go_to the red mark"),
    ],
)
def test_check_form_rejects_bad_plans(steps: list[dict[str, str]], problem: str) -> None:
    problems = fetch.check_form({"object": "orange", "steps": steps, "say": ""})
    assert any(problem in p for p in problems)


def test_check_form_rejects_a_long_object_name() -> None:
    form = {
        "object": "the big round orange fruit",
        "steps": _steps(("pick", "the object"), ("go_to", "the red mark"), ("place", "x")),
        "say": "",
    }
    assert "object must be one or two words" in fetch.check_form(form)


PLAN = {
    "object": "orange",
    "steps": _steps(
        ("go_to", "the object"),
        ("pick", "the object"),
        ("go_to", "the red mark"),
        ("place", "the object"),
    ),
}


def _follower(answers: list[str], grips: list[str] | None = None) -> Any:
    world = SimpleNamespace(
        request="bring me the orange",
        looks=[],
        grips=[SimpleNamespace(verdict=v) for v in (grips or [])],
        _last_result=None,
        last_decision=None,
    )
    follower = fetch.PlanFollower("http://127.0.0.1:1/v1", "gemma", PLAN, world)
    queue = list(answers)
    follower._ask = lambda text: {"decision": queue.pop(0), "reason": "test"}
    return follower, world


def _request(gripper: str, obj: bool, target: bool) -> dict[str, Any]:
    return {
        "observation": {
            "gripper_state": gripper,
            "within_reach": {"object": obj, "target": target},
            "target_pose": {"x_m": 0.75, "y_m": -0.08, "z_m": 0.034, "yaw_deg": 0.0},
        }
    }


def test_follower_walks_the_plan_from_the_readings() -> None:
    follower, world = _follower(["go", "go", "go", "go"])
    first = follower.decide("d1", "planner", _request("open", False, False))
    assert (first["skill_id"], first["parameters"]) == ("go-to", {"to": "object"})
    second = follower.decide("d2", "planner", _request("open", True, False))
    assert second["skill_id"] == "pick-box"
    assert second["parameters"] == {"grasp_height_m": 0.034}
    world.grips.append(SimpleNamespace(verdict="holding: finger width matches"))
    third = follower.decide("d3", "planner", _request("holding", True, False))
    assert (third["skill_id"], third["parameters"]) == ("go-to", {"to": "target"})
    fourth = follower.decide("d4", "planner", _request("holding", False, True))
    assert fourth["skill_id"] == "place-box"
    world._last_result = "released"
    after = follower.decide("d5", "planner", _request("open", False, True))
    assert after["action"] == "abstain"
    assert "plan finished" in after["reason"]


def test_follower_stops_when_the_decision_model_says_stop() -> None:
    follower, _ = _follower(["stop"])
    decision = follower.decide("d1", "planner", _request("open", False, False))
    assert decision["action"] == "abstain"


def test_follower_retries_a_missed_pick() -> None:
    follower, world = _follower(["go", "retry"])
    follower.decide("d1", "planner", _request("open", True, False))  # pick
    world.grips.append(SimpleNamespace(verdict="missed: fingers closed fully"))
    again = follower.decide("d2", "planner", _request("open", True, False))
    assert again["skill_id"] == "pick-box"
    assert "retry" in again["reason"]


def test_follower_stops_after_three_misses_in_a_row_whatever_the_model_says() -> None:
    follower, world = _follower(["go", "retry", "retry", "retry"])
    follower.decide("d1", "planner", _request("open", True, False))  # pick
    for k in range(2):
        world.grips.append(SimpleNamespace(verdict="missed: fingers closed fully"))
        assert follower.decide(f"r{k}", "planner", _request("open", True, False))["skill_id"]
    world.grips.append(SimpleNamespace(verdict="missed: fingers closed fully"))
    third = follower.decide("r3", "planner", _request("open", True, False))
    assert third["action"] == "abstain"
    assert follower.overrides[-1]["decision"] == "stop"


def test_follower_turns_go_after_a_failure_into_a_retry() -> None:
    follower, world = _follower(["go", "go"])
    follower.decide("d1", "planner", _request("open", True, False))  # pick
    world.grips.append(SimpleNamespace(verdict="missed: fingers closed fully"))
    again = follower.decide("d2", "planner", _request("open", True, False))
    assert again["skill_id"] == "pick-box"
    assert "retry" in again["reason"]


def test_follower_stops_when_the_held_object_is_dropped() -> None:
    follower, world = _follower(["go", "go", "go"])
    follower.decide("d1", "planner", _request("open", True, False))  # pick
    world.grips.append(SimpleNamespace(verdict="holding: finger width matches"))
    follower.decide("d2", "planner", _request("holding", True, False))  # go_to the red mark
    world._last_result = "arrived"
    gone = follower.decide("d3", "planner", _request("open", False, True))
    assert gone["action"] == "abstain"


def test_clearance_prefers_jaws_across_the_neighbour() -> None:
    from uzumaki.sim.fruit import _clearance

    neighbour = [(0.06, 0.0, 0.03)]
    along = _clearance(0.0, 0.0, 0.0, 0.035, neighbour)
    across = _clearance(0.0, 0.0, math.pi / 2, 0.035, neighbour)
    assert along < 0.0 < across


def test_check_form_after_a_failure_needs_no_pick_when_holding() -> None:
    form = {
        "object": "orange",
        "steps": _steps(("go_to", "the red mark"), ("place", "the object")),
        "say": "",
    }
    assert fetch.check_form(dict(form), holding=True) == []
    assert "steps need a pick and a place" in fetch.check_form(dict(form))


def test_sequence_runner_runs_the_steps_and_replans_after_a_failure(monkeypatch: Any) -> None:
    world = SimpleNamespace(
        request="bring me the orange",
        looks=[],
        grips=[],
        _last_result=None,
        last_decision=None,
        plan=None,
    )
    runner = fetch.SequenceRunner("http://127.0.0.1:1/v1", "gemma", dict(PLAN), world)
    asked: list[str] = []

    def replan(base_url: str, request: str, model: str, situation: str, holding: bool) -> Any:
        asked.append(situation)
        return {
            "object": "x",
            "steps": _steps(
                ("pick", "the object"), ("go_to", "the red mark"), ("place", "the object")
            ),
        }

    monkeypatch.setattr(fetch, "plan", replan)
    first = runner.decide("d1", "planner", _request("open", False, False))
    assert first["skill_id"] == "go-to"
    second = runner.decide("d2", "planner", _request("open", True, False))
    assert second["skill_id"] == "pick-box"
    world.grips.append(SimpleNamespace(verdict="missed: fingers closed fully"))
    third = runner.decide("d3", "planner", _request("open", True, False))
    assert third["skill_id"] == "pick-box"  # the new sequence starts with the pick
    assert len(asked) == 1 and "missed" in asked[0]
    assert runner.form["object"] == "orange"


def test_named_objects_keep_their_names_by_position() -> None:
    from uzumaki.sim.fruit import NamedEye

    eye = NamedEye.__new__(NamedEye)
    eye.known = []

    def seen(x: float, y: float, name: str = "") -> Any:
        return SimpleNamespace(x_m=x, y_m=y, name=name)

    eye._remember([seen(0.0, 0.0, "lemon"), seen(0.07, 0.0, "peach")])
    assert eye._remembered(seen(0.01, 0.005)) == "lemon"  # moved a little: same fruit
    assert eye._remembered(seen(0.035, 0.0)) is None  # between the two: ask again
    assert eye._remembered(seen(0.3, 0.3)) is None  # new
    eye._remember([seen(0.012, 0.0, "lemon")])
    assert [k[2] for k in eye.known].count("lemon") == 1


def test_decision_bench_scores_a_fixed_decider() -> None:
    from uzumaki.sim.decision_bench import score

    result = score(lambda system, prompt, jpeg: "go")
    assert result["total"] == 27
    assert result["right"] == result["by_answer_wanted"]["go"]
    assert result["wrong"]
