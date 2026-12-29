"""Bodies of the motion skills in this library, and the rule selector of ``tabletop-v1``.

Each body reads the latest fresh observation, calls its permitted tools and reports what it did;
success is never its claim to make (the evaluator decides). The core's ``pick-box``,
``place-box``, ``pick-and-place``, ``look-again``, ``ask`` and ``wait`` bodies
(``uzumaki.baseline``) are used unchanged.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from uzumaki.baseline import SkillContext, SkillResult, rejection_outcome
from uzumaki_skills.step_skills import BODIES as STEP_BODIES

#: A push is done when the object is this close to where it should go (metres).
PUSH_DONE_M = 0.01
PUSH_STROKES = 3
MAX_STROKE_M = 0.15
#: A sweep moves the object this far past the edge of the keep-clear circle.
SWEEP_MARGIN_M = 0.03
DRAWER_TRIES = 2
DRAWER_OPEN_M = 0.065


def _rejected(result: Any, outputs: dict[str, Any]) -> SkillResult:
    return SkillResult(outputs, rejection_outcome(result.result.get("reason")))


def _stroke(ctx: SkillContext, to_x: float, to_y: float) -> Any:
    estimate = ctx.observation["object_pose_estimate"]
    return ctx.call(
        "push",
        {
            "observation_id": ctx.observation["observation_id"],
            "x_m": estimate["x_m"],
            "y_m": estimate["y_m"],
            "to_x_m": to_x,
            "to_y_m": to_y,
            "size_m": ctx.observation["object_size_m"],
        },
    )


def _push_toward(ctx: SkillContext, goal: tuple[float, float], strokes: int) -> SkillResult:
    """Strokes toward ``goal``, observing after each, until within ``PUSH_DONE_M``. A stroke
    that cannot be reached is tried once more at half the length."""
    for _ in range(strokes):
        estimate = ctx.observation["object_pose_estimate"]
        dx, dy = goal[0] - estimate["x_m"], goal[1] - estimate["y_m"]
        distance = math.hypot(dx, dy)
        if distance <= PUSH_DONE_M:
            return SkillResult({"pushed": True})
        scale = min(1.0, MAX_STROKE_M / distance)
        result = _stroke(ctx, estimate["x_m"] + dx * scale, estimate["y_m"] + dy * scale)
        if result.status == "rejected" and result.result.get("reason") == "unreachable_target":
            scale /= 2
            result = _stroke(ctx, estimate["x_m"] + dx * scale, estimate["y_m"] + dy * scale)
        if result.status == "rejected":
            return _rejected(result, {"pushed": False})
        if ctx.observe() is None:
            return SkillResult({"pushed": False}, "missing_observation")
        if result.status != "ok" or result.result.get("moved") is not True:
            return SkillResult({"pushed": False}, "placement_failure")
    estimate = ctx.observation["object_pose_estimate"]
    if math.hypot(goal[0] - estimate["x_m"], goal[1] - estimate["y_m"]) <= 2 * PUSH_DONE_M:
        return SkillResult({"pushed": True})
    return SkillResult({"pushed": False}, "placement_failure")


def push_to(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``push-to@1``: slide the object onto the target without lifting it, in up to
    ``PUSH_STROKES`` straight strokes."""
    target = ctx.observation["target_pose"]
    return _push_toward(ctx, (target["x_m"], target["y_m"]), PUSH_STROKES)


def sweep_aside(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``sweep-aside@1``: push the object sideways out of the keep-clear circle, to whichever
    side it already leans toward (the robot's left when it is dead centre)."""
    zone = ctx.observation["keep_clear"]
    estimate = ctx.observation["object_pose_estimate"]
    size = ctx.observation["object_size_m"]
    cx, cy = zone["x_m"], zone["y_m"]
    base = ctx.observation.get("robot_base") or {"x_m": 0.0, "y_m": 0.0}
    rx, ry = cx - base["x_m"], cy - base["y_m"]
    # Sideways: across the line from the robot, so the arm sweeps rather than reaches.
    across = (-ry, rx) if abs(rx) + abs(ry) > 1e-6 else (1.0, 0.0)
    norm = math.hypot(*across)
    across = (across[0] / norm, across[1] / norm)
    lean = (estimate["x_m"] - cx) * across[0] + (estimate["y_m"] - cy) * across[1]
    sides = (1.0, -1.0) if lean >= 0 else (-1.0, 1.0)
    reach = zone["radius_m"] + size / 2 + SWEEP_MARGIN_M
    for side in sides:
        goal = (cx + side * reach * across[0], cy + side * reach * across[1])
        if not all(abs(v) <= 0.24 for v in goal):
            continue
        result = _push_toward(ctx, goal, 2)
        if result.failure != "unreachable_target":
            return SkillResult({"swept": result.failure is None}, result.failure)
    return SkillResult({"swept": False}, "unreachable_target")


def stack_on(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``stack-on@1``: pick the object and set it down gently, centred, on the grey block."""
    from uzumaki.baseline import pick_box

    picked = pick_box(ctx, parameters)
    if picked.failure is not None:
        return SkillResult({"stacked": False}, picked.failure)
    if ctx.observe() is None:
        return SkillResult({"stacked": False}, "missing_observation")
    block = ctx.observation["stack_block"]
    result = ctx.call(
        "place",
        {
            "observation_id": ctx.observation["observation_id"],
            "x_m": block["x_m"],
            "y_m": block["y_m"],
            "z_m": round(block["top_z_m"] + ctx.observation["object_size_m"] / 2, 6),
            "yaw_deg": 0.0,
        },
    )
    if result.status == "ok" and result.result.get("released") is True:
        return SkillResult({"stacked": True})
    if result.status == "rejected":
        return _rejected(result, {"stacked": False})
    return SkillResult({"stacked": False}, "placement_failure")


def press_button(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``press-button@1``: press the button straight down until it clicks."""
    button = ctx.observation["button"]
    result = ctx.call(
        "press",
        {
            "observation_id": ctx.observation["observation_id"],
            "x_m": button["x_m"],
            "y_m": button["y_m"],
        },
    )
    if result.status == "rejected":
        return _rejected(result, {"pressed": False})
    if result.status == "ok" and result.result.get("pressed") is True:
        return SkillResult({"pressed": True})
    reason = result.result.get("reason")
    return SkillResult(
        {"pressed": False},
        "unreachable_target" if reason == "unreachable_target" else "placement_failure",
    )


def _drawer(ctx: SkillContext, tool: str, opening: bool) -> SkillResult:
    for _ in range(DRAWER_TRIES):
        drawer = ctx.observation["drawer"]
        open_m = drawer["open_m"]
        remaining = DRAWER_OPEN_M - open_m if opening else open_m
        if remaining <= 0.008:
            return SkillResult({"moved": True})
        handle = drawer["handle"]
        result = ctx.call(
            tool,
            {
                "observation_id": ctx.observation["observation_id"],
                "x_m": handle["x_m"],
                "y_m": handle["y_m"],
                "distance_m": round(min(max(remaining, 0.005), 0.1), 4),
            },
        )
        if result.status == "rejected":
            return _rejected(result, {"moved": False})
        if ctx.observe() is None:
            return SkillResult({"moved": False}, "missing_observation")
        if result.status != "ok":
            return SkillResult({"moved": False}, "unreachable_target")
    drawer = ctx.observation["drawer"]
    done = drawer["open_m"] >= 0.05 if opening else drawer["open_m"] <= 0.008
    return SkillResult({"moved": done}, None if done else "placement_failure")


def open_drawer(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``open-drawer@1``: hook the handle and pull the drawer open."""
    return _drawer(ctx, "pull_drawer", opening=True)


def close_drawer(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``close-drawer@1``: push the drawer shut by its handle."""
    return _drawer(ctx, "push_drawer", opening=False)


def test_weight(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``test-weight@1``: grip the object, lift it a little, feel whether it is too heavy to
    carry, set it back down where it was and let go."""
    estimate = ctx.observation["object_pose_estimate"]
    result = ctx.call(
        "lift_test",
        {
            "observation_id": ctx.observation["observation_id"],
            "x_m": estimate["x_m"],
            "y_m": estimate["y_m"],
            "yaw_deg": estimate["yaw_deg"],
            "grasp_height_m": parameters["grasp_height_m"],
        },
    )
    if result.status == "rejected":
        return _rejected(result, {"heavy": False})
    if ctx.observe() is None:
        return SkillResult({"heavy": False}, "missing_observation")
    return SkillResult({"heavy": result.result.get("heavy") is True})


#: This library's skill bodies, registered with the harness by ``uzumaki_skills.register``.
BODIES = {
    "push-to@1": push_to,
    "sweep-aside@1": sweep_aside,
    "stack-on@1": stack_on,
    "press-button@1": press_button,
    "test-weight@1": test_weight,
    **STEP_BODIES,
}
#: The drawer skills as they were before the steps: one hook-and-stroke tool each
#: (``pull_drawer``, ``push_drawer``). Kept to compare the recipes with.
LEGACY_BODIES = {
    "open-drawer@1": open_drawer,
    "close-drawer@1": close_drawer,
}
