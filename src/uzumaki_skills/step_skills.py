"""Bodies of the furniture steps (``reach``, ``grab``, ``pull``, ``push``, ``let-go``) and of the
recipes over them (``open-drawer``, ``close-drawer``).

A step takes a resolved target: ``target_id`` (a handle id), or ``point_u`` and ``point_v`` (a
point in the scene image; see ``uzumaki_skills.steps``). Skill inputs are flat scalars, so the
tool's ``{"id": ...}`` / ``{"point": [u, v]}`` is built here. Turning "the drawer with the
blue handle" into a target is the planner's job.

Each step reports ``done`` from its tool's own check and, when not done, a ``reason``:
``unreachable``, ``misgrasp``, ``slipped``, ``stuck`` or ``rejected``. The attempt diagnostic
the harness sees is the nearest protocol outcome (``slipped`` is a ``misgrasp``, ``stuck`` a
``placement_failure``).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from uzumaki.baseline import SkillContext, SkillResult

#: How far a recipe opens a drawer (its travel is 7 cm; 5 cm counts as open).
OPEN_TO_M = 0.065
SHUT_M = 0.008
OPEN_M = 0.05
#: Step reasons -> protocol attempt diagnostics.
DIAGNOSTIC = {
    "unreachable": "unreachable_target",
    "misgrasp": "misgrasp",
    "slipped": "misgrasp",
    "stuck": "placement_failure",
    "rejected": "tool_rejected",
    "missing_observation": "missing_observation",
    "ambiguous": "ambiguous_goal",
}
_TOOL_REASONS = {
    "unreachable_target": "unreachable",
    "misgrasp": "misgrasp",
    "slipped": "slipped",
    "stuck": "stuck",
}


def _report(done: bool, reason: str | None = None, **extra: Any) -> SkillResult:
    outputs = {"done": done, "reason": reason or "", **extra}
    return SkillResult(outputs, None if done else DIAGNOSTIC.get(reason or "", "tool_rejected"))


def _call(ctx: SkillContext, tool: str, arguments: dict[str, Any]) -> tuple[bool, str | None]:
    """Call a step tool; ``(done, reason)`` from its reply, after a fresh observation."""
    result = ctx.call(tool, {"observation_id": ctx.observation["observation_id"], **arguments})
    reason = result.result.get("reason")
    if result.status == "rejected":
        if reason == "unreachable_target":
            return False, "unreachable"
        return False, "rejected"
    if ctx.observe() is None:
        return False, "missing_observation"
    if result.status == "ok":
        return True, None
    return False, _TOOL_REASONS.get(str(reason), "rejected")


def _handle(ctx: SkillContext, target: Mapping[str, Any]) -> dict[str, Any] | None:
    """The observation's entry for a target given by id (``None`` for a point or unknown id)."""
    for handle in ctx.observation.get("handles") or []:
        if handle["id"] == target.get("id"):
            return dict(handle)
    return None


def _target(parameters: Mapping[str, Any]) -> dict[str, Any]:
    """``{"id": ...}`` or ``{"point": [u, v]}`` from the flat skill inputs (``target_id``, or
    ``point_u`` and ``point_v``); empty when none is given, and both forms at once is refused
    by the tool as an unknown target."""
    target: dict[str, Any] = {}
    if "target_id" in parameters:
        target["id"] = parameters["target_id"]
    if "point_u" in parameters or "point_v" in parameters:
        target["point"] = [parameters.get("point_u"), parameters.get("point_v")]
    return target


def reach(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``reach@1``: bring the open hand above the target, ready to grab it."""
    done, reason = _call(ctx, "reach", {"target": _target(parameters)})
    return _report(done, reason)


def grab(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``grab@1``: close the hand on the target; done only if the hand's check says it holds."""
    done, reason = _call(ctx, "grab", {"target": _target(parameters)})
    return _report(done, reason)


def pull(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``pull@1``: pull what the hand holds ``distance_m`` toward the robot; done if it moved
    and the grip held."""
    done, reason = _call(ctx, "pull", {"distance_m": float(parameters["distance_m"])})
    return _report(done, reason)


def push(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``push@1``: push the target (a handle or a drawer front) ``distance_m`` away with the
    closed hand; done if it moved."""
    arguments = {"target": _target(parameters), "distance_m": float(parameters["distance_m"])}
    done, reason = _call(ctx, "push_target", arguments)
    return _report(done, reason)


def let_go(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``let-go@1``: open the hand, back off and return to ready."""
    done, reason = _call(ctx, "let_go", {})
    return _report(done, reason)


# ---------------------------------------------------------------------------------- recipes
def _recipe_target(ctx: SkillContext, parameters: Mapping[str, Any]) -> dict[str, Any] | None:
    """The recipe's target: as given, or the only handle in view."""
    target = _target(parameters)
    if target:
        return target
    handles = ctx.observation.get("handles") or []
    return {"id": handles[0]["id"]} if len(handles) == 1 else None


def _opening(ctx: SkillContext, target: Mapping[str, Any]) -> float | None:
    handle = _handle(ctx, target)
    return None if handle is None else float(handle["opening_m"])


def open_drawer(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``open-drawer@1``: grab (which first brings the hand over the handle, as ``reach``
    does), pull, let go; grab again once if the grip slips. A skill may use four tools at
    most, observe included, so the recipe leaves ``reach`` to ``grab``."""
    target = _recipe_target(ctx, parameters)
    if target is None:
        return _report(False, "ambiguous", opening_m=0.0)
    reason: str | None = None
    for _ in range(2):
        done, reason = _call(ctx, "grab", {"target": target})
        if not done:
            return _report(False, reason, opening_m=_opening(ctx, target) or 0.0)
        opening = _opening(ctx, target) or 0.0
        distance = round(min(max(OPEN_TO_M - opening, 0.005), 0.1), 4)
        pulled, reason = _call(ctx, "pull", {"distance_m": distance})
        _call(ctx, "let_go", {})
        opening = _opening(ctx, target) or 0.0
        if opening >= OPEN_M:
            return _report(True, opening_m=opening)
        if reason != "slipped":
            break
    return _report(False, reason or "stuck", opening_m=_opening(ctx, target) or 0.0)


def close_drawer(ctx: SkillContext, parameters: Mapping[str, Any]) -> SkillResult:
    """``close-drawer@1``: reach, then push the drawer shut (once more if it stops short)."""
    target = _recipe_target(ctx, parameters)
    if target is None:
        return _report(False, "ambiguous", opening_m=0.0)
    done, reason = _call(ctx, "reach", {"target": target})
    if not done:
        return _report(False, reason, opening_m=_opening(ctx, target) or 0.0)
    for _ in range(2):
        opening = _opening(ctx, target)
        if opening is not None and opening <= SHUT_M:
            return _report(True, opening_m=opening)
        distance = round(min(max(opening or OPEN_TO_M, 0.005), 0.1), 4)
        done, reason = _call(ctx, "push_target", {"target": target, "distance_m": distance})
        if not done and reason != "stuck":
            return _report(False, reason, opening_m=_opening(ctx, target) or 0.0)
    opening = _opening(ctx, target) or 0.0
    shut = opening <= SHUT_M
    return _report(shut, None if shut else "stuck", opening_m=opening)


BODIES = {
    "reach@1": reach,
    "grab@1": grab,
    "pull@1": pull,
    "push@1": push,
    "let-go@1": let_go,
    "open-drawer@1": open_drawer,
    "close-drawer@1": close_drawer,
}
