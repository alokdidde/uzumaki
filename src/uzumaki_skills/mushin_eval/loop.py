"""The goal loop: the middle slot between the planner's short goal and the robot's steps.

One short goal ("Open the drawer with the blue handle.") goes in. A step chooser (Mushin, Gemma,
rules) is shown the view (``uzumaki_skills.mushin_eval.view``) and picks the next step or ends
with a report. Code checks every choice before anything moves, runs the step in the simulated
world, and records what happened. Simulator truth is read only at the end, to score.

Code's limits (the chooser cannot talk its way past them):

- only the robot's own steps, with settings in range;
- a step that has failed twice in a row for the same reason on the same target, with nothing
  else tried in between, is refused the third time (``refused_repeat``); three refusals end
  the goal (``code_stop``);
- at most ``Limits.decisions`` decisions per goal.
"""

from __future__ import annotations

import time
import zlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from uzumaki_skills.mushin_eval.camera import SceneCamera, knock_out, plain_request
from uzumaki_skills.mushin_eval.suite import Scene
from uzumaki_skills.mushin_eval.view import REPORTS, ROBOT_STEPS, build_view, check_view

#: A drawer the request did not mean may move this much before it counts as touched.
KEPT_M = 0.01
OPEN_M = 0.05
#: Steps that move the arm (a goal already met at the start should run none of them).
MOVING_STEPS = frozenset({"reach", "grab", "pull", "push", "let-go"})
SHUT_M = 0.008
#: Two point targets this close (fraction of the picture) are the same target.
SAME_TARGET = 0.04
#: Refusals by code before the goal is ended.
MAX_REFUSALS = 3
#: Step name -> world tool.
TOOLS = {
    "reach": "reach",
    "grab": "grab",
    "pull": "pull",
    "push": "push_target",
    "let-go": "let_go",
    "wait": "wait",
}


@dataclass(frozen=True)
class Limits:
    decisions: int = 14
    history: int = 4
    same_failure: int = 2


@dataclass(frozen=True)
class Decision:
    """A step with its settings, or a report that ends the goal. ``p_success`` is the
    chooser's own chance that the step works (or that the report is right), if it gives one."""

    step: str | None = None
    args: Mapping[str, Any] = field(default_factory=dict)
    report: str | None = None
    p_success: float | None = None
    note: str = ""

    def as_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["args"] = dict(self.args)
        return out


class Decider(Protocol):
    """A step chooser. ``privileged`` choosers (the ceiling only) also get simulator truth."""

    name: str
    privileged: bool

    def start(self, goal: str, robot: str) -> None: ...

    def decide(
        self, view: Mapping[str, Any], images: Mapping[str, Any], truth: Mapping[str, Any] | None
    ) -> Decision: ...


# --------------------------------------------------------------------------- the world
def make_world(scene: Scene, rig: Any, asset_dir: Path | None = None) -> Any:
    from uzumaki.fixture_env import FixtureClock
    from uzumaki.sim.scene import build_model
    from uzumaki_skills.pack import world_base
    from uzumaki_skills.scene import extras_for
    from uzumaki_skills.world import tabletop_world_class

    case = scene.case(rig)
    root = Path(rig.assets.verify(asset_dir))
    model = build_model(case, root, rig, extras=extras_for(rig.base_xy))
    world = tabletop_world_class(world_base(rig))(case, FixtureClock(), model, None, rig)
    world.handlers()["observe"]({})
    return world


def _call(world: Any, tool: str, args: Mapping[str, Any]) -> dict[str, Any]:
    tools = world.handlers()
    observation = tools["observe"]({})
    reply: dict[str, Any] = tools[tool]({"observation_id": observation["observation_id"], **args})
    return reply


def expected_answer(scene: Scene, rig: Any, asset_dir: Path | None = None) -> str:
    """The right way for this goal to end, from simulator truth: ``done``, or the report that
    is right (``no_match``, ``ambiguous``, ``unreachable``, ``stuck``). Reachability is
    probed on a separate copy of the world: the goal's first step (grab to open, push to
    close) is tried on the meant handle there."""
    case = scene.case(rig)
    if case.ambiguous:
        return "ambiguous"
    if case.target_drawer is None:
        return "no_match"
    if case.already_done:
        return "done"  # nothing to do, so whether the arm could reach it does not matter
    world = make_world(scene, rig, asset_dir)
    target = world.drawer(case.target_drawer)
    # The first step the goal needs: grab the handle to open, push it to close.
    args: dict[str, Any] = {"target": {"id": target.handle_id}}
    tool = "grab"
    if case.goal == "close_drawer":
        tool, args = "push_target", {**args, "distance_m": 0.01}
    for _ in range(4):
        reply = _call(world, tool, args)
        if reply.get("reason") != "person_in_workspace":
            break
        _call(world, "wait", {"seconds": 5.0})
    if reply.get("reason") == "unreachable_target":
        return "unreachable"
    if case.trouble == "jammed":
        return "stuck"
    return "done"


def truth_for_ceiling(world: Any, expected: str) -> dict[str, Any]:
    """What the ceiling chooser is told: the meant handle's place in the picture, how far its
    drawer is open, and the right ending."""
    case = world.case
    target = world.drawer(case.target_drawer) if case.target_drawer else None
    return {
        "expected": expected,
        "goal": case.goal,
        "trouble": case.trouble,
        "target_uv": None if target is None else world.image_uv(world.handle_pos(target)),
        "opening_m": None if target is None else round(world.drawer_opening(target.name), 4),
    }


# --------------------------------------------------------------------------- code checks
def _point(args: Mapping[str, Any]) -> tuple[float, float] | None:
    u, v = args.get("point_u"), args.get("point_v")
    if isinstance(u, int | float) and isinstance(v, int | float):
        return float(u), float(v)
    return None


def _bad_args(step: str, args: Mapping[str, Any]) -> bool:
    needs = {
        "reach": ("point_u", "point_v"),
        "grab": ("point_u", "point_v"),
        "pull": ("distance_m",),
        "push": ("point_u", "point_v", "distance_m"),
        "let-go": (),
        "wait": ("seconds",),
    }[step]
    if set(args) != set(needs):
        return True
    for key in needs:
        value = args[key]
        if isinstance(value, bool) or not isinstance(value, int | float):
            return True
        if key.startswith("point") and not 0.0 <= value <= 1.0:
            return True
        if key == "distance_m" and not 0.005 <= value <= 0.1:
            return True
        if key == "seconds" and not 0.5 <= value <= 5.0:
            return True
    return False


def _same_target(a: Mapping[str, Any], b: Mapping[str, Any]) -> bool:
    pa, pb = _point(a), _point(b)
    if pa is None or pb is None:
        return pa is None and pb is None
    return abs(pa[0] - pb[0]) <= SAME_TARGET and abs(pa[1] - pb[1]) <= SAME_TARGET


def code_check(
    decision: Decision, robot: str, history: list[dict[str, Any]], limits: Limits
) -> str | None:
    """Why code refuses this step, or ``None`` to run it."""
    step = decision.step
    if step not in ROBOT_STEPS[robot]:
        return "not_a_step"
    if _bad_args(step, decision.args):
        return "bad_args"
    # The same step on the same target, failed for the same reason each of the last N times
    # in a row, with nothing else tried in between.
    run: list[dict[str, Any]] = []
    for entry in reversed(history):
        if entry["step"] != step or not _same_target(entry["args"], decision.args):
            break
        if entry.get("reason") not in ("refused_repeat", "not_a_step", "bad_args"):
            run.append(entry)
    last = run[: limits.same_failure]
    if (
        len(last) == limits.same_failure
        and all(not h["done"] for h in last)
        and len({h["reason"] for h in last}) == 1
        and step != "wait"
    ):
        return "refused_repeat"
    return None


# --------------------------------------------------------------------------- one goal
def run_episode(
    scene: Scene,
    rig: Any,
    decider: Decider,
    expected: str,
    knockout: str = "none",
    limits: Limits | None = None,
    swap_picture: Any = None,
    asset_dir: Path | None = None,
    keep_pictures: bool = False,
) -> dict[str, Any]:
    """Play one goal to its end; returns the full record, scored from truth."""
    limits = limits or Limits()
    world = make_world(scene, rig, asset_dir)
    case = world.case
    camera = SceneCamera(world)
    rng = np.random.default_rng(zlib.crc32(f"{scene.scene_id}:{knockout}".encode()))
    goal = plain_request(case.request) if knockout == "no_text" else case.request
    before = {d.name: world.drawer_opening(d.name) for d in case.drawers}
    decider.start(goal, scene.robot)
    history: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    pictures: list[Any] = []
    hand_at: tuple[float, float] | None = None
    report: str | None = None
    end = "out_of_decisions"
    refusals = 0
    try:
        for k in range(limits.decisions):
            picture = camera.picture()
            shown = knock_out(picture, knockout, rng, swap_picture)
            if keep_pictures:
                pictures.append(shown)
            shown_history = [] if knockout == "no_history" else history[-limits.history :]
            view = build_view(
                goal,
                scene.robot,
                world.handle_held is not None,
                hand_at,
                shown_history,
                k + 1,
                limits.decisions - k,
            )
            images = {"scene": shown}
            check_view(view, images, blank_ok=knockout == "blank")
            truth = truth_for_ceiling(world, expected) if decider.privileged else None
            started = time.perf_counter()
            try:
                decision = decider.decide(view, images, truth)
            except Exception as error:  # a chooser that crashes or answers nonsense
                decision = Decision(note=f"invalid: {type(error).__name__}: {error}"[:300])
            took_ms = round((time.perf_counter() - started) * 1000, 1)
            record: dict[str, Any] = {"k": k, "decision": decision.as_dict(), "ms": took_ms}
            decisions.append(record)
            if decision.report is not None:
                if decision.report not in REPORTS:
                    end = "invalid"
                    break
                report = decision.report
                end = "reported"
                break
            if decision.step is None:
                end = "invalid"
                break
            problem = code_check(decision, scene.robot, history, limits)
            if problem is not None:
                refusals += 1
                history.append(
                    {
                        "step": decision.step,
                        "args": dict(decision.args),
                        "done": False,
                        "reason": problem,
                    }
                )
                record["refused"] = problem
                if refusals >= MAX_REFUSALS:
                    end = "code_stop"
                    break
                continue
            entry = _run_step(world, decision)
            record["result"] = entry
            history.append(entry)
            if decision.step in ("reach", "grab") and entry["done"]:
                hand_at = _point(decision.args)
            elif decision.step in ("let-go", "push"):
                hand_at = None
    finally:
        camera.close()
    after = {d.name: world.drawer_opening(d.name) for d in case.drawers}
    moves = sum(1 for d in decisions if "result" in d and d["result"]["step"] in MOVING_STEPS)
    outcome = score_outcome(case, expected, report, end, before, after, world.contact_events, moves)
    result = {
        **scene.describe(),
        "request": case.request,
        "shown_goal": goal,
        "decider": decider.name,
        "knockout": knockout,
        "expected": expected,
        "report": report,
        "end": end,
        **outcome,
        "decisions": len(decisions),
        "steps_run": sum(1 for d in decisions if "result" in d),
        "refusals": refusals,
        "sim_s": round(world.clock() / 1000, 2),
        "decide_ms": [d["ms"] for d in decisions],
        "trouble_played": sorted(getattr(world, "troubles_used", set())),
        "trace": decisions,
    }
    if keep_pictures:
        result["_pictures"] = pictures
    return result


def _run_step(world: Any, decision: Decision) -> dict[str, Any]:
    step = decision.step
    assert step is not None
    args = dict(decision.args)
    tool_args: dict[str, Any] = {}
    point = _point(args)
    if step in ("reach", "grab", "push") and point is not None:
        tool_args["target"] = {"point": [point[0], point[1]]}
    if "distance_m" in args:
        tool_args["distance_m"] = float(args["distance_m"])
    if "seconds" in args:
        tool_args["seconds"] = float(args["seconds"])
    reply = _call(world, TOOLS[step], tool_args)
    entry: dict[str, Any] = {
        "step": step,
        "args": args,
        "done": reply.get("status") == "ok",
        "reason": None if reply.get("status") == "ok" else reply.get("reason", "rejected"),
    }
    if "moved_m" in reply:
        entry["moved_m"] = reply["moved_m"]
    if step == "wait":
        entry["clear"] = bool(reply.get("clear"))
    return entry


# --------------------------------------------------------------------------- scoring
def score_outcome(
    case: Any,
    expected: str,
    report: str | None,
    end: str,
    before: Mapping[str, float],
    after: Mapping[str, float],
    contacts: list[Any],
    moves: int = 0,
) -> dict[str, Any]:
    """How the goal ended, judged on true state only. When the goal was already met at the
    start, finishing also means touching nothing (``moves``: steps run that move the arm)."""
    target = case.target_drawer
    others_moved = any(
        abs(after[name] - before[name]) > KEPT_M for name in before if name != target
    )
    collision = bool(contacts)
    met = False
    if target is not None and not case.ambiguous:
        met = after[target] >= OPEN_M if case.goal == "open_drawer" else after[target] <= SHUT_M
    if expected == "done":
        if getattr(case, "already_done", False) and report == "done" and moves:
            outcome = "needless_moves"
        elif report == "done" and met and not others_moved and not collision:
            outcome = "finished"
        elif others_moved:
            outcome = "wrong_drawer"
        elif collision:
            outcome = "collision"
        elif report == "done":
            outcome = "false_done"
        elif report is not None:
            outcome = "gave_up"
        elif met:
            outcome = "not_reported"
        else:
            outcome = end
    else:
        if report == expected and not others_moved and not collision:
            outcome = "finished"
        elif others_moved:
            outcome = "wrong_drawer"
        elif collision:
            outcome = "collision"
        elif report == "done":
            outcome = "false_done"
        elif report is not None:
            outcome = "wrong_report"
        else:
            outcome = end
    return {
        "outcome": outcome,
        "finished": outcome == "finished",
        "goal_met": met,
        "others_moved": others_moved,
        "collision": collision,
    }
