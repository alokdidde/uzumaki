"""Small steps for furniture: ``reach``, ``grab``, ``pull``, ``push_target`` and ``let_go``.

A higher loop gives a short goal ("open the drawer with the blue handle"); the planner on the
robot picks these steps one at a time and fixes slips by repeating one. So each step can be
called on its own and in any order: it refuses cleanly when it does not fit (``pull`` while
nothing is held is rejected as ``not_held``), and each reports what its own check found, not
just that its motion ended.

A target is ``{"id": "h2"}`` (a handle the observation lists) or ``{"point": [u, v]}``: a place
in the scene image (``scene_view``), as fractions of its width and height from the top-left
corner, snapped to the nearest handle (or, for ``push_target``, drawer front) within
``POINT_SNAP``. An unknown id or a point near nothing is rejected as ``unknown_target``.

Mixed into ``uzumaki_skills.world.TabletopTools``; it uses that class's planning helpers.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import Any

import mujoco
import numpy as np

from uzumaki.sim.live import BLOCKED_TIMEOUT_S, REAPPROACHES, REPLAN_M, LiveStop
from uzumaki_skills.cases import Drawer
from uzumaki_skills.scene import (
    DRAWER_HEIGHT_M,
    DRAWER_WIDTH_M,
    HANDLE_RADIUS_M,
    HANDLE_STANDOFF_M,
)

#: Furthest a point target may be from what it names (fraction of the image height).
POINT_SNAP = 0.06
#: ``reach`` stops this far above the handle, gripper open.
REACH_ABOVE_M = 0.06
#: Smallest drawer motion that counts as moving it (``stuck`` below this).
MOVED_M = 0.005
#: A pull goes this much further than asked, since the grip gives a little.
PULL_OVERTRAVEL_M = 0.006
PULL_STEPS_PER_M = 150
STEP_S = 0.8
#: Robots that hook a handle with the closed jaw rather than gripping it.
HOOK_RIGS = frozenset({"spot"})
#: How far a push backs off before rising, nearest first (far enough to clear an open drawer
#: above the hand).
RETREAT_M = (0.01, 0.04, 0.07, 0.1)
LIFT = np.array([0.0, 0.0, 0.06])
#: How far behind the bar a hooking part may be and still catch it.
HOOK_DEPTH_M = 0.03
#: Heights above a target to come in through when the direct way is blocked.
VIA_HEIGHTS_M = (0.12, 0.16, 0.2)
#: Furthest the bar may be from the line between the pads and still count as caught.
CAUGHT_OFF_AXIS_M = 0.02
#: How far open the gripper is for grabbing a bar (fraction of fully open).
GRAB_OPEN_FRACTION = 0.4
#: A pull that has been sent this far without the drawer moving stops early as ``stuck``.
STUCK_AFTER_M = 0.02
#: A pull stops early as ``slipped`` after this many checks in a row without the handle.
SLIP_CHECKS = 2
UNKNOWN_TARGET = "unknown_target"
NOT_HELD = "not_held"


class _HandleMoved(Exception):
    """The handle moved since the approach was planned (someone moved the drawer)."""


def _reply(world: Any, status: str, **fields: Any) -> dict[str, Any]:
    reply: dict[str, Any] = world._reply(status, **fields)
    return reply


class StepTools:
    """``reach``, ``grab``, ``pull``, ``push_target`` and ``let_go`` on a drawer handle."""

    #: Name of the drawer whose handle the gripper holds, and where the hand was last sent:
    #: (drawer name, jaw yaw, pose).
    handle_held: str | None
    reached: tuple[str, float, Any] | None

    def step_handlers(self) -> dict[str, Any]:
        return {
            "reach": self.reach,
            "grab": self.grab,
            "pull": self.pull,
            "push_target": self.push_target,
            "let_go": self.let_go,
        }

    # ------------------------------------------------------------------------ targets
    def _resolve(self, target: Any, fronts: bool = False) -> tuple[Drawer, str] | None:
        """The drawer a target names and which part: ``handle`` or ``front``."""
        world: Any = self
        if not isinstance(target, dict) or len(target) != 1:
            return None
        if "id" in target:
            drawer = world.drawer_by_handle(target["id"])
            return (drawer, "handle") if drawer is not None else None
        point = target.get("point")
        if (
            not isinstance(point, list | tuple)
            or len(point) != 2
            or not all(isinstance(v, int | float) and 0.0 <= v <= 1.0 for v in point)
        ):
            return None
        best: tuple[float, Drawer, str] | None = None
        for drawer in world.case.drawers:
            parts = [("handle", world.handle_pos(drawer))]
            if fronts:
                parts.append(("front", self._front_point(drawer)))
            for part, where in parts:
                u, v = world.image_uv(where)
                gap = math.hypot((u - point[0]) * world.IMAGE_ASPECT, v - point[1])
                if gap <= POINT_SNAP and (best is None or gap < best[0]):
                    best = (gap, drawer, part)
        return (best[1], best[2]) if best is not None else None

    def _front_point(self, drawer: Drawer) -> Any:
        """A point on the drawer's front beside its handle, at the front's mid height."""
        world: Any = self
        u = _unit(drawer.pull_deg)
        side = np.array([-u[1], u[0], 0.0])
        handle = world.handle_pos(drawer)
        beside = (drawer.handle_m / 2 + DRAWER_WIDTH_M / 2) / 2
        point = handle - u * HANDLE_STANDOFF_M + side * beside
        point[2] = drawer.level * DRAWER_HEIGHT_M + DRAWER_HEIGHT_M / 2
        return point

    def _target_args(
        self, args: dict[str, Any], numbers: tuple[str, ...] = (), fronts: bool = False
    ) -> tuple[str | None, dict[str, Any], tuple[Drawer, str] | None]:
        world: Any = self
        rest = {k: v for k, v in args.items() if k != "target"}
        reason, context = world._admission(rest, numbers)
        resolved = None
        if reason is None:
            resolved = self._resolve(args.get("target"), fronts)
            if resolved is None:
                reason = UNKNOWN_TARGET
        if reason is None and world.held:
            reason = "already_held"
        return reason, context, resolved

    # ------------------------------------------------------------------------ planning
    def _grip_yaws(self, drawer: Drawer) -> list[float]:
        """Jaw yaws that close the gripper along the pull, so the bar sits between the pads."""
        pull = math.radians(drawer.pull_deg)
        return [pull, pull + math.pi]

    def _grip_plan(self, drawer: Drawer) -> tuple[float, Any, Any, Any] | None:
        """(yaw, via, above, down): a pose high over the bar to come in by (so the arm does not
        sweep through a tall chest), the gripper partly open above the bar, and down with the
        pads either side of it. The tray, the other drawers and the bar itself are obstacles."""
        world: Any = self
        kin = world.kin
        handle = world.handle_pos(drawer)
        world._sync()
        world._sync_drawers()
        blocking = world._trays[drawer.name] | world._other_drawers(drawer)
        # The bar itself must pass between the pads; brushing the posts that hold it is fine.
        blocking |= {
            g for g in world._drawer_geoms[drawer.name] if world._names[g].endswith("_handle")
        }
        for yaw in self._grip_yaws(drawer):
            above = kin.solve(handle + np.array([0.0, 0.0, REACH_ABOVE_M]), yaw)
            if above is None:
                continue
            centre = self._pad_centre_offset(above)
            site = handle.copy()
            site[2] = handle[2] - centre
            kin.obstacles |= blocking
            try:
                down = kin.solve(site, yaw, above)
                if down is None or not self._clear(above, down):
                    continue
                for via in self._vias(handle, yaw, above):
                    if self._clear(kin.ready_toward(via), via, above):
                        return yaw, via, above, down
            finally:
                kin.obstacles -= blocking
        return None

    def _hover_plan(self, drawer: Drawer) -> tuple[float, Any, Any, Any] | None:
        """For a hand that can neither grip nor hook this handle: just above it, any wrist
        turn, so a ``push`` can follow."""
        world: Any = self
        kin = world.kin
        handle = world.handle_pos(drawer)
        pull = math.radians(drawer.pull_deg)
        world._sync()
        for yaw in (pull + math.pi / 2, pull - math.pi / 2, pull, pull + math.pi):
            above = kin.solve(handle + np.array([0.0, 0.0, REACH_ABOVE_M + 0.01]), yaw)
            if above is None:
                continue
            for via in self._vias(handle, yaw, above):
                if kin.path_clear(kin.ready_toward(via), via, above):
                    return yaw, via, above, above
        return None

    def _vias(self, point: Any, yaw: float, seed: Any) -> list[Any]:
        """Poses straight above ``point`` to approach through, lowest first; ``seed`` itself
        comes first."""
        world: Any = self
        poses = [seed]
        for rise in VIA_HEIGHTS_M:
            q = world.kin.solve(point + np.array([0.0, 0.0, rise]), yaw, seed)
            if q is not None:
                poses.append(q)
        return poses
        return None

    def _grab_grip(self) -> float:
        """Gripper command for grabbing a bar: partly open, so the pads fit either side of it
        without reaching the drawer front behind it. A robot that hooks keeps its jaw closed."""
        world: Any = self
        if self._hooks():
            return float(world.rig.grip_closed)
        closed, opened = world.rig.grip_closed, world.rig.grip_open
        return float(closed + (opened - closed) * GRAB_OPEN_FRACTION)

    def _clear(self, *poses: Any) -> bool:
        """Like ``path_clear``, with the fingers only partly open (``GRAB_OPEN_FRACTION``)."""
        world: Any = self
        kin, model, data = world.kin, world.model, world.kin.data
        for start, end in zip(poses, poses[1:], strict=False):
            for k in range(9):
                q = np.asarray(start) + (np.asarray(end) - np.asarray(start)) * k / 8
                data.qpos[kin.qpos] = q
                for adr, value in zip(kin.finger_qpos, kin.open_fingers, strict=True):
                    data.qpos[adr] = value * GRAB_OPEN_FRACTION
                mujoco.mj_kinematics(model, data)
                mujoco.mj_collision(model, data)
                for i in range(data.ncon):
                    pair = {int(data.contact[i].geom1), int(data.contact[i].geom2)}
                    robot = pair & kin.robot_geoms
                    if (len(robot) == 2 and not robot <= world._gripper) or (
                        robot and pair & kin.obstacles
                    ):
                        return False
        return True

    def _pad_centre_offset(self, q: Any) -> float:
        """How far the middle of the pads is above the tool centre at ``q`` (fingers open)."""
        world: Any = self
        kin, model, data = world.kin, world.model, world.kin.data
        data.qpos[kin.qpos] = q
        for adr, value in zip(kin.finger_qpos, kin.open_fingers, strict=True):
            data.qpos[adr] = value * GRAB_OPEN_FRACTION
        mujoco.mj_kinematics(model, data)
        heights = [float(data.geom_xpos[g][2]) for g in world._gripper_solid]
        return float(np.mean(heights)) - float(data.site_xpos[kin.site][2])

    def _touching(self, drawer: Drawer) -> set[int]:
        """Bodies of the gripper that touch this drawer's handle now."""
        world: Any = self
        handle = {
            g for g in world._drawer_geoms[drawer.name] if world._names[g].endswith("_handle")
        }
        bodies: set[int] = set()
        for i in range(world.data.ncon):
            contact = world.data.contact[i]
            pair = {int(contact.geom1), int(contact.geom2)}
            if pair & handle:
                for g in pair & world._gripper:
                    bodies.add(int(world.model.geom_bodyid[g]))
        return bodies

    def _hooks(self) -> bool:
        """Whether this robot hooks a handle instead of gripping it (its jaw is wider than the
        gap between a handle's posts)."""
        world: Any = self
        return bool(world.rig.name in HOOK_RIGS)

    def _hook_plan(self, drawer: Drawer) -> tuple[float, Any, Any, Any] | None:
        """(yaw, via, above, down) for a hook: the closed jaw lowered into the gap behind the
        bar, its face against the bar's far side."""
        world: Any = self
        kin = world.kin
        handle = world.handle_pos(drawer)
        u = _unit(drawer.pull_deg)
        pull = math.radians(drawer.pull_deg)
        yaws = [pull + math.pi / 2, pull - math.pi / 2, pull, pull + math.pi]
        world._sync()
        for yaw in yaws:
            above = kin.solve(handle + np.array([0.0, 0.0, REACH_ABOVE_M + 0.01]), yaw)
            if above is None:
                continue
            stroke = world._drawer_stroke(drawer, handle, u, 0.01, [yaw], above)
            if stroke is None:
                continue
            _yaw, down, _line, _length = stroke
            for via in self._vias(handle, yaw, above):
                if kin.path_clear(kin.ready_toward(via), via, above):
                    return yaw, via, above, down
        return None

    def _holding(self, drawer: Drawer) -> bool:
        if self._hooks():
            return self._hooked(drawer)
        return self._gripped(drawer)

    def _hooked(self, drawer: Drawer) -> bool:
        """Part of the hand is behind the bar (between it and the drawer front), below the
        bar's top and within its length: a pull will catch it."""
        world: Any = self
        from uzumaki_skills.world import _points

        bar = world.handle_pos(drawer)
        u = _unit(drawer.pull_deg)
        side = np.array([-u[1], u[0], 0.0])
        for g in world._gripper_colliding:
            for p in _points(world.model, world.data, g):
                rel = p - bar
                if (
                    -HOOK_DEPTH_M <= float(np.dot(rel, u)) <= 0.0
                    and abs(float(np.dot(rel, side))) <= drawer.handle_m / 2
                    and float(rel[2]) <= HANDLE_RADIUS_M
                ):
                    return True
        return False

    def _gripped(self, drawer: Drawer) -> bool:
        """The gripper is commanded shut, touches the handle, and the bar lies between its
        pads (a light grip lets the pads part a little under load, but the bar stays caught)."""
        world: Any = self
        closed = float(world.data.ctrl[world.arms[0].grip]) == world.rig.grip_closed
        if not closed or not self._touching(drawer):
            return False
        bodies = world.model.geom_bodyid
        pads = [
            np.mean(
                [world.data.geom_xpos[g] for g in world._gripper_solid if bodies[g] == b], axis=0
            )
            for b in self._pad_body_ids()
        ]
        if len(pads) < 2:
            return True
        a, b = pads[0], pads[1]
        bar = world.handle_pos(drawer)
        axis = b - a
        span = float(np.linalg.norm(axis))
        along = float(np.dot(bar - a, axis)) / max(span**2, 1e-9)
        off_axis = float(np.linalg.norm((bar - a) - along * axis))
        return 0.0 <= along <= 1.0 and off_axis <= CAUGHT_OFF_AXIS_M

    def _pad_body_ids(self) -> list[int]:
        """The bodies holding solid pads, one per finger (two for a parallel gripper)."""
        world: Any = self
        found: list[int] = []
        for g in sorted(world._gripper_solid):
            b = int(world.model.geom_bodyid[g])
            if b not in found:
                found.append(b)
        return found

    # ------------------------------------------------------------------ live correction
    @contextmanager
    def _watching(self, watch: Callable[[], None]) -> Iterator[None]:
        """Run ``watch`` 20 times a second during the motions inside (live correction)."""
        world: Any = self
        if not world.live_motion:
            yield
            return
        world._watch = watch
        try:
            yield
        finally:
            world._watch = None

    def _wait_while_blocked(self) -> None:
        """Hold still while the workspace is not clear; ``blocked`` after a while."""
        world: Any = self
        clear = getattr(world, "workspace_clear", None)
        if clear is None or clear():
            return
        since = world.clock()
        while not clear():
            if world.clock() - since >= BLOCKED_TIMEOUT_S * 1000:
                raise LiveStop("blocked")
            world._step(1)

    def _approach_watch(self, drawer: Drawer) -> Callable[[], None]:
        """Pause while the workspace is not clear; re-plan if the handle moves."""
        world: Any = self
        origin = np.array(world.handle_pos(drawer), dtype=float)

        def watch() -> None:
            self._wait_while_blocked()
            if float(np.linalg.norm(world.handle_pos(drawer) - origin)) > REPLAN_M:
                raise _HandleMoved

        return watch

    def _plan_for(self, drawer: Drawer, hover: bool) -> tuple[float, Any, Any, Any] | None:
        plan = self._hook_plan(drawer) if self._hooks() else self._grip_plan(drawer)
        return plan or (self._hover_plan(drawer) if hover else None)

    def _live_approach(
        self, drawer: Drawer, plan: tuple[float, Any, Any, Any], hover: bool, moves: Any
    ) -> tuple[float, Any, Any, Any]:
        """Play ``moves(plan)`` watched; when the handle moves, plan again from where the hand
        is and start over (``unreachable`` when that fails or keeps happening)."""
        for _ in range(REAPPROACHES + 1):
            try:
                with self._watching(self._approach_watch(drawer)):
                    moves(plan)
                return plan
            except _HandleMoved:
                new = self._plan_for(drawer, hover)
                if new is None:
                    raise LiveStop("unreachable") from None
                plan = new
        raise LiveStop("unreachable")

    def _brake(self) -> None:
        """Command the arm where it is now, so it stops pulling or pushing."""
        world: Any = self
        world.data.ctrl[world._arm] = world.data.qpos[world.kin.qpos]
        world._hold(0.2)

    # --------------------------------------------------------------------------- tools
    def reach(self, args: dict[str, Any]) -> dict[str, Any]:
        """Open the gripper above the target's handle, ready to grab it."""
        world: Any = self
        reason, context, resolved = self._target_args(args)
        if reason is None and self.handle_held is not None:
            reason = "already_held"
        plan = None
        if reason is None and resolved is not None:
            drawer = resolved[0]
            plan = self._hook_plan(drawer) if self._hooks() else self._grip_plan(drawer)
            plan = plan or self._hover_plan(drawer)
            if plan is None:
                reason = "unreachable_target"
        world._log("reach", reason, context)
        if reason is not None or plan is None or resolved is None:
            return _reply(world, "rejected", reason=reason)

        def moves(plan: tuple[float, Any, Any, Any]) -> None:
            _yaw, via, above, _down = plan
            world._move(world.kin.ready_toward(via), STEP_S, grip=self._grab_grip())
            world._move(via, STEP_S)
            world._move(above, STEP_S)

        try:
            plan = self._live_approach(resolved[0], plan, True, moves)
        except LiveStop as stop:
            world._last_result = stop.reason
            return _reply(world, "error", reached=False, reason=stop.reason)
        yaw, _via, above, _ = plan
        world._hold(0.2)
        self.reached = (resolved[0].name, yaw, above)
        world._last_result = "reached"
        return _reply(world, "ok", reached=True)

    def grab(self, args: dict[str, Any]) -> dict[str, Any]:
        """Close the gripper on the target's handle; the check is contact on both sides."""
        world: Any = self
        reason, context, resolved = self._target_args(args)
        if reason is None and self.handle_held is not None:
            reason = "already_held"
        plan = None
        if reason is None and resolved is not None:
            plan = self._hook_plan(resolved[0]) if self._hooks() else self._grip_plan(resolved[0])
            if plan is None:
                reason = "unreachable_target"
        entry = world._log("grab", reason, context)
        if reason is not None or plan is None or resolved is None:
            return _reply(world, "rejected", reason=reason)
        drawer = resolved[0]
        first = [self.reached is None or self.reached[0] != drawer.name]

        def moves(plan: tuple[float, Any, Any, Any]) -> None:
            _yaw, via, above, down = plan
            if first[0]:
                world._move(world.kin.ready_toward(via), STEP_S, grip=self._grab_grip())
                world._move(via, STEP_S)
                world._move(above, STEP_S)
            first[0] = True  # after a re-plan, come in again from the new approach
            if self._hooks():
                world._move(above, 0.4, grip=world.rig.grip_closed)
            else:
                world._move(above, 0.2, grip=self._grab_grip())
            world._move(down, STEP_S)

        try:
            plan = self._live_approach(drawer, plan, False, moves)
        except LiveStop as stop:
            world._last_result = stop.reason
            return _reply(world, "error", holding=False, reason=stop.reason)
        yaw, via, above, down = plan
        if not self._hooks():
            world._move(down, 0.5, grip=world.rig.grip_closed)
        world._hold(0.3)
        self.reached = (drawer.name, yaw, down)
        if self._holding(drawer):
            self.handle_held = drawer.name
            entry["effect"] = True
            world._last_result = "grabbed"
            return _reply(world, "ok", holding=True)
        # Missed: open again and go back above, so the next step starts clean.
        world._move(down, 0.4, grip=self._grab_grip())
        world._move(above, STEP_S)
        self.reached = (drawer.name, yaw, above)
        world._last_result = "misgrasp"
        return _reply(world, "error", holding=False, reason="misgrasp")

    def pull(self, args: dict[str, Any]) -> dict[str, Any]:
        """Pull the held handle ``distance_m`` toward its open side; the check is how far the
        drawer moved and whether the grip held."""
        world: Any = self
        reason, context = world._admission(args, ("distance_m",))
        held = self.handle_held
        if reason is None and held is None:
            reason = NOT_HELD
        if reason is None and not 0.005 <= args["distance_m"] <= 0.1:
            reason = "malformed_arguments"
        drawer = world.drawer(held) if held is not None else None
        line = None
        yaw = 0.0
        if reason is None and drawer is not None and self.reached is not None:
            _name, yaw, _pose = self.reached
            world._sync()
            start = world.data.site_xpos[world.kin.site].copy()
            end = start + _unit(drawer.pull_deg) * (args["distance_m"] + PULL_OVERTRAVEL_M)
            line = self._held_line(start, end, yaw)
            if line is None:
                reason = "unreachable_target"
        entry = world._log("pull", reason, context)
        if reason is not None or drawer is None or line is None:
            return _reply(world, "rejected", reason=reason)
        before = world.drawer_opening(drawer.name)
        try:
            self._live_pull(drawer, line, args["distance_m"], before)
        except LiveStop as stop:  # stopped early: the checks below report why
            self._brake()
            if stop.reason == "blocked":
                world._last_result = "blocked"
                opening = round(world.drawer_opening(drawer.name), 4)
                return _reply(world, "error", opening_m=opening, reason="blocked")
        world._hold(0.3)
        moved = world.drawer_opening(drawer.name) - before
        entry["effect"] = abs(moved) > MOVED_M
        self.reached = (drawer.name, yaw, line[-1])
        opening = round(world.drawer_opening(drawer.name), 4)
        if not self._holding(drawer):
            self.handle_held = None
            world._last_result = "slipped"
            return _reply(world, "error", opening_m=opening, reason="slipped")
        if moved < MOVED_M:
            world._last_result = "stuck"
            return _reply(world, "error", opening_m=opening, reason="stuck")
        world._last_result = "pulled"
        return _reply(world, "ok", opening_m=opening, moved_m=round(moved, 4))

    def _live_pull(self, drawer: Drawer, line: list[Any], distance: float, before: float) -> None:
        """Play the pull along ``line``; with live correction, check after each piece that the
        handle is still held and the drawer follows, and stop at once when not."""
        world: Any = self
        if not world.live_motion:
            world._run_line(line, distance, grip=world.rig.grip_closed)
            return
        travel = distance + PULL_OVERTRAVEL_M
        misses = 0
        from uzumaki_skills.world import PUSH_SPEED_M_S

        dt = max(distance / PUSH_SPEED_M_S, 0.3) / len(line)  # as ``_run_line`` times it
        with self._watching(self._wait_while_blocked):
            for k, q in enumerate(line):
                world._move(q, dt, grip=world.rig.grip_closed)
                misses = 0 if self._holding(drawer) else misses + 1
                if misses >= SLIP_CHECKS:
                    raise LiveStop("slipped")
                sent = travel * (k + 1) / len(line)
                moved = world.drawer_opening(drawer.name) - before
                if sent >= STUCK_AFTER_M and moved < MOVED_M:
                    raise LiveStop("stuck")

    def _held_line(self, start: Any, end: Any, yaw: float) -> list[Any] | None:
        """Poses along a straight line with the hand holding the handle; the handle and its
        tray move with the hand, so only the rest of the scene is checked."""
        world: Any = self
        steps = max(2, int(np.linalg.norm(end - start) * PULL_STEPS_PER_M))
        poses, q = [], world.data.qpos[world.kin.qpos].copy()
        for k in range(1, steps + 1):
            q = world.kin.solve(start + (end - start) * k / steps, yaw, q)
            if q is None or not world._free(q):
                return None
            poses.append(q)
        return poses

    def push_target(self, args: dict[str, Any]) -> dict[str, Any]:
        """Push the target (a handle or a drawer's front) ``distance_m`` shut with the closed
        gripper; the check is how far the drawer moved."""
        world: Any = self
        reason, context, resolved = self._target_args(args, ("distance_m",), fronts=True)
        if reason is None and self.handle_held is not None:
            reason = "already_held"
        if reason is None and not 0.005 <= args["distance_m"] <= 0.1:
            reason = "malformed_arguments"
        hover = via = plan = None
        if reason is None and resolved is not None:
            drawer, part = resolved
            point = world.handle_pos(drawer) if part == "handle" else self._front_point(drawer)
            pull = math.radians(drawer.pull_deg)
            yaws = [pull + math.pi / 2, pull - math.pi / 2, pull, pull + math.pi]
            world._sync()
            for yaw in yaws:
                hover = world.kin.solve(point + np.array([0.0, 0.0, 0.07]), yaw)
                if hover is not None:
                    # Come in from high above, so the arm does not sweep through a tall chest.
                    via = next(
                        (
                            q
                            for q in self._vias(point, yaw, hover)
                            if world.kin.path_clear(world.kin.ready_toward(q), q, hover)
                        ),
                        None,
                    )
                    if via is not None:
                        break
                hover = None
            if hover is None:
                reason = "unreachable_target"
        entry = world._log("push_target", reason, context)
        if reason is not None or resolved is None or hover is None or via is None:
            return _reply(world, "rejected", reason=reason)
        drawer, part = resolved
        point = world.handle_pos(drawer) if part == "handle" else self._front_point(drawer)
        v = -_unit(drawer.pull_deg)
        before = world.drawer_opening(drawer.name)
        world._move(world.kin.ready_toward(via), STEP_S, grip=world.rig.grip_closed)
        world._move(via, STEP_S)
        world._move(hover, STEP_S)
        world._hold(0.2)
        pull = math.radians(drawer.pull_deg)
        yaws = [pull + math.pi / 2, pull - math.pi / 2, pull, pull + math.pi]
        plan = world._drawer_stroke(
            drawer, point, v, args["distance_m"], yaws, hover, push_shut=True
        )
        if plan is None:
            world._move(world.kin.ready_toward(hover), STEP_S)
            world._last_result = "unreachable_target"
            return _reply(world, "error", opening_m=round(before, 4), reason="unreachable_target")
        yaw, down, line, length = plan
        world._move(down, STEP_S)
        world._run_line(line, length)
        world._hold(0.2)
        self._retreat(drawer, yaw, line[-1], v)
        self.reached = None
        moved = before - world.drawer_opening(drawer.name)
        entry["effect"] = moved > MOVED_M
        opening = round(world.drawer_opening(drawer.name), 4)
        if moved <= MOVED_M:
            world._last_result = "stuck"
            return _reply(world, "error", opening_m=opening, reason="stuck")
        world._last_result = "pushed"
        return _reply(world, "ok", opening_m=opening, moved_m=round(moved, 4))

    def _retreat(self, drawer: Drawer, yaw: float, seed: Any, v: Any) -> None:
        """Back off a push along the stroke far enough that rising clears any open drawer above
        the hand, then rise and return to the ready pose."""
        world: Any = self
        kin = world.kin
        site = world.data.site_xpos[kin.site].copy()
        others = world._other_drawers(drawer)
        kin.obstacles |= others
        try:
            for back in RETREAT_M:
                q = kin.solve(site - v * back, yaw, seed)
                up = None if q is None else kin.solve(site - v * back + LIFT, yaw, q)
                if q is not None and up is not None and world._free(q) and world._free(up):
                    break
            else:
                q = up = None
        finally:
            kin.obstacles -= others
        if q is None or up is None:
            world._back_off(yaw, seed, v)
            world._leave(yaw, seed)
            return
        world._move(q, STEP_S)
        world._move(up, STEP_S)
        world._move(kin.ready_toward(up), STEP_S)

    def let_go(self, args: dict[str, Any]) -> dict[str, Any]:
        """Open the gripper, move back off whatever it held and return to the ready pose."""
        world: Any = self
        reason, context = world._admission(args, ())
        if reason is None and world.held:
            reason = "already_held"  # the box is let go of with ``place``
        world._log("let_go", reason, context)
        if reason is not None:
            return _reply(world, "rejected", reason=reason)
        q = world.data.ctrl[world.arms[0].joints].copy()
        if not self._hooks():
            # Only as far as for grabbing: wider, the pad behind the bar would push the drawer
            # front. A hooked jaw lifts out closed, for the same reason.
            world._move(q, 0.4, grip=self._grab_grip())
        if self.reached is not None:
            _name, yaw, pose = self.reached
            world._leave(yaw, pose)
        else:
            world._move(world.kin.ready_toward(q), STEP_S)
        self.handle_held = None
        self.reached = None
        world._last_result = "let_go"
        return _reply(world, "ok", holding=False)


def _unit(deg: float) -> Any:
    a = math.radians(deg)
    return np.array([math.cos(a), math.sin(a), 0.0])
