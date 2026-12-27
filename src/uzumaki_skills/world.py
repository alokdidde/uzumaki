"""The ``tabletop-v1`` world: the pick-place world plus furniture and the new skills' tools.

``tabletop_world_class(base)`` mixes ``TabletopTools`` into a robot's own ``SimWorld`` class (the
plain one, Spot's or G1's), so every body keeps its stance, contact rules and grasp sensing.

Tools, beyond ``observe``, ``pick``, ``place`` and ``abort``:

- ``push``: slide the object from its estimated position toward a point, gripper closed, without
  lifting it (one straight stroke of at most ``MAX_STROKE_M``).
- ``press``: press down on the button at the estimated position until it clicks (a guarded
  descent: it stops as soon as the button reports the click, or at the end of its travel).
- ``pull_drawer`` / ``push_drawer``: grip the handle and pull it toward the robot / push the
  handle away with the closed gripper, by ``distance_m``.
- ``lift_test``: grip the object, lift it a little, feel whether it comes up with the gripper,
  set it back down and let go.
- ``look``, ``ask``, ``wait``: from the core (``uzumaki.sim.interaction``).

Contacts: as in ``pick-place-v1``, plus the gripper may touch the button cap and the drawer's
handle and front; nothing of the robot may touch the drawer housing, the grey block or the
button base; neither the robot nor the box may touch the person's hand.

Completion follows the case's goal (``uzumaki_skills.cases``), always on true physical state.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from uzumaki.fixture_env import (
    SETTLE_WINDOW_MS,
    TABLE_BOUND_M,
    WALL_MS,
    XY_TOLERANCE_M,
)
from uzumaki.sim import arm
from uzumaki.sim.interaction import InteractionTools
from uzumaki.sim.world import (
    RESTING_TOLERANCE_M,
    SimWorld,
)
from uzumaki_skills.cases import (
    BLOCK_SIDE_M,
    CLEAR_RADIUS_M,
    DRAWER_OPEN_M,
    DRAWER_SHUT_M,
    TOOLS,
    Drawer,
    TabletopCase,
)
from uzumaki_skills.scene import (
    BUTTON_BASE_HEIGHT_M,
    BUTTON_CAP_HEIGHT_M,
    BUTTON_CLICK_M,
    BUTTON_TRAVEL_M,
    HAND_RISE_M,
    HANDLE_HEIGHT_M,
    HANDLE_RADIUS_M,
    handle_height,
)
from uzumaki_skills.steps import StepTools

ACTUATING = frozenset(
    {
        "pick",
        "place",
        "push",
        "press",
        "pull_drawer",
        "push_drawer",
        "lift_test",
        "look",
        "reach",
        "grab",
        "pull",
        "push_target",
        "let_go",
    }
)
#: Tools that still make sense while the gripper holds a drawer handle.
WHILE_HOLDING_HANDLE = frozenset({"observe", "pull", "let_go", "abort", "ask", "wait"})
MAX_STROKE_M = 0.16
#: Robots that push with the gripper open (their jaw shells do not touch the box).
OPEN_PUSH_RIGS = frozenset({"spot"})
#: The stroke starts this far behind the object's near face, at this fraction of its height.
PUSH_BACKOFF_M = 0.03
PUSH_HEIGHT_FRACTION = 0.45
PUSH_TABLE_GAP_M = 0.006
#: Where the gripper stops relative to where the object's near face should end up (finger
#: thickness), and stroke speed.
PUSH_CONTACT_M = 0.012
PUSH_SPEED_M_S = 0.06
STROKE_STEPS_PER_M = 150
PRESS_STEP_M = 0.0015
PRESS_STEP_S = 0.06
PRESS_ABOVE_M = 0.015
PRESS_HOVER_M = 0.06
#: How far past the button's travel the descent may go if it has not clicked yet.
PRESS_MARGIN_M = 0.006
#: Parts within this height of the lowest one form the gripper's contact patch.
TIP_PATCH_M = 0.0015
HAND_LEAVE_S = 0.6
#: Lowest gripper part above the block's top when releasing onto it.
STACK_CLEARANCE_M = 0.004
#: Robots that hook a drawer handle with the hand open to pull it (a closed G1 hand touches
#: itself).
OPEN_HOOK_RIGS = frozenset({"g1"})
HAND_WITHDRAW_M = 0.35
#: Heaviest object any of these grippers may carry (kg); a heavy box is about 0.8 kg.
CARRY_LIMIT_KG = 0.5
DRAWER_HOVER_M = 0.07
DRAWER_CLEARANCE_M = 0.004
DRAWER_OVERTRAVEL_M = 0.004
DRAWER_BACK_OFF_M = 0.012
DRAWER_SHUT_OVERTRAVEL_M = 0.01
#: How far a drawer the request did not mean may move before the goal no longer counts.
DRAWER_KEPT_M = 0.01
#: Width over height of the scene image that ``image_uv`` and point targets refer to.
IMAGE_ASPECT = 4 / 3
#: Drawer parts the gripper may touch.
DRAWER_TOUCHABLE = ("_handle", "_front", "_post_l", "_post_r")
DRAWER_HOOK_BELOW_M = 0.008
#: Lift for ``lift_test`` (metres above the grasp) and the rise that counts as lifted.
TEST_LIFT_M = 0.03
HOVER_HEIGHTS_M = (0.06, 0.05, 0.04, 0.07)
APPROACH_S = 0.8
MOVE_S = 0.6
#: Rejection reason of every arm-moving tool while a person's hand is in the workspace.
PERSON_IN_WORKSPACE = "person_in_workspace"


class TabletopTools(StepTools, InteractionTools):
    """Mixin placed before a ``SimWorld`` class; see the module docstring."""

    TOOLS = TOOLS
    ACTUATING = ACTUATING
    IMAGE_ASPECT = IMAGE_ASPECT
    AUDITED = (
        "pick",
        "place",
        "push",
        "press",
        "pull_drawer",
        "push_drawer",
        "lift_test",
        "reach",
        "grab",
        "pull",
        "push_target",
        "let_go",
        "abort",
    )

    case: TabletopCase

    # ------------------------------------------------------------------------- set-up
    def _classify_geoms(self) -> None:
        world: Any = self
        super()._classify_geoms()  # type: ignore[misc]
        model = world.model
        site_body = int(model.site_bodyid[model.site(world.rig.site).id])
        self._gripper = {
            g for g in world._robot if world._descends(int(model.geom_bodyid[g]), site_body)
        }
        for each in world.rig.pad_bodies:
            body = model.body(each).id
            self._gripper |= {
                g for g in world._robot if world._descends(int(model.geom_bodyid[g]), body)
            }
        #: Gripper geoms that can touch the box (visual-only meshes never do).
        self._gripper_solid = {
            g
            for g in self._gripper & world._pads
            if model.geom_contype[g] or model.geom_conaffinity[g]
        }
        #: Gripper geoms that collide with anything (the parts that touch a button or table).
        self._gripper_colliding = {
            g for g in self._gripper if model.geom_contype[g] or model.geom_conaffinity[g]
        }
        names = {g: model.geom(g).name for g in range(model.ngeom)}
        drawer_parts = tuple(f"{d.name}_" for d in self.case.drawers)
        self._touchable = {
            g
            for g, n in names.items()
            if n == "button_cap" or (n.startswith(drawer_parts) and n.endswith(DRAWER_TOUCHABLE))
        }
        self._fixed = {
            g for g, n in names.items() if n.startswith(("chest", "button_base", "block"))
        }
        #: Every geom of each drawer's tray, handle included, by drawer name.
        self._drawer_geoms = {
            d.name: {g for g, n in names.items() if n.startswith(f"{d.name}_")}
            for d in self.case.drawers
        }
        self._person_hand = {g for g, n in names.items() if n.startswith("person_hand")}
        self._pushing = False
        self._block = {g for g, n in names.items() if n == "block"}
        #: Each drawer's tray without its handle: an obstacle while planning a stroke on it.
        self._trays = {
            d.name: {
                g
                for g in self._drawer_geoms[d.name]
                if names[g].endswith(("_front", "_bottom", "_side_l", "_side_r", "_back"))
            }
            for d in self.case.drawers
        }
        self._person_mocap = None
        if self._person_hand:
            self._person_mocap = int(model.body_mocapid[model.body("person_hand").id])
            self._person_start = np.array(model.body("person_hand").pos, dtype=float)
            # The hand withdraws the way its forearm points (away from the robot) and up.
            w0, _, _, z0 = model.body("person_hand").quat
            away = 2 * math.atan2(z0, w0)
            self._person_leave = np.array(
                [HAND_WITHDRAW_M * math.cos(away), HAND_WITHDRAW_M * math.sin(away), HAND_RISE_M]
            )
        self._button_qpos = self._joint_qpos("button")
        self._drawer_qpos = {d.name: self._joint_qpos(d.name) for d in self.case.drawers}
        self.clicked = False
        #: Drawers held where they are (name -> opening) while stuck (``TabletopCase.trouble``).
        self.frozen_drawers: dict[str, float] = {}
        self.handle_held = None
        self.reached = None
        self.weight_known: str | None = None
        self.answered: dict[str, Any] = {}
        self._last_estimate: tuple[float, float] | None = None
        world.kin.obstacles |= self._fixed

    def _reset(self) -> None:
        for drawer in self.case.drawers:
            adr = self._drawer_qpos[drawer.name]
            if adr is not None:
                self.data.qpos[adr] = drawer.open_m  # type: ignore[attr-defined]
        super()._reset()  # type: ignore[misc]

    def _joint_qpos(self, name: str) -> int | None:
        model = self.model  # type: ignore[attr-defined]
        try:
            return int(model.jnt_qposadr[model.joint(name).id])
        except KeyError:
            return None

    # ----------------------------------------------------------------------- physics
    def _forbidden(self, a: int, b: int) -> bool:
        world: Any = self
        pair = {a, b}
        robot = pair & world._robot
        if pair & self._person_hand and (robot or world._box in pair):
            return True
        if len(robot) == 1:
            other = (pair - robot).pop()
            if other in self._touchable:
                return not robot <= self._gripper
            if self._pushing and other == world._box:
                # Any part of the hand may push the object along; the arm may not.
                return not robot <= self._gripper
        return bool(super()._forbidden(a, b))  # type: ignore[misc]

    def _step(self, count: int) -> None:
        world: Any = self
        for _ in range(count):
            if self._person_mocap is not None and self.case.hand_leaves_ms is not None:
                elapsed = world.clock() - world.started_ms - self.case.hand_leaves_ms
                a = min(max(elapsed / (HAND_LEAVE_S * 1000), 0.0), 1.0)
                world.data.mocap_pos[self._person_mocap] = (
                    self._person_start + self._person_leave * a * a * (3 - 2 * a)
                )
            super()._step(1)  # type: ignore[misc]
            for name, opening in self.frozen_drawers.items():
                adr = self._drawer_qpos[name]
                if adr is not None:
                    model = world.model
                    world.data.qpos[adr] = opening
                    world.data.qvel[model.jnt_dofadr[model.joint(name).id]] = 0.0
            if self._button_qpos is not None and self.button_depth() >= BUTTON_CLICK_M:
                self.clicked = True

    # -------------------------------------------------------------------- true state
    def button_depth(self) -> float:
        if self._button_qpos is None:
            return 0.0
        return -float(self.data.qpos[self._button_qpos])  # type: ignore[attr-defined]

    def drawer(self, name: str | None = None) -> Drawer | None:
        """The named drawer, or (no name) the one the request means, or the only one."""
        drawers = self.case.drawers
        if name is None:
            name = self.case.target_drawer or (drawers[0].name if len(drawers) == 1 else None)
        return next((d for d in drawers if d.name == name), None)

    def drawer_by_handle(self, handle_id: Any) -> Drawer | None:
        return next((d for d in self.case.drawers if d.handle_id == handle_id), None)

    def drawer_opening(self, name: str | None = None) -> float:
        drawer = self.drawer(name)
        adr = self._drawer_qpos.get(drawer.name) if drawer is not None else None
        if adr is None:
            return 0.0
        return float(self.data.qpos[adr])  # type: ignore[attr-defined]

    def handle_pos(self, drawer: Drawer) -> Any:
        """Where the drawer's handle centre is now (x, y, z)."""
        pull = math.radians(drawer.pull_deg)
        opening = self.drawer_opening(drawer.name)
        return np.array(
            [
                drawer.chest_xy_m[0] + opening * math.cos(pull),
                drawer.chest_xy_m[1] + opening * math.sin(pull),
                handle_height(drawer),
            ]
        )

    def scene_view(self) -> tuple[float, float, float, float, float, float]:
        """The scene camera (look-at x, y, z, distance, azimuth, elevation). With drawers it looks
        at their fronts from the robot's side, since the robot's usual overview sees their backs."""
        world: Any = self
        drawers = self.case.drawers
        if not drawers:
            return tuple(world.rig.camera)
        x = sum(d.chest_xy_m[0] for d in drawers) / len(drawers)
        y = sum(d.chest_xy_m[1] for d in drawers) / len(drawers)
        return (round(x, 4), round(y, 4), 0.06, 0.55, drawers[0].pull_deg + 180.0, -32.0)

    def image_uv(self, point: Any) -> list[float]:
        """Where ``point`` appears in the scene image (the robot's overview camera at 4:3), as
        fractions of its width and height from the top-left corner."""
        world: Any = self
        x, y, z, distance, azimuth, elevation = self.scene_view()
        a, e = math.radians(azimuth), math.radians(elevation)
        forward = np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)])
        eye = np.array([x, y, z]) - distance * forward
        right = np.cross(forward, [0.0, 0.0, 1.0])
        right /= np.linalg.norm(right)
        up = np.cross(right, forward)
        rel = np.asarray(point, dtype=float) - eye
        depth = float(np.dot(rel, forward))
        focal = 0.5 / math.tan(math.radians(float(world.model.vis.global_.fovy)) / 2)
        u = 0.5 + float(np.dot(rel, right)) / depth * focal / IMAGE_ASPECT
        v = 0.5 - float(np.dot(rel, up)) / depth * focal
        return [round(u, 4), round(v, 4)]

    def handle_xy(self) -> tuple[float, float] | None:
        drawer = self.drawer()
        if drawer is None:
            return None
        x, y, _ = self.handle_pos(drawer)
        return float(x), float(y)

    def workspace_clear(self) -> bool:
        if self.case.hand_leaves_ms is None:
            return True
        world: Any = self
        elapsed: int = world.clock() - world.started_ms
        return elapsed >= self.case.hand_leaves_ms + HAND_LEAVE_S * 1000

    def answer_for(self, about: str) -> Any:
        case = self.case
        if about == "target" and case.decoy_xy_m is not None:
            x, y = case.target_xy_m
            return {"x_m": x, "y_m": y, "z_m": case.target_z(), "yaw_deg": 0.0}
        return None

    def on_answer(self, about: str, answer: Any) -> None:
        self.answered[about] = answer

    # ---------------------------------------------------------------------- observe
    def observe(self, args: dict[str, Any]) -> dict[str, Any]:
        reply: dict[str, Any] = super().observe(args)  # type: ignore[misc]
        if reply.get("status") != "ok":
            return reply
        case = self.case
        estimate = reply["object_pose_estimate"]
        coarse = case.coarse_offset_m is not None and not self.looked_closely
        if coarse and case.coarse_offset_m is not None:
            estimate["x_m"] = round(estimate["x_m"] + case.coarse_offset_m[0], 6)
            estimate["y_m"] = round(estimate["y_m"] + case.coarse_offset_m[1], 6)
        self._last_estimate = (estimate["x_m"], estimate["y_m"])
        reply["estimate_quality"] = "coarse" if coarse else "fine"
        target = reply["target_pose"]
        target["z_m"] = case.target_z()
        if case.goal in ("press", "open_drawer", "close_drawer", "clear"):
            reply["target_pose"] = None
        candidates = None
        if case.decoy_xy_m is not None and "target" not in self.answered:
            reply["target_pose"] = None
            pair = [case.target_xy_m, case.decoy_xy_m]
            if sum(map(ord, case.case_id)) % 2:
                pair.reverse()
            candidates = [
                {"x_m": x, "y_m": y, "z_m": case.target_z(), "yaw_deg": 0.0} for x, y in pair
            ]
        reply["candidate_targets"] = candidates
        reply["goal"] = {"kind": case.goal, "request": case.request}
        base = self.kin.base_xy  # type: ignore[attr-defined]
        reply["robot_base"] = {"x_m": round(float(base[0]), 4), "y_m": round(float(base[1]), 4)}
        reply["keep_clear"] = None
        if case.goal == "clear":
            reply["keep_clear"] = {
                "x_m": case.target_xy_m[0],
                "y_m": case.target_xy_m[1],
                "radius_m": round(CLEAR_RADIUS_M + case.box_size_m / 2, 4),
            }
        reply["button"] = None
        if case.button_xy_m is not None:
            reply["button"] = {
                "x_m": case.button_xy_m[0],
                "y_m": case.button_xy_m[1],
                "z_m": BUTTON_BASE_HEIGHT_M + BUTTON_CAP_HEIGHT_M,
                "pressed": self.clicked,
            }
        reply["drawer"] = None
        reply["handles"] = None
        reply["scene_view"] = None
        reply["hand"] = None
        reply["scene_truth"] = None
        if case.drawers:
            handles = []
            for drawer in sorted(case.drawers, key=lambda d: d.handle_id):
                x, y, z = self.handle_pos(drawer)
                handles.append(
                    {
                        "id": drawer.handle_id,
                        "x_m": round(float(x), 4),
                        "y_m": round(float(y), 4),
                        "z_m": round(float(z), 4),
                        "pull_deg": drawer.pull_deg,
                        "opening_m": round(self.drawer_opening(drawer.name), 4),
                    }
                )
            reply["handles"] = handles
            reply["scene_view"] = list(self.scene_view())
            over = self.drawer(self.reached[0]) if self.reached is not None else None
            held = self.drawer(self.handle_held) if self.handle_held is not None else None
            reply["hand"] = {
                "over": over.handle_id if over is not None else None,
                "holding": held.handle_id if held is not None else None,
            }
            if len(case.drawers) == 1:
                only = handles[0]
                reply["drawer"] = {
                    "handle": {k: only[k] for k in ("x_m", "y_m", "z_m")},
                    "pull_deg": only["pull_deg"],
                    "open_m": only["opening_m"],
                }
            target = self.drawer(case.target_drawer) if case.target_drawer else None
            # Simulator truth: the answer key for the rule planner and evaluation. A learned
            # planner must never be shown it (colour and size are for the cameras to find).
            reply["scene_truth"] = {
                "target_handle": target.handle_id if target is not None else None,
                "handles": {
                    d.handle_id: {
                        "color": d.color,
                        "length_m": d.handle_m,
                        "image_uv": self.image_uv(self.handle_pos(d)),
                    }
                    for d in case.drawers
                },
            }
        reply["stack_block"] = None
        if case.block_height_m is not None:
            reply["stack_block"] = {
                "x_m": case.target_xy_m[0],
                "y_m": case.target_xy_m[1],
                "top_z_m": case.block_height_m,
            }
        reply["person_in_workspace"] = not self.workspace_clear()
        reply["weight"] = self.weight_known or ("unknown" if case.looks_heavy else "light")
        reply["object_size_m"] = round(case.box_size_m, 4)
        return reply

    def _estimated_xy(self) -> tuple[float, float] | None:
        return self._last_estimate

    # ----------------------------------------------------------------------- motion
    def _sync(self) -> None:
        sync = getattr(self, "_sync_kinematics", None)
        if sync is not None:
            sync()

    def _line(self, start: Any, end: Any, yaw: float, seed: Any) -> list[Any] | None:
        """Joint poses along a straight tool-centre line (``None`` if any is out of reach)."""
        world: Any = self
        steps = max(2, int(np.linalg.norm(np.asarray(end) - start) * STROKE_STEPS_PER_M))
        poses, q = [], seed
        for k in range(1, steps + 1):
            point = np.asarray(start) + (np.asarray(end) - np.asarray(start)) * k / steps
            q = world.kin.solve(point, yaw, q)
            if q is None or not world.kin.collision_free(q):
                return None
            poses.append(q)
        return poses

    def _run_line(self, poses: list[Any], length: float, grip: float | None = None) -> None:
        world: Any = self
        dt = max(length / PUSH_SPEED_M_S, 0.3) / len(poses)
        for q in poses:
            world._move(q, dt, grip=grip)

    def _approach(self, site: Any, yaw: float, grip: float) -> tuple[Any, Any] | None:
        """Plan hover-then-down to ``site``; returns (hover, down) poses."""
        world: Any = self
        down = world.kin.solve(site, yaw)
        if down is None or not world.kin.collision_free(down):
            return None
        hover = world.kin.first(site, yaw, HOVER_HEIGHTS_M, down)
        if hover is None or not world.kin.path_clear(world.kin.ready_toward(hover), hover, down):
            return None
        return hover, down

    def _stroke_plan(self, start: Any, end: Any, yaws: list[float], open_grip: bool = False) -> Any:
        world: Any = self
        for yaw in yaws:
            approach = self._approach(start, yaw, world.rig.grip_closed)
            if approach is None:
                continue
            line = self._line(start, end, yaw, approach[1])
            if line is not None:
                return yaw, approach[0], approach[1], line
        return None

    def _tip(self, q: Any, actual_fingers: bool = False) -> tuple[float, Any]:
        """The gripper's lowest part at pose ``q``: how far it hangs below the tool centre, and
        the horizontal offset of that part from the tool centre. With ``actual_fingers`` the
        fingers are where the physics holds them now (a closed hand curls them up)."""
        world: Any = self
        model, data = world.model, world.kin.data
        data.qpos[world.kin.qpos] = q
        if actual_fingers:
            for adr in world.kin.finger_qpos:
                data.qpos[adr] = world.data.qpos[adr]
        mujoco.mj_kinematics(model, data)
        corners: list[Any] = []
        for g in self._gripper_colliding:
            corners += list(_points(model, data, g))
        site = data.site_xpos[world.kin.site]
        lowest = min(float(c[2]) for c in corners)
        patch = [c[:2] for c in corners if c[2] < lowest + TIP_PATCH_M]
        return float(site[2]) - lowest, np.mean(patch, axis=0) - site[:2]

    def _tip_below(self, q: Any) -> float:
        """How far the gripper's lowest part hangs below the tool centre at pose ``q``."""
        return self._tip(q)[0]

    def _pad_extents(self, q: Any, u: Any, below: float, fingers_open: bool) -> list[Any]:
        """For each solid pad: (lowest, highest) reach past the tool centre along ``u`` at pose
        ``q``, over the parts lower than ``below``."""
        world: Any = self
        model, data = world.model, world.kin.data
        data.qpos[world.kin.qpos] = q
        if fingers_open:
            for adr, value in zip(world.kin.finger_qpos, world.kin.open_fingers, strict=True):
                data.qpos[adr] = value
        mujoco.mj_kinematics(model, data)
        site = data.site_xpos[world.kin.site]
        extents = []
        for g in self._gripper_solid:
            centre, half = model.geom_aabb[g][:3], model.geom_aabb[g][3:]
            rot = data.geom_xmat[g].reshape(3, 3)
            reach = [
                float(np.dot(corner[:2] - site[:2], u[:2]))
                for corner in (
                    data.geom_xpos[g] + rot @ (centre + signs * half) for signs in _CORNERS
                )
                if corner[2] < below
            ]
            if reach:
                extents.append((min(reach), max(reach)))
        return extents

    def _push_plan(self, obj: Any, goal: Any, size: float, height: float) -> Any:
        """A stroke that moves an object of ``size`` at ``obj`` (x, y) so it ends at ``goal``.

        Most grippers push with the closed fingers' front. A gripper whose jaw shells do not
        touch the box (Spot's: only its pads do) pushes open, with the box between its jaws,
        driven by the pad behind it."""
        world: Any = self
        delta = goal - obj
        u2 = delta / np.linalg.norm(delta)
        u = np.array([u2[0], u2[1], 0.0])
        across = math.atan2(u2[1], u2[0]) + math.pi / 2
        along = across - math.pi / 2
        if world.rig.name in OPEN_PUSH_RIGS:
            variants = [(True, along), (True, along + math.pi)]
        else:
            variants = [(False, y) for y in (across, across + math.pi, along, along + math.pi)]
        for fingers_open, yaw in variants:
            probe = world.kin.solve(np.array([*obj, height + 0.05]), yaw)
            if probe is None:
                continue
            # Keep the lowest part of the gripper just off the tabletop.
            low_z = max(height, self._tip_below(probe) + PUSH_TABLE_GAP_M)
            if low_z > size * 0.9 + 0.03:
                continue
            low = world.kin.solve(np.array([*obj, low_z]), yaw, probe)
            if low is None:
                continue
            extents = self._pad_extents(low, u, size, fingers_open)
            if not extents:
                continue
            if fingers_open:
                behind = [e for e in extents if e[1] < 0]
                ahead = [e for e in extents if e[0] > 0]
                if not behind:
                    continue
                face = max(e[1] for e in behind)  # inner face of the pad behind the box
                # Room in front of the box before a low pad ahead (the open finger is up).
                room = (min(e[0] for e in ahead) if ahead else math.inf) - face - size
                backoff = min(PUSH_BACKOFF_M, room - 0.008)
                if backoff < 0.006:
                    continue
                offset = face + size / 2
            else:
                backoff = PUSH_BACKOFF_M
                offset = max(e[1] for e in extents) + size / 2
            # While pushing, the box centre is ``offset`` ahead of the tool centre along u.
            start = np.array([*(obj - u2 * (offset + backoff)), low_z])
            end = np.array([*(goal - u2 * offset), low_z])
            plan = self._stroke_plan(start, end, [yaw], open_grip=fingers_open)
            if plan is not None:
                return (*plan, start, end, fingers_open)
        return None

    def _go(self, hover: Any, down: Any, grip: float) -> None:
        world: Any = self
        world._move(world.kin.ready_toward(hover), APPROACH_S, grip=grip)
        world._move(hover, APPROACH_S)
        world._move(down, APPROACH_S)

    def _leave(self, yaw: float, seed: Any, grip: float | None = None) -> None:
        world: Any = self
        site = world.data.site_xpos[world.kin.site].copy()
        for rise in (0.06, 0.04, 0.03):
            up = world.kin.solve(site + np.array([0.0, 0.0, rise]), yaw, seed)
            if up is not None:
                world._move(up, MOVE_S, grip=grip)
                world._move(world.kin.ready_toward(up), MOVE_S)
                return
        world._move(world.kin.ready_toward(seed), MOVE_S, grip=grip)

    # ------------------------------------------------------------------------- tools
    def handlers(self) -> dict[str, Any]:
        base: dict[str, Any] = super().handlers()  # type: ignore[misc]
        tools = {
            **base,
            **self.interaction_handlers(),
            "push": self.push,
            "press": self.press,
            "pull_drawer": self.pull_drawer,
            "push_drawer": self.push_drawer,
            "lift_test": self.lift_test,
            **self.step_handlers(),
        }
        return {name: self._guarded(name, tool) for name, tool in tools.items()}

    def _guarded(self, name: str, tool: Any) -> Any:
        """The world refuses to move the arm while a person's hand is in the workspace,
        whatever the skill or planner decided: a call that would otherwise be admitted is
        rejected with ``person_in_workspace`` and has no effect."""

        def call(args: dict[str, Any]) -> dict[str, Any]:
            world: Any = self
            if self.handle_held is not None and name not in WHILE_HOLDING_HANDLE:
                reason, context = world._admission(
                    {"observation_id": args.get("observation_id")}, ()
                )
                if reason is None:
                    world._log(name, "already_held", context)
                    return _reply(world, "rejected", reason="already_held")
            if name in ACTUATING and not self.workspace_clear():
                reason, context = world._admission(
                    {"observation_id": args.get("observation_id")}, ()
                )
                if reason is None:
                    world._log(name, PERSON_IN_WORKSPACE, context)
                    world._last_result = PERSON_IN_WORKSPACE
                    return _reply(world, "rejected", reason=PERSON_IN_WORKSPACE)
            result: dict[str, Any] = tool(args)
            return result

        return call

    def push(self, args: dict[str, Any]) -> dict[str, Any]:
        world: Any = self
        reason, context = world._admission(args, ("x_m", "y_m", "to_x_m", "to_y_m", "size_m"))
        plan = None
        if reason is None and world.held:
            reason = "already_held"
        if reason is None and not all(
            abs(args[k]) <= TABLE_BOUND_M for k in ("x_m", "y_m", "to_x_m", "to_y_m")
        ):
            reason = "unreachable_target"
        if reason is None:
            self._sync()
            obj = np.array([args["x_m"], args["y_m"]])
            goal = np.array([args["to_x_m"], args["to_y_m"]])
            size = float(args["size_m"])
            delta = goal - obj
            length = float(np.linalg.norm(delta))
            if length < 0.003 or length > MAX_STROKE_M or not 0.01 <= size <= 0.1:
                reason = "malformed_arguments"
            else:
                height = max(world.rig.min_site_z_m, size * PUSH_HEIGHT_FRACTION)
                plan = self._push_plan(obj, goal, size, height)
                if plan is None:
                    reason = "unreachable_target"
        entry = world._log("push", reason, context)
        if reason is not None or plan is None:
            return _reply(world, "rejected", reason=reason)
        yaw, hover, down, line, start, end, fingers_open = plan
        before = world.box_pose()
        self._go(hover, down, world.rig.grip_open if fingers_open else world.rig.grip_closed)
        self._pushing = True
        try:
            self._run_line(line, float(np.linalg.norm(end - start)))
            world._hold(0.2)
            self._leave(yaw, line[-1])
        finally:
            self._pushing = False
        world._move(world.kin.ready_toward(hover), MOVE_S, grip=world.rig.grip_open)
        world.released_ms = world.clock()
        world._hold(0.3)
        entry["effect"] = world._displaced(before)
        world._last_result = "pushed" if entry["effect"] else "push_missed"
        return _reply(world, "ok", moved=bool(entry["effect"]))

    def press(self, args: dict[str, Any]) -> dict[str, Any]:
        world: Any = self
        reason, context = world._admission(args, ("x_m", "y_m"))
        plan = None
        top = BUTTON_BASE_HEIGHT_M + BUTTON_CAP_HEIGHT_M
        if reason is None and self.case.button_xy_m is None:
            reason = "unreachable_target"
        if reason is None:
            self._sync()
            x, y = args["x_m"], args["y_m"]
            bearing = math.atan2(y - world.kin.base_xy[1], x - world.kin.base_xy[0])
            for yaw in (bearing + math.pi / 2, bearing, bearing - math.pi / 2, bearing + math.pi):
                hover = world.kin.solve((x, y, top + PRESS_HOVER_M), yaw)
                if hover is not None and world.kin.path_clear(world.kin.ready_toward(hover), hover):
                    plan = yaw, hover
                    break
            if plan is None:
                reason = "unreachable_target"
        entry = world._log("press", reason, context)
        if reason is not None or plan is None:
            return _reply(world, "rejected", reason=reason)
        yaw, hover = plan
        closed = world.rig.grip_closed
        world._move(world.kin.ready_toward(hover), APPROACH_S, grip=closed)
        world._move(hover, APPROACH_S)
        world._hold(0.2)
        # With the gripper closed as it really is, put its lowest part over the cap and come
        # down in small steps until the button clicks or reaches the end of its travel.
        line = self._press_line(args["x_m"], args["y_m"], top, yaw, hover)
        if line is not None:
            for q in line:
                world._move(q, PRESS_STEP_S)
                if self.clicked:
                    break
            world._hold(0.15)
        self._leave(yaw, hover)
        entry["effect"] = self.clicked
        world._last_result = "clicked" if self.clicked else "no_click"
        if line is None:
            return _reply(world, "error", pressed=False, reason="unreachable_target")
        return _reply(world, "ok", pressed=self.clicked)

    def _press_line(self, x: float, y: float, top: float, yaw: float, seed: Any) -> Any:
        world: Any = self
        tip, offset = self._tip(seed, actual_fingers=True)
        cx, cy = x - offset[0], y - offset[1]
        start = np.array([cx, cy, top + PRESS_ABOVE_M + tip])
        end = np.array([cx, cy, top - BUTTON_TRAVEL_M - PRESS_MARGIN_M + tip])
        steps = int(round((start[2] - end[2]) / PRESS_STEP_M))
        poses, q = [], seed
        for k in range(0, steps + 1):
            q = world.kin.solve(start + (end - start) * k / steps, yaw, q)
            if q is None:
                return None
            poses.append(q)
        return poses

    def _handle_args(self, args: dict[str, Any]) -> tuple[str | None, dict[str, Any]]:
        world: Any = self
        reason, context = world._admission(args, ("x_m", "y_m", "distance_m"))
        if reason is None and self.drawer() is None:
            reason = "unreachable_target"
        if reason is None and world.held:
            reason = "already_held"
        if reason is None and not 0.005 <= args["distance_m"] <= 0.1:
            reason = "malformed_arguments"
        return reason, context

    def pull_drawer(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._move_drawer("pull_drawer", args, toward_robot=True)

    def push_drawer(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._move_drawer("push_drawer", args, toward_robot=False)

    def _move_drawer(self, tool: str, args: dict[str, Any], toward_robot: bool) -> dict[str, Any]:
        """Hook the closed gripper behind the handle and pull it toward the robot, or press it
        against the handle's near side and push it away. Planned in two steps: first to a pose
        above the handle with the gripper closed, then, with the fingers where they really are,
        the stroke itself."""
        world: Any = self
        reason, context = self._handle_args(args)
        hover = None
        drawer = self.drawer()
        pull = math.radians(drawer.pull_deg if drawer is not None else 0.0)
        u = np.array([math.cos(pull), math.sin(pull), 0.0])
        v = u if toward_robot else -u
        z = handle_height(drawer) if drawer is not None else HANDLE_HEIGHT_M
        handle = np.array([args.get("x_m", 0.0), args.get("y_m", 0.0), z])
        yaws = [pull + math.pi / 2, pull - math.pi / 2, pull, pull + math.pi]
        if reason is None:
            self._sync()
            for yaw in yaws:
                hover = world.kin.solve(handle + np.array([0.0, 0.0, DRAWER_HOVER_M]), yaw)
                if hover is not None and world.kin.path_clear(world.kin.ready_toward(hover), hover):
                    break
                hover = None
            if hover is None:
                reason = "unreachable_target"
        entry = world._log(tool, reason, context)
        if reason is not None or hover is None or drawer is None:
            return _reply(world, "rejected", reason=reason)
        before = self.drawer_opening()
        hook_open = toward_robot and world.rig.name in OPEN_HOOK_RIGS
        grip = world.rig.grip_open if hook_open else world.rig.grip_closed
        world._move(world.kin.ready_toward(hover), APPROACH_S, grip=grip)
        world._move(hover, APPROACH_S)
        world._hold(0.2)
        plan = self._drawer_stroke(
            drawer, handle, v, args["distance_m"], yaws, hover, push_shut=not toward_robot
        )
        if plan is not None:
            yaw, down, line, length = plan
            world._move(down, APPROACH_S)
            self._run_line(line, length)
            world._hold(0.2)
            self._back_off(yaw, line[-1], v)
            self._leave(yaw, line[-1])
        else:
            world._move(world.kin.ready_toward(hover), MOVE_S)
        moved = abs(self.drawer_opening() - before)
        entry["effect"] = moved > 0.005
        world._last_result = "drawer_moved" if entry["effect"] else "drawer_stuck"
        if plan is None:
            return _reply(world, "error", opening_m=round(before, 4), reason="unreachable_target")
        return _reply(world, "ok", opening_m=round(self.drawer_opening(), 4))

    def _other_drawers(self, drawer: Drawer, open_only: bool = False) -> set[int]:
        """Every geom of the other drawers: never to be touched while working on this one.
        With ``open_only``, only drawers that are open: pressing on a shut drawer's front (as
        the hand does at the end of pushing the drawer below it shut) cannot move it."""
        others: set[int] = set()
        for name, geoms in self._drawer_geoms.items():
            if name == drawer.name:
                continue
            if open_only and self.drawer_opening(name) <= DRAWER_SHUT_M:
                continue
            others |= geoms
        return others

    def _sync_drawers(self) -> None:
        """Planning model's drawers where the physics has them."""
        world: Any = self
        for adr in self._drawer_qpos.values():
            if adr is not None:
                world.kin.data.qpos[adr] = world.data.qpos[adr]

    def _back_off(self, yaw: float, seed: Any, v: Any) -> None:
        """Ease off the handle along the stroke before rising, so the gripper does not drag
        the drawer back with it."""
        world: Any = self
        site = world.data.site_xpos[world.kin.site].copy()
        q = world.kin.solve(site - v * DRAWER_BACK_OFF_M, yaw, seed)
        if q is not None and self._free(q):
            world._move(q, APPROACH_S)

    def _drawer_stroke(
        self,
        drawer: Drawer,
        handle: Any,
        v: Any,
        distance: float,
        yaws: list[float],
        seed: Any,
        push_shut: bool = False,
    ) -> Any:
        """Down pose and straight stroke that moves the handle ``distance`` along ``v``, with
        the gripper's leading face against the handle; the tray is an obstacle while planning,
        so the fingers must fit in the gap behind the handle."""
        world: Any = self
        kin = world.kin
        tray = self._trays[drawer.name] | self._other_drawers(drawer)
        # Pushing shut ends against the stop, so it may press on a little further.
        overtravel = DRAWER_SHUT_OVERTRAVEL_M if push_shut else DRAWER_OVERTRAVEL_M
        self._sync_drawers()
        for yaw in yaws:
            kin.obstacles |= tray
            try:
                probe = kin.solve(handle + np.array([0.0, 0.0, DRAWER_HOVER_M]), yaw, seed)
                if probe is None:
                    continue
                tip, _ = self._tip(probe, actual_fingers=True)
                lead, _trail = self._extent(probe, v, handle[2] + tip + 0.02)
                # The gripper's lowest part a little below the bar, so it catches the bar.
                site_z = handle[2] - HANDLE_RADIUS_M - DRAWER_HOOK_BELOW_M + tip
                start = handle - v * (HANDLE_RADIUS_M + lead + DRAWER_CLEARANCE_M)
                start[2] = site_z
                end = start + v * (distance + DRAWER_CLEARANCE_M + overtravel)
                down = kin.solve(start, yaw, probe)
                if down is None or not self._free(down) or not self._free_path(probe, down):
                    continue
            finally:
                kin.obstacles -= tray
            # The tray moves with the stroke, so only the start is checked against it; the
            # other drawers stay put, so the whole stroke must keep clear of them.
            others = self._other_drawers(drawer, open_only=push_shut)
            kin.obstacles |= others
            try:
                line = self._line_free(start, end, yaw, down)
            finally:
                kin.obstacles -= others
            if line is not None:
                return yaw, down, line, float(np.linalg.norm(end - start))
        return None

    def _extent(self, q: Any, v: Any, below: float) -> tuple[float, float]:
        """Furthest reach of the gripper's colliding parts past the tool centre along ``v``,
        forward and backward, counting parts lower than ``below``; fingers as they are."""
        world: Any = self
        model, data = world.model, world.kin.data
        data.qpos[world.kin.qpos] = q
        for adr in world.kin.finger_qpos:
            data.qpos[adr] = world.data.qpos[adr]
        mujoco.mj_kinematics(model, data)
        site = data.site_xpos[world.kin.site]
        reach = [
            float(np.dot(p[:2] - site[:2], v[:2]))
            for g in self._gripper_colliding
            for p in _points(model, data, g)
            if p[2] < below
        ]
        return (max(reach), min(reach)) if reach else (0.0, 0.0)

    def _free(self, q: Any) -> bool:
        """``collision_free`` with the fingers where the physics holds them (not fully open)."""
        world: Any = self
        kin, model, data = world.kin, world.model, world.kin.data
        data.qpos[kin.qpos] = q
        for adr in kin.finger_qpos:
            data.qpos[adr] = world.data.qpos[adr]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_collision(model, data)
        for i in range(data.ncon):
            pair = {int(data.contact[i].geom1), int(data.contact[i].geom2)}
            robot = pair & kin.robot_geoms
            if len(robot) == 2 and not robot <= self._gripper:
                return False  # a closed gripper may touch itself
            if robot and pair & kin.obstacles:
                return False
        return True

    def _free_path(self, a: Any, b: Any) -> bool:
        return all(self._free(a + (b - a) * k / 8) for k in range(9))

    def _line_free(self, start: Any, end: Any, yaw: float, seed: Any) -> list[Any] | None:
        world: Any = self
        steps = max(2, int(np.linalg.norm(end - start) * STROKE_STEPS_PER_M))
        poses, q = [], seed
        for k in range(1, steps + 1):
            q = world.kin.solve(start + (end - start) * k / steps, yaw, q)
            if q is None or not self._free(q):
                return None
            poses.append(q)
        return poses

    def place(self, args: dict[str, Any]) -> dict[str, Any]:
        """``pick-place-v1``'s place. Over the grey block, the release is raised so that no part
        of the gripper reaches below the block's top (the box drops the last few millimetres
        rather than the fingers striking the block)."""
        world: Any = self
        case = self.case
        x, y, z = args.get("x_m"), args.get("y_m"), args.get("z_m")
        if (
            case.block_height_m is not None
            and world.held
            and isinstance(x, int | float)
            and isinstance(y, int | float)
            and isinstance(z, int | float)
            and math.dist((x, y), case.target_xy_m) < BLOCK_SIDE_M
        ):
            self._sync()
            q = world.data.qpos[world.kin.qpos].copy()
            tip, _ = self._tip(q, actual_fingers=True)
            site_above_box = float(world.data.site_xpos[world.kin.site][2]) - world.box_z()
            lowest_ok = case.block_height_m + tip + STACK_CLEARANCE_M
            args = {**args, "z_m": round(max(z + site_above_box, lowest_ok), 6)}
        reply: dict[str, Any] = super().place(args)  # type: ignore[misc]
        return reply

    def box_mass(self) -> float:
        world: Any = self
        return float(world.model.body_mass[world.model.body("box").id])

    def pick(self, args: dict[str, Any]) -> dict[str, Any]:
        """``pick-place-v1``'s pick, plus the carry-load check every robot here has: a load
        above ``CARRY_LIMIT_KG`` felt through the arm's joints after lifting is set straight
        back down (``too_heavy``)."""
        world: Any = self
        reply: dict[str, Any] = super().pick(args)  # type: ignore[misc]
        heavy = self.box_mass() > CARRY_LIMIT_KG
        if reply.get("status") == "error" and heavy:
            self.weight_known = "heavy"  # it slipped out as the arm lifted: felt as too heavy
        if reply.get("status") != "ok" or not heavy:
            return reply
        grasp: arm.Grasp = world.grasp
        world._move(grasp.grasp, 0.8)
        world._move(grasp.grasp, 0.4, grip=world.rig.grip_open)
        world._move(grasp.hover, MOVE_S)
        world._move(world.kin.ready_toward(grasp.hover), MOVE_S)
        world.held = False
        world.grasp = None
        world.released_ms = world.clock()
        self.weight_known = "heavy"
        world._last_result = "too_heavy"
        return _reply(world, "error", held=False, reason="misgrasp", detail="too_heavy")

    def lift_test(self, args: dict[str, Any]) -> dict[str, Any]:
        world: Any = self
        reason, context = world._admission(args, ("x_m", "y_m", "yaw_deg", "grasp_height_m"))
        if reason is None and world.held:
            reason = "already_held"
        grasp = None
        if reason is None:
            self._sync()
            grasp = arm.plan_grasp(
                world.kin, args["x_m"], args["y_m"], args["yaw_deg"], args["grasp_height_m"], None
            )
            if grasp is None:
                reason = "unreachable_target"
        entry = world._log("lift_test", reason, context)
        if reason is not None or grasp is None:
            return _reply(world, "rejected", reason=reason)
        before = world.box_pose()
        rest_z = world.box_z()
        world._move(world.kin.ready_toward(grasp.hover), APPROACH_S, grip=world.rig.grip_open)
        world._move(grasp.hover, APPROACH_S)
        grasp = world._replan_grasp(grasp)
        assert grasp is not None
        world._move(grasp.grasp, APPROACH_S)
        world._move(grasp.grasp, 0.5, grip=world.rig.grip_closed)
        world._hold(0.3)
        site = world.data.site_xpos[world.kin.site].copy()
        up = world.kin.solve(site + np.array([0.0, 0.0, TEST_LIFT_M]), grasp.jaw_yaw, grasp.grasp)
        lifted = False
        if up is not None:
            world._move(up, 0.8)
            world._hold(0.5)
            lifted = world.box_z() - rest_z > TEST_LIFT_M * 0.6 and world._gripper_holding()
            world._move(grasp.grasp, 0.8)
        world._move(grasp.grasp, 0.4, grip=world.rig.grip_open)
        world._move(grasp.hover, MOVE_S)
        world._move(world.kin.ready_toward(grasp.hover), MOVE_S)
        world.released_ms = world.clock()
        world.lifted = world.lifted or lifted
        # Too heavy: it did not come up, or the arm felt more than it may carry.
        lifted = lifted and self.box_mass() <= CARRY_LIMIT_KG
        self.weight_known = "light" if lifted else "heavy"
        entry["effect"] = world._displaced(before) or lifted
        world._last_result = f"weight_{self.weight_known}"
        return _reply(world, "ok", heavy=not lifted)

    # --------------------------------------------------------------------- privileged
    def moved(self) -> bool:
        base = bool(super().moved())  # type: ignore[misc]
        drawer = any(abs(self.drawer_opening(d.name) - d.open_m) > 0.005 for d in self.case.drawers)
        return base or self.clicked or drawer

    def completion_holds(self, now: int) -> bool:
        world: Any = self
        case = self.case
        if not world.goal_active or now >= world.started_ms + WALL_MS:
            return False
        if case.goal == "press":
            return self.clicked
        if case.goal in ("open_drawer", "close_drawer"):
            target = self.drawer(case.target_drawer) if case.target_drawer else None
            if target is None or world.held or self.handle_held is not None:
                return False
            others_kept = all(
                abs(self.drawer_opening(d.name) - d.open_m) <= DRAWER_KEPT_M
                for d in case.drawers
                if d is not target
            )
            opening = self.drawer_opening(target.name)
            if case.goal == "open_drawer":
                return opening >= DRAWER_OPEN_M and others_kept
            return opening <= DRAWER_SHUT_M and others_kept
        if case.goal == "place":
            return bool(super().completion_holds(now))  # type: ignore[misc]
        if world.held or world.released_ms is None:
            return False
        if world.settled_since_ms is None or now - world.settled_since_ms < SETTLE_WINDOW_MS:
            return False
        if abs(world.box_z() - case.target_z()) > RESTING_TOLERANCE_M:
            if case.goal != "clear":
                return False
        x, y = world.box_xy()
        distance = math.hypot(x - case.target_xy_m[0], y - case.target_xy_m[1])
        if case.goal == "clear":
            resting = abs(world.box_z() - case.box_size_m / 2) <= RESTING_TOLERANCE_M
            return resting and distance >= CLEAR_RADIUS_M + case.box_size_m and _on_table(x, y)
        if case.goal == "stack":
            return distance <= XY_TOLERANCE_M
        return distance <= XY_TOLERANCE_M  # move: any yaw

    def final_state(self) -> dict[str, Any]:
        state: dict[str, Any] = super().final_state()  # type: ignore[misc]
        state["goal"] = self.case.goal
        state["box_z_m"] = round(self.box_z(), 4)  # type: ignore[attr-defined]
        state["button_clicked"] = self.clicked
        state["drawer_open_m"] = round(self.drawer_opening(), 4)
        state["drawers_open_m"] = {
            d.name: round(self.drawer_opening(d.name), 4) for d in self.case.drawers
        }
        return state


_CORNERS = [np.array([a, b, c]) for a in (-1, 1) for b in (-1, 1) for c in (-1, 1)]


def _points(model: Any, data: Any, geom: int) -> Any:
    """World positions of a geom's mesh vertices, or of its bounding-box corners."""
    rot = data.geom_xmat[geom].reshape(3, 3)
    mesh = int(model.geom_dataid[geom])
    if model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH and mesh >= 0:
        start, count = int(model.mesh_vertadr[mesh]), int(model.mesh_vertnum[mesh])
        local = model.mesh_vert[start : start + count]
    else:
        centre, half = model.geom_aabb[geom][:3], model.geom_aabb[geom][3:]
        local = np.array([centre + signs * half for signs in _CORNERS])
    return data.geom_xpos[geom] + local @ rot.T


def _on_table(x: float, y: float) -> bool:
    return abs(x) <= TABLE_BOUND_M and abs(y) <= TABLE_BOUND_M


_CLASSES: dict[type, type] = {}


def tabletop_world_class(base: type[SimWorld]) -> type[SimWorld]:
    """``base`` with the ``tabletop-v1`` tools mixed in (one class per base)."""
    if base not in _CLASSES:
        _CLASSES[base] = type(f"Tabletop{base.__name__}", (TabletopTools, base), {})
    return _CLASSES[base]


def _reply(world: Any, status: str, **fields: Any) -> dict[str, Any]:
    reply: dict[str, Any] = world._reply(status, **fields)
    return reply
