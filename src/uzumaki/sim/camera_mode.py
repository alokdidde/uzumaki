"""Camera-only sensing for any simulated arm: the robot finds and grips the object with its own
cameras and gripper, and the simulator gives it no object position.

``CameraSensing`` is a mixin for a ``SimWorld`` subclass (``CameraSensing, TidybotWorld``). It
replaces the world's sensing hooks:

- **observe**: the robot's scene stereo camera (role ``scene``) captures an infrared pair; the
  robot computes depth by matching, removes its own body, turns depth into room points and finds
  the objects standing on surfaces (``uzumaki.perception``). The estimate is the detection's
  centre and yaw, and the target height is half the measured object height.
- **pick**: before the approach the arm moves its wrist stereo camera (role ``wrist``) over the
  estimate and looks again from close by; the grasp is planned again from that measurement.
- **open**: to the measured width plus ``OPEN_MARGIN_M``, from the gripper's own calibration of
  command to finger width.
- **close**: the command ramps closed until the fingers stall against something (the joint stops
  while the command keeps going), then squeezes with the gripper's force limit.
- **check**: the finger width where they stopped is compared with the measured width: fully
  closed is a miss, much narrower than expected is an edge grip; after the lift the width is read
  again (a slip closes the fingers) and the scene camera looks for the object still on the table.

Scoring differs in one way: a square box turned a quarter turn looks the same to any camera, so
its final yaw is scored modulo 90 degrees (``_yaw_error``).

What the robot still gets from the simulator (to be replaced by self-location): its base pose,
and with it where its cameras are in the room. Its joint and gripper readings are its own
encoders. The true object state is read only by the evaluator; ``robot_side`` makes any read of it
by the code above raise ``PrivilegedRead``, and hides the case's object geometry.

Every look and grip is kept (``looks``, ``grips``) for reports and videos.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Iterator
from dataclasses import dataclass, field
from typing import Any

import cv2
import mujoco
import numpy as np

from uzumaki.perception.objects import (
    Detection,
    ObjectFinder,
    Surface,
    find_mark_in_image,
)
from uzumaki.perception.stereo import StereoMount
from uzumaki.sim import arm
from uzumaki.sim.sensing import CameraEye, Look, StereoSensor, nearest
from uzumaki.sim.world import APPROACH_S, CLOSE_S, GRIP_SETTLE_S, STEP_MS

#: Opening beyond the measured width (m), in case the camera is a little off.
OPEN_MARGIN_M = 0.02
#: A later look keeps following the object it saw before if it is within this (m).
FOLLOW_M = 0.10
#: A later detection narrower than this share of the earlier one is partly hidden: keep the
#: earlier one.
PARTIAL_SHARE = 0.6
#: The wrist look accepts a detection within this (m) of the scene estimate: as far as the head
#: camera follows an object between looks, so an object someone moved is found again.
WRIST_ACCEPT_M = 0.10
#: Wrist look: the camera this high (m) above the surface the object stands on.
WRIST_LOOK_HEIGHT_M = 0.3
WRIST_LOOK_S = 1.0
#: Seconds for each move to and from the place look, holding the object.
PLACE_LOOK_S = 2.5
#: How much nearer the base the place look may aim when the mark is at the edge of reach (m).
PLACE_LOOK_NEARER_M = (0.0, 0.04, 0.08, 0.12)
#: Stall: the finger joint moved less than this (rad) over the last ``STALL_STEPS`` steps while
#: the command is at least ``STALL_LAG`` (rad) further closed.
STALL_STEPS = 6
STALL_EPS = 0.002
STALL_LAG = 0.05
#: Finger width (m) below which the gripper holds nothing; a width this much (m, or this share of
#: the measured width) narrower than measured is an edge grip, and this much narrower after the
#: lift than before it is a slip.
NOTHING_M = 0.006
NARROW_M = 0.012
NARROW_SHARE = 0.3
SLIP_M = 0.008
#: After the lift, an object still within this (m) of the pick spot was left behind.
LEFT_BEHIND_M = 0.04
#: Two found surfaces this close (m) are the same table.
SAME_TABLE_M = 0.2
#: Same top height (m) as before the pick: the object did not move up.
SAME_TOP_M = 0.02
#: ... and footprint width within this (m).
SAME_WIDTH_M = 0.015
#: A mark seen again is whole if its sides are within this of the ones seen before (m).
MARK_SAME_SIZE_M = 0.01
#: The wrist camera's mark is taken within this of where the head camera put it (m).
PLACE_LOOK_ACCEPT_M = 0.06
#: Released this far above the table as measured, so the camera's few millimetres of error
#: never press the object into it (it drops that far).
PLACE_RELEASE_ABOVE_M = 0.004
#: Margin past the wrist camera's nadir the mark is kept at in the place look (m).
PLACE_LOOK_CLEAR_M = 0.02
#: The held object's bottom stays this far (m) above the table on moves to and from the looks.
HELD_CLEARANCE_M = 0.02
# The most any joint may turn between the first over pose and the one replanned from the
# wrist look (a few centimetres away, the wrist turned by up to 45°): more means the solver
# chose another configuration.
PLACE_REPLAN_MAX_RAD = 1.0
CALIBRATION_STEPS = 12
CALIBRATION_SETTLE_S = 0.4


class PrivilegedRead(RuntimeError):
    """Robot-side code read the simulator's true object state."""


@dataclass(frozen=True)
class GripperCalibration:
    """Steady-state finger joint position and finger width (m) for gripper commands, measured
    once by closing the empty gripper in the air (as a gripper's own calibration is)."""

    commands: Any
    joints: Any
    widths: Any

    def width(self, joint: float) -> float:
        order = np.argsort(self.joints)
        return float(np.interp(joint, self.joints[order], self.widths[order]))

    def joint_for(self, command: float) -> float:
        order = np.argsort(self.commands)
        return float(np.interp(command, self.commands[order], self.joints[order]))

    def command_for(self, width: float) -> float:
        order = np.argsort(self.widths)
        return float(np.interp(width, self.widths[order], self.commands[order]))

    @property
    def max_width(self) -> float:
        return float(np.max(self.widths))


_CALIBRATIONS: dict[str, GripperCalibration] = {}


def calibrate_gripper(world: Any) -> GripperCalibration:
    """Close the empty gripper step by step on a copy of the world (robot at its start pose) and
    record joint and finger width at each command."""
    known = _CALIBRATIONS.get(world.rig.name)
    if known is not None:
        return known
    model, rig = world.model, world.rig
    data = mujoco.MjData(model)
    data.qpos[:] = world.data.qpos
    data.ctrl[:] = world.data.ctrl
    mujoco.mj_forward(model, data)
    pads = [model.body(name).id for name in rig.pad_bodies[:2]]
    grip = model.actuator(rig.gripper_actuator).id
    joint = model.jnt_qposadr[model.joint(rig.gripper_joint).id]
    site = model.site(rig.site).id
    commands, joints, gaps = [], [], []
    for command in np.linspace(rig.grip_open, rig.grip_closed, CALIBRATION_STEPS):
        data.ctrl[grip] = command
        for _ in range(round(CALIBRATION_SETTLE_S * 1000 / STEP_MS)):
            mujoco.mj_step(model, data)
        axis = data.site_xmat[site].reshape(3, 3)[:, 2]
        gap = abs(float(np.dot(data.xpos[pads[0]] - data.xpos[pads[1]], axis)))
        commands.append(float(command))
        joints.append(float(data.qpos[joint]))
        gaps.append(gap)
    widths = np.array(gaps) - min(gaps)
    calibration = GripperCalibration(np.array(commands), np.array(joints), widths)
    _CALIBRATIONS[rig.name] = calibration
    return calibration


@dataclass
class GripRecord:
    """One pick as the robot saw it, for reports and videos."""

    at_ms: int
    scene_estimate: dict[str, Any] | None
    wrist_estimate: dict[str, Any] | None = None
    measured_width_m: float | None = None
    opening_width_m: float | None = None
    contact_width_m: float | None = None
    contact_at_ms: int | None = None
    squeezed_width_m: float | None = None
    lifted_width_m: float | None = None
    left_behind: bool | None = None
    verdict: str = ""
    notes: dict[str, Any] = field(default_factory=dict)


class CameraSensing:
    """Mixin: camera-only sensing hooks for a ``SimWorld`` subclass (see the module docstring).
    Call ``_setup_cameras`` at the end of ``__init__``."""

    def _setup_cameras(
        self,
        mounts: tuple[StereoMount, ...],
        finder: ObjectFinder | None = None,
        seed: int = 0,
        floor_z_m: float | None = None,
        mount_errors: dict[str, Any] | None = None,
        joint_bias: Any = None,
    ) -> None:
        """``floor_z_m``: the height of the floor a mobile robot stands on (it knows it).
        ``mount_errors`` (by camera name: shift, turn) and ``joint_bias`` (rad, per arm joint) are
        the robot's calibration errors: true but unknown to it."""
        world: Any = self
        self.mounts = {mount.role: mount for mount in mounts}
        errors = mount_errors or {}
        self.sensors = {
            mount.name: StereoSensor(world.model, mount, seed + i, errors.get(mount.name))
            for i, mount in enumerate(mounts)
        }
        #: Joint encoders read the true angle plus this; the servos drive the reading to the
        #: command.
        self.joint_bias = (
            np.zeros(len(world.kin.qpos)) if joint_bias is None else np.asarray(joint_bias, float)
        )
        self.eye = CameraEye(world.model, world.kin.robot_geoms, mounts, finder, floor_z_m)
        self.gripper = calibrate_gripper(world)
        self.looks: list[Look] = []
        self.grips: list[GripRecord] = []
        self.estimate: Detection | None = None
        self._guard = False
        self._expected_width: float | None = None
        #: What the robot is doing now and what does it, for videos.
        self.phase: tuple[str, str] = ("Starting", "")
        #: The robot's own map: tables (surfaces) and the target mark its cameras found, and
        #: where the target came from (``camera``, or ``instruction`` while no mark is seen).
        self.tables: list[Surface] = []
        self.target_mark: Detection | None = None
        self.target_source = "none"
        self.placeholders: list[int] = []

    def _set_phase(self, what: str, who: str) -> None:
        self.phase = (what, who)

    # ------------------------------------------------------------------ the robot side
    @contextlib.contextmanager
    def robot_side(self) -> Iterator[None]:
        """Run robot-side code: true object reads raise and the case's object geometry is
        hidden (the target, which is the instruction, stays)."""
        world: Any = self
        case = world.case
        world.case = dataclasses.replace(
            case,
            box_size_m=math.nan,
            initial_xy_m=(math.nan, math.nan),
            initial_yaw_deg=math.nan,
        )
        self._guard = True
        try:
            yield
        finally:
            self._guard = False
            world.case = case

    def _privileged(self) -> None:
        if getattr(self, "_guard", False):
            raise PrivilegedRead("robot-side code read the true object state")

    def box_xy(self) -> tuple[float, float]:
        self._privileged()
        value: tuple[float, float] = super().box_xy()  # type: ignore[misc]
        return value

    def box_z(self) -> float:
        self._privileged()
        value: float = super().box_z()  # type: ignore[misc]
        return value

    def box_yaw_deg(self) -> float:
        self._privileged()
        value: float = super().box_yaw_deg()  # type: ignore[misc]
        return value

    def box_speed(self) -> float:
        self._privileged()
        value: float = super().box_speed()  # type: ignore[misc]
        return value

    def _self_state(self) -> Any:
        """The robot's own model at its joint readings (and base pose)."""
        world: Any = self
        kin = world.kin
        kin.data.qpos[kin.qpos] = self.joint_readings()
        for adr in kin.finger_qpos:
            kin.data.qpos[adr] = world.data.qpos[adr]
        sync = getattr(world, "_sync_kinematics", None)
        if sync is not None:
            sync()
        return kin.data

    def joint_readings(self) -> Any:
        """The arm's joint encoders: the true angles plus their unknown bias."""
        world: Any = self
        return world.data.qpos[world.kin.qpos] + getattr(self, "joint_bias", 0.0)

    def _move(
        self, target: Any, seconds: float, grip: float | None = None, arm: Any = None
    ) -> None:
        """The servos bring the encoder readings to the command, so the joints truly end up
        short by the bias."""
        world: Any = self
        bias = getattr(self, "joint_bias", None)
        if bias is not None and (arm is None or arm is world.arms[0]):
            target = np.asarray(target) - bias
        super()._move(target, seconds, grip, arm)  # type: ignore[misc]

    def _look(self, role: str, scene: bool = False) -> Look:
        world: Any = self
        mount = self.mounts[role]
        frame = self.sensors[mount.name].capture(world.data)  # the sensor: physics
        with self.robot_side():
            look = self.eye.see(mount.name, frame, self._self_state(), world.clock(), scene)
        self.looks.append(look)
        return look

    def _update_map(self, look: Look) -> None:
        """Merge what a scene look found into the map: tables (the more complete view of each
        wins) and the target mark (the largest flat mark away from the object). A mobile robot
        first corrects where it believes it is from the tables it sees (``_localize``)."""
        self._localize(look)
        for surface in look.surfaces:
            for i, known in enumerate(self.tables):
                close = math.hypot(surface.x_m - known.x_m, surface.y_m - known.y_m) < SAME_TABLE_M
                if close and abs(surface.height_m - known.height_m) < SAME_TABLE_M / 4:
                    if surface.area_m2 > known.area_m2:
                        self.tables[i] = surface
                    break
            else:
                self.tables.append(surface)
        self.tables = sorted(self.tables, key=lambda s: -s.area_m2)[: len(self.placeholders) or 8]
        estimate = self.estimate
        marks = [
            m
            for m in look.marks
            if estimate is None or math.hypot(m.x_m - estimate.x_m, m.y_m - estimate.y_m) > 0.06
        ]
        if marks:
            best = marks[0]
            seen = self.target_mark
            # A fresh sighting of the same mark replaces the old one, unless it is cut short
            # (hidden in part by the arm or a held object): then the whole one seen before stays.
            whole = seen is None or (
                abs(best.width_m - seen.width_m) < MARK_SAME_SIZE_M
                and abs(best.length_m - seen.length_m) < MARK_SAME_SIZE_M
            )
            same = seen is not None and math.hypot(best.x_m - seen.x_m, best.y_m - seen.y_m) < 0.05
            if seen is None or (same and whole) or (not same and best.points > seen.points):
                self.target_mark = best
        self._size_placeholders()

    def _localize(self, look: Look) -> None:
        """Correct the robot's believed pose from a scene look (a fixed robot: nothing to do)."""

    def _size_placeholders(self) -> None:
        """Size the robot's placeholder obstacles to the found tables (top down to the floor)."""
        world: Any = self
        model = world.model
        floor = self.eye.floor_z_m if self.eye.floor_z_m is not None else -1.0
        used = set()
        for geom, table in zip(self.placeholders, self.tables, strict=False):
            half_height = (table.height_m - floor) / 2
            model.geom_size[geom] = (table.width_m / 2, table.length_m / 2, half_height)
            model.geom_pos[geom] = (table.x_m, table.y_m, floor + half_height)
            yaw = math.radians(table.yaw_deg)
            model.geom_quat[geom] = (math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2))
            model.geom_rbound[geom] = float(np.linalg.norm(model.geom_size[geom]))
            used.add(geom)
        world.kin.mapped = used

    def _target_pose(self) -> tuple[float, float, float]:
        mark = self.target_mark
        if mark is not None:
            self.target_source = "camera"
            return (
                round(float(mark.x_m), 6),
                round(float(mark.y_m), 6),
                round(float(mark.yaw_deg), 3),
            )
        # No mark seen: fall back on the instruction (flagged in reports).
        self.target_source = "instruction"
        return super()._target_pose()  # type: ignore[misc, no-any-return]

    def _finger_width(self) -> float:
        world: Any = self
        return self.gripper.width(float(world.data.qpos[world._gripper_qpos]))

    # ------------------------------------------------------------------ sensing hooks
    def _estimate_object(self) -> tuple[dict[str, float], float]:
        world: Any = self
        self._set_phase(
            "Observe: head camera looks for the object",
            "stereo matching + geometry (no learned model)",
        )
        look = self._look("scene")
        with self.robot_side():
            self._update_map(look)
            chosen = None
            if world.held:
                # The object is in the hand: what was measured before the grip stands.
                look.notes["holding"] = True
            elif self.estimate is not None:
                chosen = nearest(look.detections, self.estimate.x_m, self.estimate.y_m, FOLLOW_M)
            elif look.detections:
                chosen = look.detections[0]
            look.chosen = chosen
            if (
                chosen is not None
                and self.estimate is not None
                and chosen.width_m < PARTIAL_SHARE * self.estimate.width_m
            ):
                # Much smaller than before: the arm or something else hides part of it.
                look.notes["partly_hidden"] = chosen.as_dict()
                chosen = None
            if chosen is not None:
                self.estimate = chosen
            else:
                look.notes["kept_previous"] = self.estimate is not None
            estimate = self.estimate
            if estimate is None:
                # Nothing seen yet: report an estimate at the camera's own position, which is
                # within reach of nothing, so a planner moves on rather than picking.
                result = {"x_m": 0.0, "y_m": 0.0, "yaw_deg": 0.0}, 0.0
            else:
                result = (
                    {
                        "x_m": round(float(estimate.x_m), 6),
                        "y_m": round(float(estimate.y_m), 6),
                        "yaw_deg": round(float(estimate.yaw_deg), 6),
                    },
                    estimate.height_m,
                )
        #: Read by worlds whose observations say what is within reach (TidyBot).
        self._last_estimate = result[0] if self.estimate is not None else None
        return result

    def _pick_spot_ok(self, args: dict[str, Any]) -> bool:
        return True

    def _refine_grasp(self, grasp: arm.Grasp, args: dict[str, Any]) -> arm.Grasp:
        """Look with the wrist camera from above the estimate and plan the grasp again."""
        world: Any = self
        record = GripRecord(
            at_ms=world.clock(),
            scene_estimate=None if self.estimate is None else self.estimate.as_dict(),
        )
        self.grips.append(record)
        refined = grasp
        width = None if self.estimate is None else self.estimate.width_m
        if "wrist" in self.mounts and self.estimate is not None:
            look_pose = self._wrist_look_pose(args["x_m"], args["y_m"], grasp.jaw_yaw)
            if look_pose is not None:
                self._set_phase(
                    "Pick: wrist camera moves over the object for a closer look",
                    "arm kinematics (inverse kinematics on the robot model)",
                )
                world._move(look_pose, WRIST_LOOK_S, grip=world.rig.grip_open)
                self._set_phase(
                    "Pick: wrist camera measures position, width and height",
                    "stereo matching + geometry (no learned model)",
                )
                look = self._look("wrist")
                with self.robot_side():
                    chosen = nearest(look.detections, args["x_m"], args["y_m"], WRIST_ACCEPT_M)
                    look.chosen = chosen
                if chosen is not None:
                    record.wrist_estimate = chosen.as_dict()
                    width = chosen.width_m
                    self.estimate = chosen  # the closer look is the better measurement
                    # Halfway up the object from the table as the wrist camera sees it: the same
                    # arm looks and grips, so its joint errors cancel.
                    plan = arm.plan_grasp(
                        world.kin,
                        chosen.x_m,
                        chosen.y_m,
                        chosen.yaw_deg,
                        chosen.support_z_m + chosen.height_m / 2,
                        world._goal(),
                        box_size=chosen.height_m,
                    )
                    if plan is not None:
                        refined = plan
                    else:
                        record.notes["wrist_plan"] = "unreachable, kept the scene plan"
            else:
                record.notes["wrist_look"] = "no reachable look pose"
        self._expected_width = width
        record.measured_width_m = None if width is None else round(width, 4)
        return refined

    def _replan_place(self, placement: Any, args: dict[str, Any]) -> Any:
        """Over the target, the wrist camera finds the mark again (it sees past the held object,
        which hangs beside its view's centre) and the descent is planned again onto it: the
        head camera's mounting error and the arm's joint errors then cancel, because the same
        arm both looks and places."""
        world: Any = self
        if "wrist" not in self.mounts or self.target_mark is None:
            return placement
        self._set_phase(
            "Place: wrist camera finds the mark again from above",
            "stereo matching + colour image geometry (no learned model)",
        )
        known = self.target_mark
        grasp = world.grasp
        # The jaw as it is over the target (as planned for the place), so the look only moves
        # the hand and does not turn the held object.
        jaw_yaw = (
            0.0
            if grasp is None
            else arm.wrap(grasp.jaw_yaw + math.radians(args["yaw_deg"]) - grasp.box_yaw)
        )
        here = self.joint_readings()
        expected = dataclasses.replace(known, x_m=args["x_m"], y_m=args["y_m"])
        # First with the camera over the mark (the most accurate view); if the held object hides
        # it, again with the mark on the far side of the view from the hand, clear of it (half
        # the mark plus a margin past the camera's nadir).
        clear = max(known.width_m, known.length_m) / 2 + PLACE_LOOK_CLEAR_M
        found = None
        looked = False
        for clear_m in (0.0, clear):
            # Each look starts from over the target, at travel height.
            if looked:
                world._move(here, PLACE_LOOK_S)
            look_pose = self._reachable_look(
                args["x_m"], args["y_m"], jaw_yaw, known.top_z_m, here, clear_m
            )
            if look_pose is None or not self._held_clear(here, look_pose, known.top_z_m):
                continue
            # Slowly, so the object does not swing in the fingers.
            world._move(look_pose, PLACE_LOOK_S)
            looked = True
            found = self._find_place_mark(expected)
            if found is not None:
                break
        if found is None:
            return self._back_over(here, placement) if looked else placement
        look, mark, plane = found
        with self.robot_side():
            look.chosen = mark
            look.notes["place_target"] = mark.as_dict()
            yaw = args["yaw_deg"] + ((mark.yaw_deg - known.yaw_deg + 45.0) % 90.0 - 45.0)
            # Set down onto the table as the wrist camera sees it, by the object's height as the
            # wrist camera measured it before the grip (``z_m``, the head's, if it did not).
            half = args["z_m"]
            measured = self.grips[-1].wrist_estimate if self.grips else None
            if measured is not None:
                half = float(measured["height_m"]) / 2
        # Back over the target at travel height first, and plan from there: the arm then stays
        # in the configuration it carried the object in. Planned from the low look pose, the
        # solver could pick another arm configuration, and the move between the two swung the
        # arm (and the held object) low across the table.
        world._move(here, PLACE_LOOK_S)
        with self.robot_side():
            replanned, over = world._plan_place(
                mark.x_m, mark.y_m, plane + half + PLACE_RELEASE_ABOVE_M, yaw
            )
        if (
            replanned is None
            or float(np.max(np.abs(np.asarray(over) - np.asarray(here)))) > PLACE_REPLAN_MAX_RAD
            or not self._held_clear(here, over, plane)
        ):
            return placement
        world._move(over, PLACE_LOOK_S)
        return replanned

    def _held_clear(self, start: Any, end: Any, table_z_m: float) -> bool:
        """Whether the held object stays above the table (top at ``table_z_m``) all along the
        joint-space move from ``start`` to ``end``: the planner's collision check covers the
        robot only, so the object's bottom is checked here, from the hand's height and the
        object's height as the wrist camera measured it."""
        world: Any = self
        kin = world.kin
        measured = self.grips[-1].wrist_estimate if self.grips else None
        if measured is None:
            return True
        drop = float(measured["height_m"]) / 2 + HELD_CLEARANCE_M
        for k in range(arm.PATH_SAMPLES + 1):
            q = np.asarray(start) + (np.asarray(end) - np.asarray(start)) * k / arm.PATH_SAMPLES
            kin.data.qpos[kin.qpos] = q
            mujoco.mj_kinematics(world.model, kin.data)
            if float(kin.data.site_xpos[kin.site][2]) - drop < table_z_m:
                return False
        return True

    def _find_place_mark(self, expected: Detection) -> tuple[Look, Detection, float] | None:
        """One wrist look for the mark expected at ``expected``: (look, mark, table plane)."""
        look = self._look("wrist", scene=True)
        look.notes["place_target"] = None
        with self.robot_side():
            # The table the wrist camera sees gives the plane and the colour to tell the mark
            # from; the mark must be as big as the head camera measured it.
            level = min(
                look.surfaces,
                key=lambda each: abs(each.height_m - expected.top_z_m),
                default=None,
            )
            plane = expected.top_z_m if level is None else level.height_m
            on = np.abs(look.points[:, 2] - plane) < 0.01
            if np.count_nonzero(on) < 100:
                return None
            # Only what the depth puts on the plane counts: not the robot, not the held object
            # (too close to the camera for depth, or above the plane), not the fingers. Small
            # depth holes inside the table are closed so the mark is not cut up.
            on_plane = np.zeros(look.frame.colour.shape[:2], np.uint8)
            on_plane[look.pixels[on, 0], look.pixels[on, 1]] = 1
            on_plane = cv2.morphologyEx(on_plane, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
            off = ~on_plane.astype(bool) | np.asarray(look.self_mask, bool)
            mark = find_mark_in_image(
                look.frame.colour,
                plane,
                self.mounts["wrist"].intrinsics,
                look.pose,
                expected,
                PLACE_LOOK_ACCEPT_M,
                MARK_SAME_SIZE_M,
                exclude=off,
            )
        return None if mark is None else (look, mark, plane)

    def _back_over(self, here: Any, placement: Any) -> Any:
        """Back to where the place look started, over the target, to place as first planned."""
        world: Any = self
        world._move(here, PLACE_LOOK_S)
        return placement

    def _reachable_look(
        self, x: float, y: float, jaw_yaw: float, support_z_m: float, here: Any, clear_m: float
    ) -> Any:
        """A wrist look pose over (x, y) reachable on a clear path from ``here``; for a point
        at the edge of the arm's reach, over a point a little nearer the base instead (the mark
        stays in the camera's view)."""
        world: Any = self
        base_x, base_y, _ = world.base()
        away = math.hypot(x - base_x, y - base_y)
        for nearer in PLACE_LOOK_NEARER_M:
            scale = 0.0 if away < 1e-6 else min(nearer, away) / away
            pose = self._wrist_look_pose(
                x - (x - base_x) * scale, y - (y - base_y) * scale, jaw_yaw, support_z_m, clear_m
            )
            if pose is not None and world.kin.path_clear(here, pose):
                return pose
        return None

    def _wrist_look_pose(
        self,
        x: float,
        y: float,
        jaw_yaw: float,
        support_z_m: float | None = None,
        clear_m: float = 0.0,
    ) -> Any:
        """Arm pose with the wrist camera above (x, y): solved for the tool site, then shifted so
        the camera, not the site, is over the point. With ``clear_m``, the camera is moved that
        far further from the hand, so (x, y) shows on the side of the view away from whatever
        the hand holds."""
        world: Any = self
        kin = world.kin
        mount = self.mounts["wrist"]
        support = (
            support_z_m
            if support_z_m is not None
            else (0.0 if self.estimate is None else self.estimate.support_z_m)
        )
        target = np.array([x, y, support + WRIST_LOOK_HEIGHT_M - 0.15])
        current = self.joint_readings()
        q = None
        for _ in range(3):
            q = kin.solve(target, jaw_yaw, current)
            if q is None:
                return None
            kin.data.qpos[kin.qpos] = q
            mujoco.mj_kinematics(world.model, kin.data)
            mujoco.mj_camlight(world.model, kin.data)
            cam = world.model.camera(f"{mount.name}_left").id
            camera = kin.data.cam_xpos[cam]
            goal_x, goal_y = x, y
            if clear_m > 0.0:
                hand = kin.data.site_xpos[kin.site][:2] - camera[:2]
                length = float(np.linalg.norm(hand))
                if length > 1e-6:
                    goal_x, goal_y = np.array([x, y]) + hand / length * clear_m
            shift = np.array(
                [goal_x - camera[0], goal_y - camera[1], support + WRIST_LOOK_HEIGHT_M - camera[2]]
            )
            if np.linalg.norm(shift) < 0.005:
                break
            target = target + shift
            current = q
        return q if q is not None and kin.collision_free(q) else None

    def _grip_open_value(self, grasp: arm.Grasp) -> float:
        world: Any = self
        width = self._expected_width
        if width is None:
            return float(world.rig.grip_open)
        opening = min(self.gripper.max_width, width + OPEN_MARGIN_M)
        self._set_phase(
            f"Pick: open to measured width + {OPEN_MARGIN_M * 100:.0f} cm = {opening * 100:.1f} cm",
            "gripper calibration (command to finger width)",
        )
        if self.grips:
            self.grips[-1].opening_width_m = round(opening, 4)
        return self.gripper.command_for(opening)

    def _close_grip(self, closing: Any) -> None:
        """Ramp the command closed until the fingers stall, then squeeze."""
        world: Any = self
        rig = world.rig
        record = self.grips[-1] if self.grips else None
        start = float(world.data.ctrl[world._grip])
        count = world._steps(CLOSE_S)
        direction = math.copysign(
            1.0, self.gripper.joint_for(rig.grip_closed) - self.gripper.joint_for(rig.grip_open)
        )
        history: list[float] = []
        self._set_phase(
            "Pick: close until the fingers feel resistance",
            "finger encoder: stall detection (no timer)",
        )
        world.data.ctrl[world._arm] = closing
        for k in range(count):
            command = start + (rig.grip_closed - start) * (k + 1) / count
            world.data.ctrl[world._grip] = command
            world._step(1)
            joint = float(world.data.qpos[world._gripper_qpos])
            history.append(joint)
            if len(history) > STALL_STEPS:
                still = abs(joint - history[-1 - STALL_STEPS]) < STALL_EPS
                lag = direction * (self.gripper.joint_for(command) - joint)
                if still and lag > STALL_LAG:
                    if record is not None:
                        record.contact_width_m = round(self._finger_width(), 4)
                        record.contact_at_ms = world.clock()
                    break
        world.data.ctrl[world._grip] = rig.grip_closed
        world._hold(GRIP_SETTLE_S)
        if record is not None:
            record.squeezed_width_m = round(self._finger_width(), 4)

    def _pick_holding(self, grasp: arm.Grasp) -> bool:
        self._set_phase(
            "Pick: check the grip (finger width, then look again)",
            "rules on finger width + head camera",
        )
        record = self.grips[-1] if self.grips else GripRecord(at_ms=0, scene_estimate=None)
        with self.robot_side():
            width = self._finger_width()
            record.lifted_width_m = round(width, 4)
            squeezed = record.squeezed_width_m if record.squeezed_width_m is not None else width
            expected = self._expected_width
        if width < NOTHING_M:
            record.verdict = "missed: fingers closed fully"
            return False
        if squeezed - width > SLIP_M:
            record.verdict = "slipped: fingers closed further during the lift"
            return False
        if expected is not None and expected - width > max(NARROW_M, NARROW_SHARE * expected):
            record.verdict = "edge grip: fingers stopped much narrower than measured"
            return False
        if "scene" in self.mounts and self.grips:
            spot = record.wrist_estimate or record.scene_estimate
            look = self._look("scene")
            with self.robot_side():
                found = (
                    None
                    if spot is None
                    else nearest(look.detections, spot["x_m"], spot["y_m"], LEFT_BEHIND_M)
                )
                # Still there: something at the spot as tall as the object was (a held object
                # seen from the head is lifted, so its top is higher).
                # ... and as wide: a sliver (an edge of the gripper the self filter missed when
                # the believed base pose is a little off) is not the object.
                behind = (
                    spot is not None
                    and found is not None
                    and abs(found.top_z_m - spot["top_z_m"]) < SAME_TOP_M
                    and abs(found.width_m - spot["width_m"]) < SAME_WIDTH_M
                )
            record.left_behind = behind
            if behind:
                record.verdict = "left behind: the object is still on the table"
                return False
        record.verdict = "holding: finger width matches the measured width"
        return True

    def _yaw_error(self, yaw: float) -> float:
        """A square box looks the same turned a quarter turn, so a camera can only tell its yaw
        modulo 90 degrees: score it that way (given sensing is told the true yaw)."""
        return min(abs((yaw - k * 90.0 + 180.0) % 360.0 - 180.0) for k in range(4))

    def _still_holding(self) -> bool:
        world: Any = self
        closed = float(world.data.ctrl[world._grip])
        rig = world.rig
        commanded_closed = abs(closed - rig.grip_closed) < abs(closed - rig.grip_open)
        return commanded_closed and self._finger_width() >= NOTHING_M

    def _gripper_holding(self, arm_state: Any = None) -> bool:
        return self._still_holding()


__all__ = [
    "APPROACH_S",
    "CameraSensing",
    "GripRecord",
    "GripperCalibration",
    "PrivilegedRead",
    "calibrate_gripper",
]
