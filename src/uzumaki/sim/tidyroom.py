"""A TidyBot room with several objects, kept between goals: the world under a mission.

``uzumaki.sim.tidybot`` builds a fresh room for every ``fetch-v1`` case, with one box. A mission
(``uzumaki.mission``) runs several fetch episodes in a row in the same room, so the room here
holds several coloured boxes and keeps its physics state from one goal to the next: what the robot
moved stays moved, and where it stands is where the next goal starts.

``RoomWorld`` is a ``TidybotWorld`` that can be pointed at one object at a time (``focus``): the
five ``fetch-v1`` tools, the observation and the independent evaluator then concern that object
and the target slot the goal names, exactly as in a single-object case. Every other object is an
obstacle: robot contact with it is a forbidden contact (``collision``), and the arm planner keeps
clear of it. Box-on-box contact is allowed.

The room also gives the mission what a robot's perception would: ``scene()`` lists every object
with its colour, the table it is on and its estimated position (the true pose rounded to 5 mm), and
``snapshot()`` renders a camera frame. ``disturb`` moves an object as a person would, between
goals, and ``drive_home`` drives back to where the person stands (the start pose).
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from uzumaki.fetch_env import START_POSE, TABLES, table_under
from uzumaki.fixture_env import TABLE_BOUND_M, FixtureCase, FixtureClock, FixtureWorld
from uzumaki.sim.scene import BAR_FRICTION, BOX_DENSITY, BOX_DROP_M, TIMESTEP_S, _mount, _yaw_quat
from uzumaki.sim.tidybot import (
    FLOOR_Z_M,
    GRIPPER_LINKS,
    RIG,
    TABLE_HEIGHT_M,
    TidybotWorld,
)
from uzumaki.sim.world import APPROACH_S, RESET_SETTLE_S, FrameHook, SimEvaluator

#: Where the mission's snapshot camera looks from: (lookat x, y, z, distance, azimuth, elevation).
SNAPSHOT_CAMERA = (0.4, -0.05, 0.0, 1.9, 90.0, -55.0)
#: Rounding of the perceived object positions (m).
PERCEPTION_STEP_M = 0.005


@dataclass(frozen=True)
class RoomObject:
    """One box in the room: its key (also its body and geom name), colour and starting pose."""

    key: str
    colour: str
    rgba: tuple[float, float, float, float]
    size_m: float
    xy_m: tuple[float, float]
    yaw_deg: float = 0.0

    @property
    def label(self) -> str:
        return f"{self.colour} box"


@dataclass(frozen=True)
class Slot:
    """A free place on a table where a goal may put an object (target yaw 0)."""

    key: str
    table: str
    xy_m: tuple[float, float]


def build_room(objects: Iterable[RoomObject], slots: Iterable[Slot], assets: Path) -> Any:
    """Compile the room: TidyBot, two tables, the objects and a hidden marker per slot."""
    spec = mujoco.MjSpec.from_file(str(assets / RIG.assets.entry))
    spec.option.timestep = TIMESTEP_S
    spec.visual.global_.offwidth = 1920
    spec.visual.global_.offheight = 1080
    spec.visual.headlight.ambient = [0.35, 0.35, 0.35]
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    for key in list(spec.keys):
        spec.delete(key)
    _mount(spec, RIG)
    for side in ("left", "right"):
        links = ["base", *(f"{side}_{link}" for link in GRIPPER_LINKS)]
        for i, first in enumerate(links):
            for second in links[i + 1 :]:
                exclude = spec.add_exclude()
                exclude.bodyname1 = first
                exclude.bodyname2 = second
    world = spec.worldbody
    floor = world.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [3.0, 3.0, 0.05]
    floor.pos = [0.4, 0.0, FLOOR_Z_M]
    floor.rgba = [0.18, 0.2, 0.24, 1.0]
    for name, (cx, cy) in TABLES.items():
        table = world.add_geom()
        table.name = "table" if name == "a" else f"table_{name}"
        table.type = mujoco.mjtGeom.mjGEOM_BOX
        table.size = [TABLE_BOUND_M, TABLE_BOUND_M, TABLE_HEIGHT_M / 2]
        table.pos = [cx, cy, -TABLE_HEIGHT_M / 2]
        table.group = 3
        table.rgba = [0.62, 0.52, 0.42, 0.0]
        top = world.add_geom()
        top.type = mujoco.mjtGeom.mjGEOM_BOX
        top.size = [TABLE_BOUND_M, TABLE_BOUND_M, 0.015]
        top.pos = [cx, cy, -0.015]
        top.rgba = [0.62, 0.52, 0.42, 1.0]
        top.contype = top.conaffinity = 0
        for sx in (-1, 1):
            for sy in (-1, 1):
                leg = world.add_geom()
                leg.type = mujoco.mjtGeom.mjGEOM_BOX
                leg.size = [0.02, 0.02, (TABLE_HEIGHT_M - 0.03) / 2]
                leg.pos = [cx + sx * 0.22, cy + sy * 0.22, -(TABLE_HEIGHT_M + 0.03) / 2]
                leg.rgba = [0.45, 0.37, 0.3, 1.0]
                leg.contype = leg.conaffinity = 0
    for slot in slots:
        marker = world.add_geom()
        marker.name = f"slot_{slot.key}"
        marker.type = mujoco.mjtGeom.mjGEOM_BOX
        marker.size = [0.035, 0.035, 0.0005]
        marker.pos = [slot.xy_m[0], slot.xy_m[1], 0.0005]
        marker.rgba = [0.2, 0.45, 1.0, 0.0]
        marker.contype = marker.conaffinity = 0
        marker.group = 1
    for each in objects:
        body = world.add_body()
        body.name = each.key
        body.pos = [each.xy_m[0], each.xy_m[1], each.size_m / 2 + BOX_DROP_M]
        body.quat = _yaw_quat(math.radians(each.yaw_deg))
        body.add_freejoint()
        geom = body.add_geom()
        geom.name = each.key
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = [each.size_m / 2] * 3
        geom.density = BOX_DENSITY
        geom.condim = 4
        geom.friction = list(BAR_FRICTION)
        geom.rgba = list(each.rgba)
    light = world.add_light()
    light.pos = [0.4, -0.3, 2.0]
    light.dir = [0.0, 0.0, -1.0]
    return spec.compile()


def goal_case(
    obj: RoomObject,
    slot: Slot,
    xy: tuple[float, float],
    yaw: float,
    n: int,
    misgrasp_picks: int = 0,
) -> FixtureCase:
    """The ``fetch-v1`` case for one goal: this object from where it is now to the slot, with
    ``misgrasp_picks`` injected failed grasps."""
    return FixtureCase(
        case_id=f"goal-{n}-{obj.key}",
        geometry=f"room-{obj.key}-to-{slot.key}",
        box_size_m=obj.size_m,
        initial_xy_m=xy,
        initial_yaw_deg=yaw,
        target_xy_m=slot.xy_m,
        misgrasp_picks=misgrasp_picks,
    )


class RoomWorld(TidybotWorld):
    """The fetch tools in a room with several objects; ``focus`` picks the one a goal moves."""

    def __init__(
        self,
        objects: tuple[RoomObject, ...],
        slots: tuple[Slot, ...],
        assets: Path,
        frame_hook: FrameHook | None = None,
    ) -> None:
        self.objects = {each.key: each for each in objects}
        self.slots = {each.key: each for each in slots}
        self.OBJECT = objects[0].key
        model = build_room(objects, slots, assets)
        first = objects[0]
        case = goal_case(first, slots[0], first.xy_m, first.yaw_deg, 0)
        self._object_geoms = {key: model.geom(key).id for key in self.objects}
        super().__init__(case, FixtureClock(), model, frame_hook)
        self.kin.obstacles |= set(self._object_geoms.values()) - {self._box}
        #: Forbidden contacts over the whole mission (each goal's evaluator sees its own).
        self.all_contacts: list[dict[str, Any]] = []
        self.goals = 0

    # ------------------------------------------------------------------------ the focus
    def _bind(self, key: str) -> None:
        joint = self.model.body(key).jntadr[0]
        self._box_qpos = self.model.jnt_qposadr[joint]
        self._box_dof = self.model.jnt_dofadr[joint]
        self._box = self._object_geoms[key]
        self.OBJECT = key
        self.kin.obstacles = (self.kin.obstacles | set(self._object_geoms.values())) - {self._box}

    def object_pose(self, key: str) -> tuple[float, float, float]:
        """True pose (x, y, yaw degrees) of any object."""
        joint = self.model.body(key).jntadr[0]
        adr = self.model.jnt_qposadr[joint]
        q = self.data.qpos[adr + 3 : adr + 7]
        w, x, y, z = (float(v) for v in q)
        yaw = math.degrees(math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))
        return float(self.data.qpos[adr]), float(self.data.qpos[adr + 1]), yaw

    def object_z(self, key: str) -> float:
        joint = self.model.body(key).jntadr[0]
        return float(self.data.qpos[self.model.jnt_qposadr[joint] + 2])

    def focus(self, key: str, slot_key: str, misgrasp_picks: int = 0) -> SimEvaluator:
        """Point the tools and a fresh evaluator at moving ``key`` to ``slot_key`` (with
        ``misgrasp_picks`` injected failed grasps). The physics, the clock and the robot's pose
        carry over from the goal before."""
        if self.held and key != self.OBJECT:
            raise ValueError(f"holding {self.OBJECT}: it must be put down before moving {key}")
        self.all_contacts.extend(self.contact_events)
        self.goals += 1
        self._bind(key)
        x, y, yaw = self.object_pose(key)
        case = goal_case(
            self.objects[key], self.slots[slot_key], (x, y), yaw, self.goals, misgrasp_picks
        )
        held_before = self.held
        FixtureWorld.__init__(self, case, self.clock)
        self.held = held_before
        self.grasp = self.grasp if held_before else None
        self.contact_events = []
        self.settled_since_ms = None
        self.ready = True
        self.drives = 0
        self._initial_pose = self.box_pose()
        for slot in self.slots.values():
            alpha = 0.45 if slot.key == slot_key else 0.0
            self.model.geom_rgba[self.model.geom(f"slot_{slot.key}").id][3] = alpha
        return SimEvaluator(self)

    def _reset(self) -> None:
        # Only once, when the room is built: let every object settle, not just the focused one.
        super()._reset()
        self._hold(RESET_SETTLE_S)

    def _forbidden(self, a: int, b: int) -> bool:
        pair = {a, b}
        others = set(self._object_geoms.values()) - {self._box}
        if pair & others and not pair & (self._robot | {self._floor}):
            return False  # an idle box resting on a table or on another box
        if pair & others and self._floor in pair:
            return True  # an idle box knocked to the floor
        return super()._forbidden(a, b)

    # ------------------------------------------------------------------ mission services
    def scene(self) -> dict[str, Any]:
        """What perception would report: every object's colour, table and rounded position,
        the robot's base pose and what it holds."""
        step = PERCEPTION_STEP_M
        objects = []
        for key, each in self.objects.items():
            x, y, yaw = self.object_pose(key)
            on_floor = self.object_z(key) < -0.1
            objects.append(
                {
                    "name": each.label,
                    "table": None if on_floor else table_under(x, y),
                    "on_floor": on_floor,
                    "x_m": round(round(x / step) * step, 3),
                    "y_m": round(round(y / step) * step, 3),
                }
            )
        bx, by, heading = (float(v) for v in self.base())
        return {
            "objects": objects,
            "robot": {
                "x_m": round(bx, 2),
                "y_m": round(by, 2),
                "heading_deg": round(math.degrees(heading)),
                "holding": self.objects[self.OBJECT].label if self.held else None,
            },
            "tables": {name: {"x_m": cx, "y_m": cy} for name, (cx, cy) in TABLES.items()},
            "person": {"x_m": START_POSE[0], "y_m": START_POSE[1] - 0.6},
        }

    def free_slots(self, table: str) -> list[str]:
        """Slots on ``table`` with no object within 8 cm."""
        free = []
        for slot in self.slots.values():
            if slot.table != table:
                continue
            clear = all(
                math.hypot(slot.xy_m[0] - p[0], slot.xy_m[1] - p[1]) > 0.08
                for p in (self.object_pose(key) for key in self.objects)
            )
            if clear:
                free.append(slot.key)
        return free

    def disturb(self, key: str, xy: tuple[float, float], yaw_deg: float = 0.0) -> None:
        """Move an object as a person would (not the robot): set it down at ``xy``."""
        joint = self.model.body(key).jntadr[0]
        adr = self.model.jnt_qposadr[joint]
        dof = self.model.jnt_dofadr[joint]
        size = self.objects[key].size_m
        self.data.qpos[adr : adr + 3] = [xy[0], xy[1], size / 2 + 0.002]
        self.data.qpos[adr + 3 : adr + 7] = _yaw_quat(math.radians(yaw_deg))
        self.data.qvel[dof : dof + 6] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._hold(0.5)

    def drive_home(self) -> bool:
        """Drive back to the start pose, where the person stands; ``False`` if the straight path
        is blocked."""
        x, y, yaw = START_POSE
        goal = np.array([x, y, math.radians(yaw)])
        travel = self._travel_pose()
        if not np.allclose(travel, self.data.ctrl[self._arm]):
            self._move(travel, APPROACH_S)
        if not self._base_path_clear(self.base(), goal):
            return False
        self._drive(goal)
        return True

    def snapshot(self, renderer: Any, camera: tuple[float, ...] = SNAPSHOT_CAMERA) -> Any:
        """An RGB frame (uint8 array) from the mission camera."""
        cam = mujoco.MjvCamera()
        cam.lookat[:] = camera[:3]
        cam.distance, cam.azimuth, cam.elevation = camera[3:]
        renderer.update_scene(self.data, cam)
        return renderer.render()


#: The default room: three boxes on table ``a``, one already on table ``b``, and three free
#: slots on ``b``. Boxes are 12 cm or more apart so the gripper can reach each one alone.
DEFAULT_OBJECTS = (
    RoomObject("green_box", "green", (0.12, 0.7, 0.25, 1.0), 0.045, (-0.13, -0.08), 15.0),
    RoomObject("red_box", "red", (0.85, 0.15, 0.12, 1.0), 0.045, (0.02, 0.02), -20.0),
    RoomObject("yellow_box", "yellow", (0.95, 0.8, 0.1, 1.0), 0.04, (0.14, -0.12), 30.0),
    RoomObject("blue_box", "blue", (0.15, 0.35, 0.9, 1.0), 0.045, (0.8, 0.08), 0.0),
)
DEFAULT_SLOTS = (
    Slot("b1", "b", (0.66, -0.1)),
    Slot("b2", "b", (0.82, -0.12)),
    Slot("b3", "b", (0.95, -0.02)),
    Slot("a1", "a", (-0.12, -0.1)),
    Slot("a2", "a", (0.02, -0.02)),
    Slot("a3", "a", (0.14, -0.12)),
)


def default_room(asset_dir: Path, frame_hook: FrameHook | None = None) -> RoomWorld:
    return RoomWorld(DEFAULT_OBJECTS, DEFAULT_SLOTS, asset_dir, frame_hook)


__all__ = [
    "DEFAULT_OBJECTS",
    "DEFAULT_SLOTS",
    "RoomObject",
    "RoomWorld",
    "Slot",
    "default_room",
    "goal_case",
]
