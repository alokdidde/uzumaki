"""Does the decide-then-move split cope with things changing while the robot moves?

A self-contained experiment on the MuJoCo ``pick-place-v1`` world (``uzumaki.sim.world``). It does
not change uzumaki: it subclasses ``SimWorld`` and drives the arm with three movement layers under
the same decision layer, on the same scenes and the same disturbances.

Movement layers ("executors"):

* ``fixed``        - today's skills: plan once from one observation, play the motion to the end.
                     One pick-and-place, no second decision.
* ``fixed_retry``  - today's uzumaki loop: the same fixed skills, but after every skill the planner
                     observes again and decides again (pick if not holding, place if holding).
* ``live``         - live correction: the same geometry (``uzumaki.sim.arm`` planners), but the
                     skill re-reads the object (and goal, and anything in the way) 20 times a
                     second, re-plans when it moved, and stops early with a reason (slipped,
                     missed grasp, blocked, out of reach) so the planner can choose again at once.

Decision layer: the rule planner (``rule-selector-v1`` logic). In pick and place Mushin v0.1
makes the same choices as the rules (see the hard-trial notes), so it stands in for Mushin here;
what Mushin adds or lacks is discussed in the report, not simulated. Every decision takes
``decision_s`` of simulated time during which physics keeps running and the arm holds still
(uzumaki's own harness pauses the world while the planner thinks; this one does not).

Perception: every executor sees the object only through a ``Tracker`` with latency and noise
(a camera pose tracker on a real robot). The goal and obstacles go through the same tracker.

Scenarios (disturbances): nominal, nudge (box slid 3-6 cm while the arm approaches), drift (box
keeps moving at a set speed until touched), slip (box knocked out of the grip mid-carry), goal
(target moved mid-carry), obstacle (something enters the carry path for 2 s, then leaves),
obstacle_stays (it never leaves).

Seeds use the family ``rtc-`` and ``uzumaki.sim.cases.generate_geometry``: no held-out case is
used.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from collections import deque
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from uzumaki.fixture_env import FixtureCase, FixtureClock
from uzumaki.sim import arm
from uzumaki.sim.assets import verify_assets
from uzumaki.sim.cases import BASE_XY, generate_geometry
from uzumaki.sim.live import Perception
from uzumaki.sim.scene import build_model
from uzumaki.sim.world import (
    APPROACH_S,
    CARRY_S,
    CLOSE_S,
    DESCEND_S,
    GRIP_SETTLE_S,
    LIFT_S,
    RELEASE_S,
    RELEASE_SETTLE_S,
    RETREAT_S,
    STEP_MS,
    SimWorld,
)

DT = STEP_MS / 1000
TICK_STEPS = 10  # live control: re-read and re-plan every 50 ms (20 Hz)
MAX_SKILLS = 8
EPISODE_LIMIT_S = 60.0
#: Live executor motion limits (joint space).
VMAX = 2.0  # rad/s
AMAX = 10.0  # rad/s^2
GAIN = 6.0  # 1/s
REPLAN_M = 0.004
REPLAN_DEG = 3.0
#: Success: same thresholds as the uzumaki evaluator.
XY_TOL = 0.02
YAW_TOL = 10.0
REST_TOL = 0.003
PARK = np.array([0.8, 0.8, 0.3])
OBSTACLE_HALF = np.array([0.02, 0.02, 0.10])
#: The obstacle appears this far (horizontally) ahead of the gripper on its remaining path.
AHEAD_M = 0.20


# ----------------------------------------------------------------------------- perception
@dataclass
class TrackerSpec:
    name: str
    latency_s: float
    pos_sigma_m: float
    yaw_sigma_deg: float


TRACKERS = {
    "perfect": TrackerSpec("perfect", 0.0, 0.0, 0.0),
    "realistic": TrackerSpec("realistic", 0.10, 0.003, 2.0),
    "poor": TrackerSpec("poor", 0.20, 0.006, 4.0),
}


class Tracker:
    """Delayed, noisy reading of a pose history recorded every physics step."""

    def __init__(self, spec: TrackerSpec, rng: np.random.Generator) -> None:
        self.spec = spec
        self.rng = rng
        self.lag = round(spec.latency_s * 1000 / STEP_MS)

    def read(self, history: deque) -> np.ndarray:
        index = max(0, len(history) - 1 - self.lag)
        x, y, yaw = history[index]
        s = self.spec
        return np.array(
            [
                x + self.rng.normal(0, s.pos_sigma_m) if s.pos_sigma_m else x,
                y + self.rng.normal(0, s.pos_sigma_m) if s.pos_sigma_m else y,
                yaw + self.rng.normal(0, s.yaw_sigma_deg) if s.yaw_sigma_deg else yaw,
            ]
        )


class Filter:
    """Least-squares line through the last half second of tracker readings: a smoothed pose now
    and a velocity, used to lead a moving object by the tracker latency plus a short horizon."""

    def __init__(self, lead_s: float) -> None:
        self.lead_s = lead_s
        self.samples: deque = deque(maxlen=16)

    def reset(self) -> None:
        self.samples.clear()

    def add(self, t: float, pose: np.ndarray) -> np.ndarray:
        if self.samples:
            last = self.samples[-1][1]
            if np.hypot(*(pose[:2] - last[:2])) > 0.03:  # jumped (nudged, dropped): restart
                self.samples.clear()
        self.samples.append((t, pose.copy()))
        if len(self.samples) < 4:
            return pose
        ts = np.array([s[0] for s in self.samples])
        ps = np.array([s[1] for s in self.samples])
        ps[:, 2] = ps[0, 2] + (((ps[:, 2] - ps[0, 2]) + 180) % 360 - 180)  # unwrap yaw
        tc = ts - ts.mean()
        out = ps.mean(axis=0)
        slope = (tc[:, None] * (ps - out)).sum(axis=0) / max((tc * tc).sum(), 1e-9)
        now = ps.mean(axis=0) + slope * (ts[-1] - ts.mean())
        speed = float(np.hypot(slope[0], slope[1]))
        if speed > 0.006:
            now[:2] += slope[:2] * self.lead_s
        return now


# ----------------------------------------------------------------------------- world
def _with_obstacle(rig: arm.ArmRig) -> arm.ArmRig:
    previous = rig.customize

    def customize(spec: Any) -> None:
        if previous is not None:
            previous(spec)
        body = spec.worldbody.add_body()
        body.name = "obstacle"
        body.mocap = True
        body.pos = list(PARK)
        geom = body.add_geom()
        geom.name = "obstacle"
        geom.type = mujoco.mjtGeom.mjGEOM_BOX
        geom.size = list(OBSTACLE_HALF)
        geom.rgba = [0.9, 0.3, 0.2, 1.0]

    return dataclasses.replace(rig, customize=customize)


class RTWorld(SimWorld):
    """``SimWorld`` with a movable goal, an obstacle, per-step disturbances and pose history."""

    def __init__(self, case: FixtureCase, model: Any, rig: arm.ArmRig) -> None:
        self.target = np.array(case.target_xy_m, dtype=float)
        self.box_hist: deque = deque(maxlen=200)
        self.obst_hist: deque = deque(maxlen=200)
        self.goal_hist: deque = deque(maxlen=200)
        self.disturbance: Disturbance | None = None
        self.collided = False
        self.collision_pairs: list = []
        self.skill_started = 0.0
        self.skill_kind = ""
        self.carry_path: tuple[Any, Any] | None = None
        self.ep: Any = None  # the Episode, for the built-in tools' view of the obstacle
        super().__init__(case, FixtureClock(), model, None, rig)
        self._mocap = model.body("obstacle").mocapid[0]
        self._obst_geom = model.geom("obstacle").id
        self._box_body = model.body("box").id
        self._record()

    def t(self) -> float:
        return (self.clock() - self.started_ms) / 1000 if self.started_ms else self.clock() / 1000

    def _path_blocked(self, start: Any, end: Any) -> bool:
        """The obstacle, as the tracker sees it, near the straight joint-space move (the same
        test the experiment's own live executor uses)."""
        o = self.ep.see_obstacle()
        if o[2] > 0.5:
            return False
        margin = OBSTACLE_HALF[:2] + self.case.box_size_m / 2 + 0.06
        q0 = np.asarray(start, dtype=float)
        for k in range(9):
            p = self.site_at(q0 + (np.asarray(end, dtype=float) - q0) * k / 8)
            if (
                abs(p[0] - o[0]) < margin[0]
                and abs(p[1] - o[1]) < margin[1]
                and p[2] > o[2] - OBSTACLE_HALF[2] - 0.05
            ):
                return True
        return False

    def _goal(self) -> tuple[float, float, float, float] | None:
        return float(self.target[0]), float(self.target[1]), self.case.box_size_m / 2, 0.0

    def _record(self) -> None:
        x, y, yaw = self.box_pose()
        self.box_hist.append((x, y, yaw))
        o = self.data.mocap_pos[self._mocap] if hasattr(self, "_mocap") else PARK
        self.obst_hist.append((float(o[0]), float(o[1]), float(o[2])))
        self.goal_hist.append((float(self.target[0]), float(self.target[1]), 0.0))

    def _step(self, count: int) -> None:
        for _ in range(count):
            if self.disturbance is not None:
                self.disturbance.apply(self)
            mujoco.mj_step(self.model, self.data)
            self.data.xfrc_applied[self._box_body] = 0.0
            self.clock.advance(STEP_MS)
            self._check_contacts()
            for i in range(self.data.ncon):
                c = self.data.contact[i]
                if self._obst_geom in (int(c.geom1), int(c.geom2)):
                    other = int(c.geom2) if int(c.geom1) == self._obst_geom else int(c.geom1)
                    if other in self._robot or other == self._box:
                        self.collided = True
                        self.collision_pairs.append(("obstacle", self._names[other]))
            if self.contact_events:
                self.collided = True
            self._record()

    def robot_touches_box(self) -> bool:
        for i in range(self.data.ncon):
            c = self.data.contact[i]
            pair = {int(c.geom1), int(c.geom2)}
            if self._box in pair and pair & self._robot:
                return True
        return False

    def holding(self) -> bool:
        return self._gripper_holding()

    def site_at(self, q: Any) -> np.ndarray:
        kin = self.kin
        kin.data.qpos[kin.qpos] = q
        mujoco.mj_kinematics(self.model, kin.data)
        return kin.data.site_xpos[kin.site].copy()

    def success(self) -> tuple[bool, dict[str, Any]]:
        x, y, yaw = self.box_pose()
        err = math.hypot(x - self.target[0], y - self.target[1])
        resting = abs(self.box_z() - self.case.box_size_m / 2) <= REST_TOL
        ok = (
            not self.collided
            and not self.holding()
            and resting
            and err <= XY_TOL
            and abs(((yaw + 45) % 90) - 45) <= YAW_TOL  # a cube turned 90 degrees looks the same
            and self.box_speed() < 0.01
        )
        return ok, {"xy_err_m": round(err, 4), "yaw_err_deg": round(abs(((yaw + 45) % 90) - 45), 1)}


# ----------------------------------------------------------------------------- disturbances
def _in_reach(x: float, y: float) -> bool:
    r = math.hypot(x - BASE_XY[0], y - BASE_XY[1])
    return 0.15 <= r <= 0.25 and x <= -0.03 and abs(x) <= 0.22 and abs(y) <= 0.22


class Disturbance:
    def __init__(self, rng: np.random.Generator) -> None:
        self.rng = rng

    def apply(self, w: RTWorld) -> None:  # called before every physics step
        pass


class Nudge(Disturbance):
    """While the arm approaches for a pick, someone slides the box 3-6 cm and turns it."""

    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__(rng)
        self.at = rng.uniform(0.4, 1.4)
        self.done = False
        self.slide: tuple[np.ndarray, np.ndarray, float, float] | None = None
        self.k = 0

    def apply(self, w: RTWorld) -> None:
        if self.done or w.skill_kind != "pick" or w.holding():
            return
        if self.slide is None:
            if w.t() - w.skill_started < self.at:
                return
            x0, y0, yaw0 = w.box_pose()
            for _ in range(100):
                d = self.rng.uniform(0.03, 0.06)
                a = self.rng.uniform(0, 2 * math.pi)
                x1, y1 = x0 + d * math.cos(a), y0 + d * math.sin(a)
                if _in_reach(x1, y1):
                    break
            else:
                self.done = True
                return
            turn = yaw0 + self.rng.uniform(-25, 25)
            self.slide = (np.array([x0, y0]), np.array([x1, y1]), yaw0, turn)
        start, end, yaw0, yaw1 = self.slide
        n = 50  # 0.25 s
        self.k += 1
        a = min(1.0, self.k / n)
        xy = start + (end - start) * a
        yaw = math.radians(yaw0 + (yaw1 - yaw0) * a)
        adr = w._box_qpos
        w.data.qpos[adr : adr + 2] = xy
        w.data.qpos[adr + 3 : adr + 7] = [math.cos(yaw / 2), 0, 0, math.sin(yaw / 2)]
        w.data.qvel[w._box_dof : w._box_dof + 6] = 0
        if a >= 1.0:
            self.done = True


class Drift(Disturbance):
    """The box keeps sliding at ``speed`` m/s (turning back at the edge of reach) until the robot
    touches it: a pushed or conveyed object."""

    def __init__(self, rng: np.random.Generator, speed: float) -> None:
        super().__init__(rng)
        self.speed = speed
        a = rng.uniform(0, 2 * math.pi)
        self.v = np.array([math.cos(a), math.sin(a)]) * speed
        self.stopped = False

    def apply(self, w: RTWorld) -> None:
        if self.stopped:
            return
        if w.robot_touches_box() or w.box_z() > w.case.box_size_m / 2 + 0.005:
            self.stopped = True
            return
        x, y = w.box_xy()
        nx, ny = x + self.v[0] * DT, y + self.v[1] * DT
        if not _in_reach(nx, ny):
            a = math.atan2(
                BASE_XY[1] + 0.20 * math.cos(math.radians(40)) - y,
                BASE_XY[0] - 0.20 * math.sin(math.radians(40)) - x,
            )
            a += self.rng.uniform(-0.8, 0.8)
            self.v = np.array([math.cos(a), math.sin(a)]) * self.speed
            nx, ny = x + self.v[0] * DT, y + self.v[1] * DT
        adr = w._box_qpos
        w.data.qpos[adr : adr + 2] = [nx, ny]
        w.data.qvel[w._box_dof : w._box_dof + 2] = self.v
        w.data.qvel[w._box_dof + 2 : w._box_dof + 6] = 0


class Slip(Disturbance):
    """Mid-carry the box slips out of the grip: the jaws let go for 100 ms (a grip glitch or a
    knock), then close again on nothing."""

    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__(rng)
        self.at = rng.uniform(0.3, 1.0)
        self.k = -1

    def apply(self, w: RTWorld) -> None:
        if self.k > 20:
            return
        if self.k < 0:
            if w.skill_kind == "place" and w.holding() and w.t() - w.skill_started >= self.at:
                self.k = 0
                self.closed = float(w.data.ctrl[w._grip])
            else:
                return
        w.data.ctrl[w._grip] = w.rig.grip_open if self.k < 20 else self.closed
        self.k += 1


class GoalMove(Disturbance):
    """Mid-carry the target moves 6-12 cm (someone points at a new spot)."""

    def __init__(self, rng: np.random.Generator) -> None:
        super().__init__(rng)
        self.at = rng.uniform(0.3, 1.0)
        self.done = False

    def apply(self, w: RTWorld) -> None:
        if self.done or w.skill_kind != "place" or w.t() - w.skill_started < self.at:
            return
        self.done = True
        x0, y0 = w.target
        for _ in range(200):
            d = self.rng.uniform(0.06, 0.12)
            a = self.rng.uniform(0, 2 * math.pi)
            x1, y1 = x0 + d * math.cos(a), y0 + d * math.sin(a)
            r = math.hypot(x1 - BASE_XY[0], y1 - BASE_XY[1])
            if 0.15 <= r <= 0.24 and x1 >= 0.03 and abs(y1) <= 0.2:
                w.target[:] = (x1, y1)
                return


class Obstacle(Disturbance):
    """Mid-carry something (a hand) enters the carry path ahead of the gripper for ``stay_s``."""

    def __init__(self, rng: np.random.Generator, stay_s: float | None) -> None:
        super().__init__(rng)
        self.at = rng.uniform(0.1, 0.3)
        self.stay_s = stay_s
        self.since: float | None = None
        self.gone = False

    def apply(self, w: RTWorld) -> None:
        if self.gone:
            return
        if self.since is None:
            if w.skill_kind != "place" or w.carry_path is None or not w.holding():
                return
            if w.t() - w.skill_started < self.at:
                return
            q0, q1 = w.carry_path
            now = w.data.site_xpos[w.kin.site].copy()
            cur = w.data.ctrl[w._arm].copy()
            spot = w.site_at(np.asarray(q1))
            for k in range(1, 41):  # first point of the remaining path >= AHEAD_M away
                p = w.site_at(cur + (np.asarray(q1) - cur) * k / 40)
                if math.hypot(p[0] - now[0], p[1] - now[1]) >= AHEAD_M:
                    spot = p
                    break
            w.data.mocap_pos[w._mocap] = [spot[0], spot[1], spot[2] + 0.07]
            self.since = w.t()
            return
        if self.stay_s is not None and w.t() - self.since >= self.stay_s:
            w.data.mocap_pos[w._mocap] = PARK
            self.gone = True


def make_disturbance(name: str, rng: np.random.Generator) -> Disturbance:
    if name == "nominal":
        return Disturbance(rng)
    if name == "nudge":
        return Nudge(rng)
    if name.startswith("drift"):
        cm = float(name.split("_")[1]) if "_" in name else 2.0
        return Drift(rng, cm / 100)
    if name == "slip":
        return Slip(rng)
    if name == "goal":
        return GoalMove(rng)
    if name == "obstacle":
        return Obstacle(rng, 2.0)
    if name == "obstacle_stays":
        return Obstacle(rng, None)
    raise ValueError(name)


# ----------------------------------------------------------------------------- executors
@dataclass
class Episode:
    w: RTWorld
    tracker: Tracker
    decision_s: float
    log: list = field(default_factory=list)

    def see_box(self) -> np.ndarray:
        return self.tracker.read(self.w.box_hist)

    def observe_box(self, history: deque | None = None) -> np.ndarray:
        """What an ``observe`` returns: the mean of the last half second of tracker readings
        (10 at 20 Hz), the same smoothing the live executor gets, without its velocity lead."""
        hist = list(self.w.box_hist if history is None else history)
        reads = [
            self.tracker.read(deque(hist[: len(hist) - 10 * j] or hist[:1])) for j in range(10)
        ]
        reads = np.array(reads)
        reads[:, 2] = reads[0, 2] + (((reads[:, 2] - reads[0, 2]) + 180) % 360 - 180)
        return reads.mean(axis=0)

    def see_goal(self) -> np.ndarray:
        g = self.tracker.read(self.w.goal_hist)
        return g[:2]

    def see_obstacle(self) -> np.ndarray:
        idx = max(0, len(self.w.obst_hist) - 1 - self.tracker.lag)
        return np.array(self.w.obst_hist[idx])


class FixedExecutor:
    """Today's skills, plan once and play to the end (mirrors ``SimWorld.pick`` / ``place``)."""

    name = "fixed"

    def pick(self, ep: Episode, obs: dict[str, Any]) -> tuple[str, Any]:
        w = ep.w
        x, y, yaw = obs["box"]
        g = obs["goal"]
        grasp = arm.plan_grasp(
            w.kin, x, y, yaw, w.case.box_size_m / 2, (g[0], g[1], w.case.box_size_m / 2, 0.0)
        )
        if grasp is None:
            return "unreachable", None
        w._move(w.kin.ready_toward(grasp.hover), APPROACH_S, grip=w.rig.grip_open)
        w._move(grasp.hover, APPROACH_S)
        w._move(grasp.grasp, DESCEND_S)
        w._move(grasp.grasp, CLOSE_S, grip=w.rig.grip_closed)
        w._hold(GRIP_SETTLE_S)
        w._move(grasp.carry, LIFT_S)
        return ("held", grasp) if w.holding() else ("misgrasp", None)

    def place(self, ep: Episode, obs: dict[str, Any], grasp: Any) -> str:
        w = ep.w
        g = obs["goal"]
        placement = arm.plan_place(w.kin, grasp, g[0], g[1], w.case.box_size_m / 2, 0.0)
        if placement is None:
            return "unreachable"
        w.carry_path = (w.data.ctrl[w._arm].copy(), placement.approach)
        w._move(placement.approach, CARRY_S)
        w._move(placement.release, DESCEND_S)
        w._move(placement.release, RELEASE_S, grip=w.rig.grip_open)
        w._hold(RELEASE_SETTLE_S)
        w._move(placement.approach, RETREAT_S)
        return "released"


class BuiltinExecutor:
    """Uzumaki's own ``pick`` / ``place`` tools with live correction on (``uzumaki.sim.live``),
    called the way a planner calls them. The world reports the obstacle through
    ``_path_blocked``, seen through the same tracker."""

    name = "builtin"

    def pick(self, ep: Episode, obs: dict[str, Any]) -> tuple[str, Any]:
        w = ep.w
        spec = ep.tracker.spec
        seed = int(w.case.case_id.split("-")[-1])
        w.perception = Perception(spec.latency_s, spec.pos_sigma_m, spec.yaw_sigma_deg, seed)
        x, y, yaw = obs["box"]
        observation = w.observe({})
        reply = w.pick(
            {
                "observation_id": observation["observation_id"],
                "x_m": float(x),
                "y_m": float(y),
                "yaw_deg": float(yaw),
                "grasp_height_m": w.case.box_size_m / 2,
            }
        )
        if reply["status"] == "ok":
            return "held", w.grasp
        return reply.get("reason") or reply["status"], None

    def place(self, ep: Episode, obs: dict[str, Any], grasp: Any) -> str:
        w = ep.w
        g = obs["goal"]
        placement = arm.plan_place(w.kin, grasp, g[0], g[1], w.case.box_size_m / 2, 0.0)
        if placement is not None:  # where the obstacle appears (ahead on this path)
            w.carry_path = (w.data.ctrl[w._arm].copy(), placement.approach)
        observation = w.observe({})
        reply = w.place(
            {
                "observation_id": observation["observation_id"],
                "x_m": float(g[0]),
                "y_m": float(g[1]),
                "z_m": w.case.box_size_m / 2,
                "yaw_deg": 0.0,
            }
        )
        if reply["status"] == "ok":
            return "released"
        raise Stop(reply.get("reason") or reply["status"])


class Stop(Exception):
    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


class LiveExecutor:
    """Same geometry, re-read and re-planned at 20 Hz, with early stops that carry a reason."""

    name = "live"

    def __init__(self) -> None:
        self.vel: np.ndarray | None = None
        self.last_grasp: Any = None

    # -- low level -------------------------------------------------------------------------
    def _servo_step(self, w: RTWorld, target: np.ndarray, feed: np.ndarray | None = None) -> None:
        cmd = w.data.ctrl[w._arm].copy()
        if self.vel is None:
            self.vel = np.zeros_like(cmd)
        # follow the target's own motion (feed-forward) and close the remaining gap
        ff = np.zeros_like(cmd) if feed is None else feed
        want = np.clip(ff + GAIN * (target - cmd), -VMAX, VMAX)
        dv = np.clip(want - self.vel, -AMAX * DT, AMAX * DT)
        self.vel = self.vel + dv
        w.data.ctrl[w._arm] = cmd + self.vel * DT

    def _brake(self, ep: Episode) -> None:
        """Stop the arm as fast as the acceleration limit allows."""
        w = ep.w
        while self.vel is not None and np.abs(self.vel).max() > 1e-3:
            dv = np.clip(-self.vel, -AMAX * DT, AMAX * DT)
            self.vel = self.vel + dv
            w.data.ctrl[w._arm] = w.data.ctrl[w._arm] + self.vel * DT
            w._step(1)
        self.vel = np.zeros(len(w._arm))

    def _run(
        self,
        ep: Episode,
        target_fn,
        *,
        grip: float | None = None,
        grip_s: float = 0.0,
        tol: float = 0.02,
        min_s: float = 0.0,
        timeout: float = 6.0,
        monitor=None,
        may_finish=None,
        follow: bool = False,
    ) -> None:
        """Servo toward ``target_fn()`` (re-evaluated every tick) until close and settled."""
        w = ep.w
        t0 = w.t()
        grip0 = float(w.data.ctrl[w._grip])
        target = target_fn()
        feed = np.zeros_like(target)
        k = 0
        while True:
            if k % TICK_STEPS == 0 and k > 0:
                previous, target = target, target_fn()
                # the target's speed over the last tick, ignoring re-plans that jump
                step = (np.asarray(target) - np.asarray(previous)) / (TICK_STEPS * DT)
                if follow:  # only when chasing a moving object
                    feed = np.where(np.abs(step) < 0.6, step, 0.0)
                if monitor is not None:
                    monitor()
            if w.collided:
                raise Stop("collision")
            self._servo_step(w, target, feed)
            if grip is not None and grip_s > 0:
                a = min(1.0, (w.t() - t0) / grip_s)
                w.data.ctrl[w._grip] = grip0 + (grip - grip0) * a
            w._step(1)
            k += 1
            elapsed = w.t() - t0
            cmd = w.data.ctrl[w._arm]
            q = w.data.qpos[w.kin.qpos]
            if (
                elapsed >= max(min_s, grip_s)
                and (may_finish is None or may_finish())
                and np.abs(cmd - target).max() < 0.03
                and np.abs(q - target).max() < tol
                and np.abs(self.vel - feed).max() < 0.3
            ):
                return
            if elapsed > timeout:
                raise Stop("timeout")

    # -- skills ----------------------------------------------------------------------------
    def pick(self, ep: Episode, obs: dict[str, Any]) -> tuple[str, Any]:
        w = ep.w
        h = w.case.box_size_m / 2
        filt = Filter(lead_s=ep.tracker.spec.latency_s + 0.15)
        state: dict[str, Any] = {"grasp": None, "est": None, "quarter": None, "lost": 0}

        def plan() -> Any:
            est = filt.add(w.t(), ep.see_box())
            old = state["est"]
            if old is not None and state["grasp"] is not None:
                moved = math.hypot(est[0] - old[0], est[1] - old[1])
                turned = abs(((est[2] - old[2]) + 45) % 90 - 45)
                if moved < REPLAN_M and turned < REPLAN_DEG:
                    return state["grasp"]
            g = ep.see_goal()
            goal = (g[0], g[1], h, 0.0)
            grasp = None
            if state["quarter"] is not None:
                # keep the jaw where it was: the quarter turn nearest the previous jaw yaw
                q = min(
                    range(4),
                    key=lambda k: abs(
                        arm.wrap(math.radians(est[2]) + k * math.pi / 2 - state["quarter"])
                    ),
                )
                grasp = arm.plan_grasp(w.kin, est[0], est[1], est[2], h, goal, quarters=(q,))
                if grasp is not None and arm.plan_place(w.kin, grasp, *goal) is None:
                    grasp = None  # that jaw angle could not place it at the goal: choose again
            if grasp is None:
                grasp = arm.plan_grasp(w.kin, est[0], est[1], est[2], h, goal)
            if grasp is None:
                state["lost"] += 1
                if state["lost"] > 10:
                    raise Stop("object_out_of_reach")
                return state["grasp"]
            state["lost"] = 0
            state["quarter"] = grasp.jaw_yaw
            state["grasp"], state["est"] = grasp, est
            return grasp

        self.last_grasp = None
        if plan() is None:
            return "unreachable", None
        self.vel = None
        # approach: rise and turn, then hover over where the box is now
        self._run(
            ep,
            lambda: w.kin.ready_toward(plan().hover),
            grip=w.rig.grip_open,
            grip_s=0.4,
            tol=0.08,
            timeout=4.0,
        )
        self._run(ep, lambda: plan().hover, tol=0.02, timeout=4.0, follow=True)
        # descend, still following the box; go back up if it moved too far meanwhile
        for _attempt in range(4):
            start_est = state["est"].copy()

            def descend_target(start_est: np.ndarray = start_est) -> Any:
                grasp = plan()
                if math.hypot(*(state["est"][:2] - start_est[:2])) > 0.05:
                    raise Stop("_reapproach")
                return grasp.grasp

            try:
                self._run(ep, descend_target, tol=0.03, min_s=0.3, timeout=3.0, follow=True)
                break
            except Stop as stop:
                if stop.reason != "_reapproach":
                    raise
                self._run(ep, lambda: plan().hover, tol=0.03, timeout=3.0)
        else:
            raise Stop("object_keeps_moving")
        # close while holding position on the box
        grasp = state["grasp"]
        self.last_grasp = grasp
        # the jaws push the arm a little as they close on the box: only the grip has to finish
        self._run(
            ep, lambda: grasp.grasp, grip=w.rig.grip_closed, grip_s=CLOSE_S, tol=0.5, timeout=2.0
        )
        w._hold(GRIP_SETTLE_S)
        if not w.holding():
            w.data.ctrl[w._grip] = w.rig.grip_open
            self._run(ep, lambda: grasp.hover, tol=0.05, timeout=2.0)
            raise Stop("missed_grasp")

        def lifting() -> None:
            if not w.holding():
                raise Stop("slipped")

        self._run(ep, lambda: grasp.carry, tol=0.03, timeout=3.0, monitor=lifting)
        return "held", grasp

    def place(self, ep: Episode, obs: dict[str, Any], grasp: Any) -> str:
        w = ep.w
        h = w.case.box_size_m / 2
        state: dict[str, Any] = {"placement": None, "goal": None, "blocked_since": None}
        goal_filter = Filter(lead_s=0.0)

        def plan() -> Any:
            g = goal_filter.add(w.t(), np.array([*ep.see_goal(), 0.0]))[:2]
            if state["goal"] is not None and np.hypot(*(g - state["goal"])) < REPLAN_M:
                return state["placement"]
            placement = arm.plan_place(w.kin, grasp, g[0], g[1], h, 0.0)
            if placement is not None and state["placement"] is not None:
                # a re-plan mid-motion starts from here, not from the carry pose: check that path
                if not w.kin.path_clear(w.data.ctrl[w._arm].copy(), placement.approach):
                    placement = None
            if placement is None:
                if state["placement"] is None:
                    raise Stop("goal_unreachable")
                return state["placement"]
            state["placement"], state["goal"] = placement, g
            w.carry_path = (w.data.ctrl[w._arm].copy(), placement.approach)
            return placement

        def path_blocked(target: np.ndarray) -> bool:
            o = ep.see_obstacle()
            if o[2] > 0.5:
                return False
            margin = OBSTACLE_HALF[:2] + w.case.box_size_m / 2 + 0.06
            q0 = w.data.ctrl[w._arm].copy()
            for k in range(9):
                p = w.site_at(q0 + (target - q0) * k / 8)
                if (
                    abs(p[0] - o[0]) < margin[0]
                    and abs(p[1] - o[1]) < margin[1]
                    and p[2] > o[2] - OBSTACLE_HALF[2] - 0.05
                ):
                    return True
            return False

        def carry_target(final: str) -> Any:
            if not w.holding():
                raise Stop("dropped")
            placement = plan()
            target = getattr(placement, final)
            if path_blocked(target):
                if state["blocked_since"] is None:
                    state["blocked_since"] = w.t()
                if w.t() - state["blocked_since"] > 4.0:
                    raise Stop("blocked")
                return w.data.ctrl[w._arm].copy()
            state["blocked_since"] = None
            return target

        if plan() is None:
            return "unreachable"
        self.vel = None
        try:
            clear = lambda: state["blocked_since"] is None  # noqa: E731
            self._run(
                ep, lambda: carry_target("approach"), tol=0.02, timeout=12.0, may_finish=clear
            )
            self._run(
                ep,
                lambda: carry_target("release"),
                tol=0.03,
                min_s=0.3,
                timeout=8.0,
                may_finish=clear,
            )
        except Stop as stop:
            if stop.reason in ("dropped", "blocked"):
                self._brake(ep)
            if stop.reason == "dropped":
                w.data.ctrl[w._grip] = w.rig.grip_open  # let go, ready to pick it up again
            raise
        placement = state["placement"]
        self._run(
            ep, lambda: placement.release, grip=w.rig.grip_open, grip_s=RELEASE_S, timeout=2.0
        )
        w._hold(RELEASE_SETTLE_S)
        self._run(ep, lambda: placement.approach, tol=0.03, timeout=2.0)
        return "released"


# ----------------------------------------------------------------------------- episode
def run_episode(
    executor_name: str,
    scenario: str,
    seed: int,
    decision_s: float,
    tracker_name: str,
    rig_name: str = "so101",
) -> dict[str, Any]:
    rng = np.random.default_rng([seed, sum(map(ord, scenario))])
    geo = generate_geometry(f"rtc-{seed}")
    case = FixtureCase(
        case_id=f"rtc-{seed}",
        geometry="rtc",
        box_size_m=geo["box_size_m"],
        initial_xy_m=tuple(geo["initial_xy_m"]),
        initial_yaw_deg=geo["initial_yaw_deg"],
        target_xy_m=tuple(geo["target_xy_m"]),
    )
    rig = _with_obstacle(arm.rig_named(rig_name))
    model = build_model(case, verify_assets(), rig)
    w = RTWorld(case, model, rig)
    w.started_ms = w.clock()
    tracker = Tracker(TRACKERS[tracker_name], np.random.default_rng([seed, 99]))
    ep = Episode(w, tracker, decision_s)
    w.disturbance = make_disturbance(scenario, rng)
    w.live_motion = executor_name == "builtin"
    w.ep = ep
    executor: Any
    if executor_name == "live":
        executor = LiveExecutor()
    elif executor_name == "builtin":
        executor = BuiltinExecutor()
    else:
        executor = FixedExecutor()
    retry = executor_name != "fixed"
    skills = 0
    grasp = None
    outcome = "budget"
    decisions = []
    while skills < MAX_SKILLS and w.t() < EPISODE_LIMIT_S:
        obs = {
            "box": ep.observe_box(),
            "goal": ep.observe_box(w.goal_hist)[:2],
            "holding": w.holding(),
        }
        w._hold(decision_s)  # the world keeps moving while the planner thinks
        if w.collided:
            outcome = "collision"
            break
        if not obs["holding"]:
            x, y, yaw = obs["box"]
            near = math.hypot(x - obs["goal"][0], y - obs["goal"][1]) <= 0.015
            if near and abs(((yaw + 45) % 90) - 45) <= 8 and skills > 0:
                outcome = "done"
                break
            kind = "pick"
        else:
            kind = "place"
        if not retry and skills >= 2:
            outcome = "no_retry"
            break
        w.skill_kind, w.skill_started = kind, w.t()
        skills += 1
        try:
            if kind == "pick":
                result, g = executor.pick(ep, obs)
                if g is not None:
                    grasp = g
            else:
                if grasp is None:
                    result = "no_grasp"
                else:
                    result = executor.place(ep, obs, grasp)
        except Stop as stop:
            result = "stop:" + stop.reason
            if kind == "pick" and getattr(executor, "last_grasp", None) is not None:
                grasp = executor.last_grasp  # stopped after closing: it may hold the box
        w.skill_kind = ""
        decisions.append({"t": round(w.t(), 2), "skill": kind, "result": result})
        if w.collided:
            outcome = "collision"
            break
        if not retry and kind == "pick" and result != "held":
            outcome = "no_retry"
            break
    w.disturbance = None if scenario != "obstacle_stays" else w.disturbance
    w._hold(0.6)
    ok, final = w.success()
    return {
        "executor": executor_name,
        "scenario": scenario,
        "seed": seed,
        "decision_s": decision_s,
        "tracker": tracker_name,
        "rig": rig_name,
        "success": bool(ok),
        "outcome": outcome,
        "collision": bool(w.collided),
        "time_s": round(w.t(), 2),
        "skills": skills,
        "decisions": decisions,
        **final,
    }


def _job(args: tuple) -> dict[str, Any]:
    try:
        return run_episode(*args)
    except Exception as exc:  # keep the sweep going; errors are counted in the summary
        return {
            "executor": args[0],
            "scenario": args[1],
            "seed": args[2],
            "decision_s": args[3],
            "tracker": args[4],
            "error": repr(exc),
            "success": False,
        }


def main(argv: list[str]) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--executors", default="fixed,fixed_retry,live")
    p.add_argument("--scenarios", default="nominal,nudge,drift,slip,goal,obstacle,obstacle_stays")
    p.add_argument("--seeds", type=int, default=40)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--decision", default="0.3")
    p.add_argument("--trackers", default="realistic")
    p.add_argument("--rig", default="so101")
    p.add_argument("--out", required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args(argv)
    jobs = [
        (e, s, a.seed_offset + i, float(d), t, a.rig)
        for e in a.executors.split(",")
        for s in a.scenarios.split(",")
        for d in a.decision.split(",")
        for t in a.trackers.split(",")
        for i in range(a.seeds)
    ]
    t0 = time.time()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers) as pool, out.open("w") as fh:
        for r in pool.map(_job, jobs, chunksize=2):
            fh.write(json.dumps(r) + "\n")
    print(f"{len(jobs)} episodes in {time.time() - t0:.0f} s -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
