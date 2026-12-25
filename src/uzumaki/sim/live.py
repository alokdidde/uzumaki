"""Live correction for the simulated ``pick`` and ``place``: look again while moving.

A fixed motion plans once from the tool arguments and plays to the end. A live motion uses the
same planners (``uzumaki.sim.arm``) but re-reads the object, the goal and anything in the way
every ``TICK_S`` (20 times a second), re-plans when they moved, and stops early with a reason
when something goes wrong, so the planner above can choose again at once instead of after the
whole motion. See ``experiments/realtime`` for the test that motivated it (fixed plan + retry
150/200 disturbed scenes, live 200/200, no collisions).

Stop reasons (``LiveStop.reason``), shared with the tabletop drawer steps' vocabulary:

* ``misgrasp``    the jaws closed on nothing
* ``slipped``     the object left the grip while lifting or carrying it
* ``unreachable`` the object moved where no grasp reaches it, or kept moving away
* ``blocked``     something stayed in the path longer than ``BLOCKED_TIMEOUT_S``

The servo is a rate- and acceleration-limited joint-space follower with feed-forward of the
target's own motion while chasing an object. Perception is the world's own estimate (the true
pose plus ``ESTIMATE_OFFSET``, as ``observe`` reports it), optionally delayed and noisy
(``Perception``) to imitate a camera tracker.
"""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from uzumaki.sim import arm

if TYPE_CHECKING:
    from uzumaki.sim.world import SimWorld

STEP_S = 0.005
TICK_STEPS = 10
TICK_S = TICK_STEPS * STEP_S
#: Joint-space motion limits of the live servo.
VMAX = 2.0  # rad/s
AMAX = 10.0  # rad/s^2
GAIN = 6.0  # 1/s
#: A target speed above this (rad/s) is a re-plan jump, not motion to follow.
FOLLOW_MAX = 0.6
#: Re-plan the grasp when the estimate moved or turned more than this.
REPLAN_M = 0.004
REPLAN_DEG = 3.0
#: Go back to the hover pose when the object moved this far during the descent.
REAPPROACH_M = 0.05
REAPPROACHES = 3
#: Ticks in a row with no reachable grasp, the object ``LOST_M`` from the last plan, to give up.
LOST_TICKS = 10
LOST_M = 0.03
BLOCKED_TIMEOUT_S = 4.0
#: Follow the goal live only when the place was asked for at the goal (within this).
GOAL_MATCH_M = 0.01
#: Smoothing window of the object estimate (readings) and the speed above which it is led.
WINDOW = 16
LEAD_ABOVE_M_S = 0.006
LEAD_S = 0.15


class LiveStop(Exception):
    """A live motion stopped early; ``reason`` is one of the module's stop reasons."""

    def __init__(self, reason: str) -> None:
        super().__init__(reason)
        self.reason = reason


@dataclass(frozen=True)
class Perception:
    """How the live loop sees poses: ``latency_s`` late, with Gaussian noise (m, degrees)."""

    latency_s: float = 0.0
    pos_sigma_m: float = 0.0
    yaw_sigma_deg: float = 0.0
    seed: int = 0


class _Estimate:
    """Least-squares line through recent readings: a smoothed pose now and its velocity, led by
    the perception latency plus ``LEAD_S`` when the object moves."""

    def __init__(self, lead_s: float) -> None:
        self.lead_s = lead_s
        self.samples: deque[tuple[float, Any]] = deque(maxlen=WINDOW)

    def add(self, t: float, pose: Any) -> Any:
        if self.samples and math.dist(pose[:2], self.samples[-1][1][:2]) > 0.03:
            self.samples.clear()  # it jumped (knocked, dropped): start again
        self.samples.append((t, np.asarray(pose, dtype=float)))
        if len(self.samples) < 4:
            return np.asarray(pose, dtype=float)
        ts = np.array([s[0] for s in self.samples])
        ps = np.array([s[1] for s in self.samples])
        ps[:, 2] = ps[0, 2] + ((ps[:, 2] - ps[0, 2] + 180.0) % 360.0 - 180.0)
        tc = ts - ts.mean()
        mean = ps.mean(axis=0)
        slope = (tc[:, None] * (ps - mean)).sum(axis=0) / max(float((tc * tc).sum()), 1e-9)
        now = mean + slope * (ts[-1] - ts.mean())
        if math.hypot(slope[0], slope[1]) > LEAD_ABOVE_M_S:
            now[:2] += slope[:2] * self.lead_s
        return now


class LiveMotion:
    """The live servo and perception of one ``SimWorld`` (its first arm)."""

    def __init__(self, world: SimWorld, perception: Perception | None = None) -> None:
        self.world = world
        self.perception = perception or Perception()
        self.rng = np.random.default_rng(self.perception.seed)
        self.vel: Any = None
        lag = round(self.perception.latency_s / STEP_S)
        self.history: deque[tuple[float, float, float]] = deque(maxlen=lag + 1)

    # ---------------------------------------------------------------------------- sensing
    def record(self) -> None:
        self.history.append(self.world.estimated_box_pose())

    def see_box(self) -> Any:
        if not self.history:
            self.record()
        x, y, yaw = self.history[0]
        p = self.perception
        if p.pos_sigma_m:
            x += self.rng.normal(0.0, p.pos_sigma_m)
            y += self.rng.normal(0.0, p.pos_sigma_m)
        if p.yaw_sigma_deg:
            yaw += self.rng.normal(0.0, p.yaw_sigma_deg)
        return np.array([x, y, yaw])

    def touching(self) -> bool:
        """Whether any robot geom touches the object now."""
        w = self.world
        for i in range(w.data.ncon):
            contact = w.data.contact[i]
            pair = {int(contact.geom1), int(contact.geom2)}
            if w._box in pair and pair & w._robot:
                return True
        return False

    def t(self) -> float:
        return self.world.clock() / 1000.0

    # ------------------------------------------------------------------------------ servo
    def _servo_step(self, target: Any, feed: Any) -> None:
        w = self.world
        cmd = w.data.ctrl[w._arm].copy()
        if self.vel is None:
            self.vel = np.zeros_like(cmd)
        error = target - cmd
        # All joints move together along the straight joint-space line to the target (the path
        # the planner checked for collisions), no faster than the arm can still stop there.
        largest = float(np.abs(error).max())
        if largest > 1e-9:
            speed = min(GAIN * largest, math.sqrt(1.6 * AMAX * largest), VMAX)
            want = feed + error / largest * speed
        else:
            want = feed.copy()
        dv = want - self.vel
        biggest = float(np.abs(dv).max())
        if biggest > AMAX * STEP_S:
            dv *= AMAX * STEP_S / biggest
        self.vel = self.vel + dv
        w.data.ctrl[w._arm] = cmd + self.vel * STEP_S

    def step(self) -> None:
        self.world._step(1)
        self.record()

    def brake(self) -> None:
        """Stop the arm as fast as the acceleration limit allows."""
        w = self.world
        while self.vel is not None and np.abs(self.vel).max() > 1e-3:
            self.vel = self.vel + np.clip(-self.vel, -AMAX * STEP_S, AMAX * STEP_S)
            w.data.ctrl[w._arm] = w.data.ctrl[w._arm] + self.vel * STEP_S
            self.step()
        self.vel = None

    def run(
        self,
        target_fn: Callable[[], Any],
        *,
        grip: float | None = None,
        grip_s: float = 0.0,
        tol: float = 0.02,
        min_s: float = 0.0,
        timeout_s: float = 6.0,
        monitor: Callable[[], None] | None = None,
        may_finish: Callable[[], bool] | None = None,
        follow: bool = False,
    ) -> None:
        """Servo toward ``target_fn()``, re-evaluated every tick, until close and settled.
        ``monitor`` runs every tick and may raise ``LiveStop``; ``follow`` adds the target's
        own motion (chasing a moving object). A timeout is ``LiveStop('unreachable')``."""
        w = self.world
        t0 = self.t()
        grip0 = float(w.data.ctrl[w._grip])
        target = np.asarray(target_fn(), dtype=float)
        feed = np.zeros_like(target)
        k = 0
        while True:
            if k and k % TICK_STEPS == 0:
                previous, target = target, np.asarray(target_fn(), dtype=float)
                if follow:
                    speed = (target - previous) / TICK_S
                    feed = np.where(np.abs(speed) < FOLLOW_MAX, speed, 0.0)
                if monitor is not None:
                    monitor()
            self._servo_step(target, feed)
            elapsed = self.t() - t0
            if grip is not None and grip_s > 0:
                a = min(1.0, elapsed / grip_s)
                w.data.ctrl[w._grip] = grip0 + (grip - grip0) * a
            self.step()
            k += 1
            if w.contact_events:
                return  # a forbidden contact ends the case; the evaluator reports it
            elapsed = self.t() - t0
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
            if elapsed > timeout_s:
                raise LiveStop("unreachable")

    # ------------------------------------------------------------------------------ skills
    def pick(self, grasp_height: float, fumble: bool) -> arm.Grasp:
        """Approach, descend and close on the object where it is now, following it; lift.
        Returns the grasp used; raises ``LiveStop``."""
        w = self.world
        estimate = _Estimate(self.perception.latency_s + LEAD_S)
        state: dict[str, Any] = {"grasp": None, "est": None, "jaw": None, "lost": 0}

        def plan() -> arm.Grasp:
            est = estimate.add(self.t(), self.see_box())
            old, grasp = state["est"], state["grasp"]
            if grasp is not None and self.touching():
                # the object moves because the hand touches it: that is not motion to chase
                estimate.samples.clear()
                return cast(arm.Grasp, grasp)
            if old is not None and grasp is not None:
                turned = abs((est[2] - old[2] + 45.0) % 90.0 - 45.0)
                if math.dist(est[:2], old[:2]) < REPLAN_M and turned < REPLAN_DEG:
                    return cast(arm.Grasp, grasp)
            w._refresh_kinematics()
            goal = w._goal()
            new = None
            if state["jaw"] is not None:
                # keep the jaw where it was: the quarter turn nearest the previous jaw yaw
                quarter = min(
                    range(4),
                    key=lambda n: abs(
                        arm.wrap(math.radians(est[2]) + n * math.pi / 2 - state["jaw"])
                    ),
                )
                new = arm.plan_grasp(
                    w.kin, est[0], est[1], est[2], grasp_height, goal, quarters=(quarter,)
                )
                if (
                    new is not None
                    and goal is not None
                    and arm.plan_place(w.kin, new, *goal) is None
                ):
                    new = None  # that jaw angle cannot place it at the goal: choose again
            if new is None:
                new = arm.plan_grasp(w.kin, est[0], est[1], est[2], grasp_height, goal)
            if new is None:
                # keep the last plan while the object is near it (a small nudge from the jaws, a
                # body settling on its legs); give up once it is really somewhere else
                if grasp is None:
                    raise LiveStop("unreachable")
                far = math.dist(est[:2], state["est"][:2]) > LOST_M
                state["lost"] = state["lost"] + 1 if far else 0
                if state["lost"] > LOST_TICKS:
                    raise LiveStop("unreachable")
                return cast(arm.Grasp, grasp)
            state.update(lost=0, grasp=new, est=est, jaw=new.jaw_yaw)
            return new

        self.vel = None
        plan()
        self.run(
            lambda: w.kin.ready_toward(plan().hover),
            grip=w.rig.grip_open,
            grip_s=0.4,
            tol=0.08,
            timeout_s=4.0,
        )
        self.run(lambda: plan().hover, tol=0.02, timeout_s=4.0, follow=True)
        if not fumble:
            for _ in range(REAPPROACHES + 1):
                start = state["est"].copy()

                def descend(start: Any = start) -> Any:
                    grasp = plan()
                    if math.dist(state["est"][:2], start[:2]) > REAPPROACH_M:
                        raise LiveStop("_reapproach")
                    return grasp.grasp

                try:
                    self.run(descend, tol=0.03, min_s=0.3, timeout_s=3.0, follow=True)
                    break
                except LiveStop as stop:
                    if stop.reason != "_reapproach":
                        raise
                    self.run(lambda: plan().hover, tol=0.03, timeout_s=3.0, follow=True)
            else:
                raise LiveStop("unreachable")
        grasp: arm.Grasp = state["grasp"]
        closing = grasp.hover if fumble else grasp.grasp
        # the jaws push the arm a little as they close on the object: only the grip must finish
        self.run(lambda: closing, grip=w.rig.grip_closed, grip_s=0.5, tol=0.5, timeout_s=2.0)
        w._hold(0.3)
        self.vel = None
        if not w._gripper_holding():
            w.data.ctrl[w._grip] = w.rig.grip_open
            self.run(lambda: grasp.hover, tol=0.05, timeout_s=2.0)
            raise LiveStop("misgrasp")

        def holding() -> None:
            if not w._gripper_holding():
                raise LiveStop("slipped")

        try:
            self.run(lambda: grasp.carry, tol=0.03, timeout_s=3.0, monitor=holding)
        except LiveStop as stop:
            if stop.reason == "slipped":
                self.brake()
                w.data.ctrl[w._grip] = w.rig.grip_open
            raise
        return grasp

    def place(self, grasp: arm.Grasp, args: dict[str, Any], first: arm.Placement) -> arm.Placement:
        """Carry to the place pose and release, following the goal if the place was asked for
        at the goal, pausing while the path is blocked. Returns the placement used; raises
        ``LiveStop`` (``slipped``, ``blocked``) with the arm stopped."""
        w = self.world
        goal = w._goal()
        follow_goal = (
            goal is not None
            and math.hypot(args["x_m"] - goal[0], args["y_m"] - goal[1]) <= GOAL_MATCH_M
        )
        state: dict[str, Any] = {"placement": first, "goal": goal, "blocked_since": None}

        def plan() -> arm.Placement:
            if not follow_goal:
                return cast(arm.Placement, state["placement"])
            now = w._goal()
            old = state["goal"]
            if now is None or (old is not None and math.dist(now[:2], old[:2]) < REPLAN_M):
                return cast(arm.Placement, state["placement"])
            w._refresh_kinematics()
            new = arm.plan_place(w.kin, grasp, now[0], now[1], now[2], now[3])
            # a re-plan mid-motion starts from here, not from the carry pose: check that path
            if new is not None and w.kin.path_clear(w.data.ctrl[w._arm].copy(), new.approach):
                state.update(placement=new, goal=now)
            return cast(arm.Placement, state["placement"])

        def carry(final: str) -> Any:
            if not w._gripper_holding():
                raise LiveStop("slipped")
            target = getattr(plan(), final)
            if w._path_blocked(w.data.ctrl[w._arm].copy(), target):
                if state["blocked_since"] is None:
                    state["blocked_since"] = self.t()
                if self.t() - state["blocked_since"] > BLOCKED_TIMEOUT_S:
                    raise LiveStop("blocked")
                return w.data.ctrl[w._arm].copy()
            state["blocked_since"] = None
            return target

        def clear() -> bool:
            return state["blocked_since"] is None

        self.vel = None
        try:
            self.run(lambda: carry("approach"), tol=0.02, timeout_s=12.0, may_finish=clear)
            self.run(lambda: carry("release"), tol=0.03, min_s=0.3, timeout_s=8.0, may_finish=clear)
        except LiveStop as stop:
            self.brake()
            if stop.reason == "slipped":
                w.data.ctrl[w._grip] = w.rig.grip_open  # let go, ready to pick it up again
            raise
        placement: arm.Placement = state["placement"]
        self.run(
            lambda: placement.release, grip=w.rig.grip_open, grip_s=0.4, tol=0.5, timeout_s=2.0
        )
        self.vel = None
        return placement
