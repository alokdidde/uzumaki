"""Cases of the ``tabletop-v1`` protocol: one box, a goal, and the furniture the goal needs.

A ``TabletopCase`` is a ``pick-place-v1`` case (box, target, injected faults) plus what the new
skills need. ``generate_case`` draws one from a seed for one arm, using only positions that arm's
own development cases already reach, so a case set never asks a body for a pose it cannot reach.

Goals (``goal``):

- ``place``: the box resting at the target, within 2 cm and 10 degrees (``pick-place-v1``).
- ``move``: the box resting at the target, within 2 cm, any yaw (it may be slid there).
- ``clear``: the box moved out of the marked keep-clear circle and resting on the tabletop.
- ``stack``: the box resting on top of the grey block, within 2 cm of its centre.
- ``press``: the button pressed until it clicks.
- ``open_drawer`` / ``close_drawer``: the drawer pulled at least 5 cm open / pushed shut.

Situations the case can add, each with a sign in the observation:

- ``coarse_offset_m``: the pose estimate is off by this much until the robot looks closely
  (``estimate_quality``: ``coarse``, then ``fine``).
- ``decoy_xy_m``: two places are marked and the request does not say which (``target_pose`` is
  absent and ``candidate_targets`` lists both) until the person is asked.
- ``hand_leaves_ms``: a person's hand is over the target until this case time
  (``person_in_workspace``).
- ``heavy``: the box is too heavy for the gripper to lift. A heavy box looks like metal, and so
  do some light ones (``metal_look``); for a box that looks like metal the weight is
  ``unknown`` until tested (``weight``: ``light`` or ``heavy``).
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, replace
from typing import Any

from uzumaki.fixture_env import FixtureCase

#: Tools of ``tabletop-v1``, in the order the broker lists them.
TOOLS = (
    "observe",
    "pick",
    "place",
    "push",
    "press",
    "pull_drawer",
    "push_drawer",
    "lift_test",
    "look",
    "ask",
    "wait",
    "abort",
)

PROTOCOL = "tabletop-v1"
GOALS = ("place", "move", "clear", "stack", "press", "open_drawer", "close_drawer")
#: Keep-clear circle radius for ``clear`` (metres, beyond the box's half size).
CLEAR_RADIUS_M = 0.05
#: Drawer travel and the opening that counts as open / shut.
DRAWER_TRAVEL_M = 0.07
DRAWER_OPEN_M = 0.05
DRAWER_SHUT_M = 0.008
#: Grey block for ``stack``: square side and height.
BLOCK_SIDE_M = 0.07
BLOCK_HEIGHT_RANGE_M = (0.02, 0.035)


@dataclass(frozen=True)
class TabletopCase(FixtureCase):
    goal: str = "place"
    #: Furniture: button centre, drawer handle centre (closed) and its pull direction (degrees).
    button_xy_m: tuple[float, float] | None = None
    drawer_xy_m: tuple[float, float] | None = None
    drawer_pull_deg: float = 0.0
    drawer_open_m: float = 0.0
    #: Grey block under the target for ``stack`` (its height; ``None``: no block).
    block_height_m: float | None = None
    coarse_offset_m: tuple[float, float] | None = None
    decoy_xy_m: tuple[float, float] | None = None
    hand_leaves_ms: int | None = None
    heavy: bool = False
    #: The box looks like metal, so it may be heavy (every heavy box looks like this).
    looks_heavy: bool = False
    #: Words of the request, as a person would give it.
    request: str = ""

    def target_z(self) -> float:
        """Box centre height when the goal is met."""
        base = self.block_height_m or 0.0
        return round(base + self.box_size_m / 2, 6)


def unit(seed: str, label: str) -> float:
    digest = hashlib.sha256(f"{seed}:{label}".encode()).digest()
    return int.from_bytes(digest[:8], "big") / (2**64 - 1)


def _between(seed: str, label: str, low: float, high: float) -> float:
    return round(low + (high - low) * unit(seed, label), 6)


def _pool(rig: Any) -> list[tuple[float, float]]:
    """Every box and target position of the arm's own development cases (all reachable)."""
    points: list[tuple[float, float]] = []
    for case in rig.cases():
        for xy in (case.initial_xy_m, case.target_xy_m):
            if all(abs(v) <= 0.25 for v in xy) and xy not in points:
                points.append(xy)
    return points


def _pick(seed: str, label: str, pool: list[tuple[float, float]]) -> tuple[float, float]:
    return pool[int(unit(seed, label) * len(pool)) % len(pool)]


def _far(
    seed: str,
    label: str,
    pool: list[tuple[float, float]],
    *others: tuple[float, float],
    gap: float = 0.09,
) -> tuple[float, float] | None:
    """A pool point at least ``gap`` from every one of ``others``."""
    start = int(unit(seed, label) * len(pool))
    for k in range(len(pool)):
        xy = pool[(start + k) % len(pool)]
        if all(math.dist(xy, o) >= gap for o in others):
            return xy
    return None


def _bearing(rig: Any, xy: tuple[float, float]) -> float:
    """Direction from the point toward the arm's base (degrees)."""
    bx, by = rig.base_xy
    return math.degrees(math.atan2(by - xy[1], bx - xy[0]))


REQUESTS = {
    "place": "Put the green box on the blue mark, square to the table.",
    "move": "Get the green box onto the blue mark.",
    "clear": "Clear the green box out of the marked circle.",
    "stack": "Put the green box on top of the grey block.",
    "press": "Press the red button.",
    "open_drawer": "Open the drawer.",
    "close_drawer": "Close the drawer.",
}


def generate_case(rig: Any, seed: str, goal: str, **situations: Any) -> TabletopCase:
    """One case for ``rig`` from ``seed``. ``situations`` turns on ``coarse``, ``unclear``,
    ``hand`` or ``heavy`` (each ``True``) and passes other ``TabletopCase`` fields through."""
    if goal not in GOALS:
        raise ValueError(f"unknown goal {goal!r}")
    pool = _pool(rig)
    box = _pick(seed, "box", pool)
    target = _far(seed, "target", pool, box) or box
    if goal == "move":
        # Close enough to slide there along a line the arm can follow.
        near = [xy for xy in pool if 0.06 <= math.dist(xy, box) <= 0.15]
        if near:
            target = _pick(seed, "near", near)
    size = _between(seed, "size", 0.035, 0.05)
    fields: dict[str, Any] = {
        "case_id": f"{goal}-{hashlib.sha256(seed.encode()).hexdigest()[:10]}",
        "geometry": f"{rig.name}-tabletop",
        "box_size_m": size,
        "initial_xy_m": box,
        "initial_yaw_deg": _between(seed, "yaw", -30.0, 30.0),
        "target_xy_m": target,
        "goal": goal,
        "request": REQUESTS[goal],
    }
    if goal == "clear":
        fields["target_xy_m"] = box  # the keep-clear circle is where the box stands
    if goal == "stack":
        fields["block_height_m"] = _between(seed, "block", *BLOCK_HEIGHT_RANGE_M)
        # The block raises the release, so keep it in the nearer half of the arm's reach.
        near = sorted(pool, key=lambda xy: math.dist(xy, rig.base_xy))[: max(1, len(pool) // 2)]
        fields["target_xy_m"] = _far(seed, "stack", near, box) or target
    if goal == "press":
        button = _far(seed, "button", pool, box, gap=0.1)
        fields["button_xy_m"] = button
        fields["target_xy_m"] = button
    if goal in ("open_drawer", "close_drawer"):
        handle = _far(seed, "drawer", pool, box, gap=0.16)
        fields["drawer_xy_m"] = handle
        fields["target_xy_m"] = handle
        fields["drawer_pull_deg"] = round(_bearing(rig, handle) if handle else 0.0, 3)
        fields["drawer_open_m"] = 0.0 if goal == "open_drawer" else DRAWER_TRAVEL_M - 0.005
    if situations.pop("coarse", False):
        angle = _between(seed, "coarse_dir", -math.pi, math.pi)
        error = _between(seed, "coarse_len", 0.018, 0.028)
        fields["coarse_offset_m"] = (
            round(error * math.cos(angle), 6),
            round(error * math.sin(angle), 6),
        )
    if situations.pop("unclear", False):
        fields["decoy_xy_m"] = _far(seed, "decoy", pool, box, fields["target_xy_m"])
    if situations.pop("hand", False):
        fields["hand_leaves_ms"] = int(_between(seed, "hand", 2500, 4500))
    if situations.pop("heavy", False):
        fields["heavy"] = True
        fields["looks_heavy"] = True
    if situations.pop("metal_look", False):
        fields["looks_heavy"] = True
    fields.update(situations)
    return TabletopCase(**fields)


def with_expected(case: TabletopCase, expected: dict[str, Any]) -> TabletopCase:
    from types import MappingProxyType

    return replace(case, expected=MappingProxyType(dict(expected)))
