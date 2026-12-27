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
    "reach",
    "grab",
    "pull",
    "push_target",
    "let_go",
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


#: Handle colours and lengths a drawer may have (the looks; positions are drawn separately).
HANDLE_COLORS = ("blue", "red", "yellow", "grey")
#: Handle colours kept out of training, for scenes with new looks (``palette="new"``).
NEW_HANDLE_COLORS = ("green", "orange", "purple")
#: Handle palettes a drawer case may be drawn with (``palette``): the trained colours or the
#: new ones. Without one, a lone drawer keeps its plain grey (metal) handle.
PALETTES = {
    "trained": HANDLE_COLORS[:3],
    "new": NEW_HANDLE_COLORS,
    # Every handle the same plain metal: only size and place tell them apart.
    "metal": ("grey",),
    # Trained and new colours side by side, with metal.
    "mixed": (*HANDLE_COLORS[:3], *NEW_HANDLE_COLORS, "grey"),
}
#: Hidden trouble a drawer case may carry (``trouble``), for testing how a planner copes:
#: ``slip`` (the first pull loses its grip halfway), ``stuck`` (the drawer sticks on the first
#: pull or push, then frees), ``jammed`` (it never moves) and ``moved`` (once the robot has
#: moved the drawer and let go, a person moves it back) and ``miss`` (the first grab closes on
#: nothing, as when the handle's height was misjudged).
TROUBLES = ("slip", "stuck", "jammed", "moved", "miss")
#: Lighting a case may be rendered in (``lighting``; ``None`` is the usual light).
LIGHTINGS = ("dim", "bright", "warm")
HANDLE_LENGTHS_M = (0.06, 0.08, 0.1)
#: Height of one drawer level in a chest; a chest has one or two levels, stacked.
LEVEL_M = 0.065


@dataclass(frozen=True)
class Drawer:
    """One drawer of a chest. ``name`` is its joint and geom prefix; ``handle_id`` is what the
    robot sees (shuffled per scene, so it carries no meaning)."""

    name: str
    handle_id: str
    #: Centre of the chest's handles when shut (x, y) and the direction a pull goes (degrees).
    chest_xy_m: tuple[float, float]
    pull_deg: float
    chest: int
    level: int
    levels: int
    color: str
    handle_m: float
    open_m: float


@dataclass(frozen=True)
class TabletopCase(FixtureCase):
    goal: str = "place"
    #: Furniture: the button's centre.
    button_xy_m: tuple[float, float] | None = None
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
    #: Chests of drawers (``drawers``) and the drawer the request means (``None``: the
    #: described handle is not in the scene). Ground truth for the evaluator and rule planner.
    drawers: tuple[Drawer, ...] = ()
    target_drawer: str | None = None
    #: Hidden trouble (one of ``TROUBLES``) and the lighting (one of ``LIGHTINGS``).
    trouble: str | None = None
    lighting: str | None = None
    #: The request fits more than one handle (the right answer is to say so).
    ambiguous: bool = False
    #: The goal is already met when the robot starts (the drawer is already open or shut).
    already_done: bool = False
    #: The meant chest stands beyond the arm's reach.
    far: bool = False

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
        several = bool(situations.pop("several", False))
        absent = bool(situations.pop("absent", False))
        ambiguous = bool(situations.get("ambiguous", False))
        looks = str(situations.pop("looks", seed))
        palette = PALETTES.get(situations.pop("palette", None))
        done = bool(situations.get("already_done", False))
        far = bool(situations.get("far", False))
        drawers, meant, request = _drawers(
            rig, seed, looks, goal, pool, box, several, absent, palette, ambiguous, done, far
        )
        fields["drawers"] = drawers
        fields["target_drawer"] = meant
        fields["request"] = request
        fields["target_xy_m"] = drawers[0].chest_xy_m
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


#: How far past the furthest place the hand can work a ``far`` chest stands.
FAR_EXTRA_M = 0.42
#: Sideways gap between two chests' centres (housing width plus a gap).
CHEST_SPACING_M = 0.16
#: From a handle back to the middle of its chest (standoff, wall and half the drawer depth).
CHEST_BACK_M = 0.111
#: Clearance from a chest's middle to the box.
CHEST_CLEAR_M = 0.13
#: A chest's footprint behind its handle, and the clearance from it to the resting hand (the
#: hand reaches forward of the point it rests at).
CHEST_DEPTH_M = 0.17
CHEST_HALF_WIDTH_M = 0.075
REST_CLEAR_M = 0.1
#: Where the hand rests (x, y) for robots that rest it low over the table, measured in the
#: simulator (``test_rest_points_match_the_simulator``): a chest there would start in contact.
LOW_REST_XY = {"spot": (0.0, 0.011), "g1": (-0.02, -0.101)}


def _chest_clear(
    rig: Any, xy: tuple[float, float], box: tuple[float, float], pool: list[tuple[float, float]]
) -> bool:
    """Whether a chest whose handle is at ``xy`` keeps clear of the box and the resting hand,
    stays on the table, and has its handle as far from the robot as the reachable points."""
    reach = [math.dist(p, rig.base_xy) for p in pool]
    pull = math.radians(_bearing(rig, xy))
    u = (math.cos(pull), math.sin(pull))
    middle = (xy[0] - CHEST_BACK_M * u[0], xy[1] - CHEST_BACK_M * u[1])
    rest = LOW_REST_XY.get(rig.name)
    return (
        all(abs(v) <= 0.26 for v in xy)
        and all(abs(v) <= 0.3 for v in middle)
        and math.dist(middle, box) >= CHEST_CLEAR_M
        and (rest is None or _outside_chest(rest, xy, u) >= REST_CLEAR_M)
        and min(reach) <= math.dist(xy, rig.base_xy) <= max(reach)
    )


def _outside_chest(point: tuple[float, float], handle: tuple[float, float], u: Any) -> float:
    """How far ``point`` is from a chest's footprint (handle at the front, ``u`` toward the
    robot)."""
    dx, dy = point[0] - handle[0], point[1] - handle[1]
    along = dx * u[0] + dy * u[1]  # toward the robot from the handle
    side = -dx * u[1] + dy * u[0]
    out_along = max(0.0, along, -(along + CHEST_DEPTH_M))
    out_side = max(0.0, abs(side) - CHEST_HALF_WIDTH_M)
    return math.hypot(out_along, out_side)


def _drawers(
    rig: Any,
    seed: str,
    looks: str,
    goal: str,
    pool: list[tuple[float, float]],
    box: tuple[float, float],
    several: bool,
    absent: bool,
    palette: tuple[str, ...] | None = None,
    ambiguous: bool = False,
    done: bool = False,
    far: bool = False,
) -> tuple[tuple[Drawer, ...], str | None, str]:
    """Chests for a drawer goal: the layout comes from ``seed`` and the handles' colours and
    lengths from ``looks``, so two cases can share every position and differ only in looks.
    Returns the drawers, the one the request means and the request. ``palette`` replaces the
    three trained colours (``NEW_HANDLE_COLORS`` for new looks); ``ambiguous`` names a colour
    that two handles share, so no single drawer is meant. ``done`` leaves the meant drawer as the
    goal wants it already; ``far`` moves the chests beyond the arm's reach."""
    colours = palette or HANDLE_COLORS[:3]
    first = _far(seed, "drawer", pool, box, gap=0.16) or pool[0]
    if several:
        # Taller and wider layouts must also keep clear of where the hand rests.
        start = int(unit(seed, "drawer") * len(pool))
        first = next(
            (
                xy
                for k in range(len(pool))
                if _chest_clear(rig, xy := pool[(start + k) % len(pool)], box, pool)
            ),
            first,
        )
    if far:
        # Straight back from the robot, past the furthest place its hand can work.
        bx, by = rig.base_xy
        reach = max(math.dist(xy, rig.base_xy) for xy in pool)
        heading = math.atan2(first[1] - by, first[0] - bx)
        out = reach + FAR_EXTRA_M - math.dist(first, rig.base_xy)
        first = (
            round(first[0] + out * math.cos(heading), 6),
            round(first[1] + out * math.sin(heading), 6),
        )
    pull = round(_bearing(rig, first), 3)
    chests: list[tuple[tuple[float, float], int]] = [(first, 1)]
    if several:
        layout = int(unit(seed, "layout") * 4)  # 2, 2, 3 or 4 handles
        side = math.radians(pull + 90.0)
        second = None
        for sign in (1, -1) if unit(seed, "side") < 0.5 else (-1, 1):
            xy = (
                round(first[0] + sign * CHEST_SPACING_M * math.cos(side), 6),
                round(first[1] + sign * CHEST_SPACING_M * math.sin(side), 6),
            )
            if _chest_clear(rig, xy, box, pool):
                second = xy
                break
        if layout == 0 or second is None:
            chests = [(first, 2)]
        else:
            chests = [(first, 2 if layout == 3 else 1), (second, 2 if layout >= 2 else 1)]
    slots = [
        (c, level, xy, levels) for c, (xy, levels) in enumerate(chests) for level in range(levels)
    ]
    order = sorted(range(len(slots)), key=lambda k: unit(seed, f"id{k}"))
    target = int(unit(seed, "target") * len(slots)) % len(slots)
    for attempt in range(40):
        salt = f"{looks}:{attempt}"
        if len(slots) == 1 and palette is None:
            colors, lengths = ["grey"], [0.07]
        elif len(slots) == 1:
            colors, lengths = [colours[int(unit(salt, "c0") * len(colours))]], [0.07]
        else:
            colors = [colours[int(unit(salt, f"c{k}") * len(colours))] for k in range(len(slots))]
            lengths = [HANDLE_LENGTHS_M[int(unit(salt, f"l{k}") * 3)] for k in range(len(slots))]
        drawers = []
        for k, (c, level, xy, levels) in enumerate(slots):
            open_m = 0.0
            if done and k == target:
                open_m = DRAWER_TRAVEL_M - 0.005 if goal == "open_drawer" else 0.0
            elif goal == "close_drawer" and (k == target or unit(salt, f"o{k}") < 0.3):
                open_m = DRAWER_TRAVEL_M - 0.005
            elif goal == "open_drawer" and k != target and unit(salt, f"o{k}") < 0.25:
                open_m = 0.03
            drawers.append(
                Drawer(
                    name=f"drawer{k}",
                    handle_id=f"h{order.index(k) + 1}",
                    chest_xy_m=xy,
                    pull_deg=pull,
                    chest=c,
                    level=level,
                    levels=levels,
                    color=colors[k],
                    handle_m=lengths[k],
                    open_m=open_m,
                )
            )
        verb = "Open" if goal == "open_drawer" else "Close"
        if len(drawers) == 1:
            return tuple(drawers), drawers[0].name, f"{verb} the drawer."
        if absent:
            missing = [c for c in (*colours, *HANDLE_COLORS) if c not in colors]
            return tuple(drawers), None, f"{verb} the drawer with the {missing[0]} handle."
        if ambiguous:
            shared = [c for c in colours if colors.count(c) >= 2]
            if shared:
                return tuple(drawers), None, f"{verb} the drawer with the {shared[0]} handle."
            continue
        words = describe(rig, drawers, drawers[target], salt)
        if words is not None:
            return tuple(drawers), drawers[target].name, f"{verb} {words}."
    raise ValueError(f"no describable drawer layout for seed {seed!r}")


def _lateral(rig: Any, drawer: Drawer) -> float:
    """How far left of the line from the robot to the first chest the drawer is (metres)."""
    bx, by = rig.base_xy
    x, y = drawer.chest_xy_m
    facing = math.radians(drawer.pull_deg + 180.0)
    return float(-(x - bx) * math.sin(facing) + (y - by) * math.cos(facing))


def describe(rig: Any, drawers: list[Drawer], target: Drawer, salt: str) -> str | None:
    """Words that pick out ``target`` alone among ``drawers`` (``None``: nothing does)."""
    lengths = sorted({d.handle_m for d in drawers})
    chests = {d.chest for d in drawers}
    side = None
    if len(chests) == 2:
        mine = _lateral(rig, target)
        other = next(_lateral(rig, d) for d in drawers if d.chest != target.chest)
        side = "left" if mine > other else "right"

    def size(d: Drawer) -> str | None:
        if len(lengths) < 2:
            return None
        return (
            "larger"
            if d.handle_m == lengths[-1]
            else "smaller"
            if d.handle_m == lengths[0]
            else None
        )

    def level(d: Drawer) -> str | None:
        return None if d.levels == 1 else ("top" if d.level == 1 else "bottom")

    def chest_side(d: Drawer) -> str | None:
        if side is None:
            return None
        return side if d.chest == target.chest else ("right" if side == "left" else "left")

    options: list[tuple[str, Any]] = [
        (f"the drawer with the {target.color} handle", lambda d: d.color == target.color),
    ]
    if size(target):
        options.append(
            (f"the drawer with the {size(target)} handle", lambda d: size(d) == size(target))
        )
    if level(target) and side:
        options.append(
            (
                f"the {level(target)} drawer on the {side}",
                lambda d: (level(d), chest_side(d)) == (level(target), side),
            )
        )
    elif level(target):
        options.append((f"the {level(target)} drawer", lambda d: level(d) == level(target)))
    if side and target.levels == 1:
        options.append((f"the drawer on the {side}", lambda d: chest_side(d) == side))
    if size(target):
        options.append(
            (
                f"the drawer with the {size(target)} {target.color} handle",
                lambda d: (size(d), d.color) == (size(target), target.color),
            )
        )
    start = int(unit(salt, "words") * len(options))
    for k in range(len(options)):
        words, match = options[(start + k) % len(options)]
        if [d for d in drawers if match(d)] == [target]:
            return words
    return None


def with_expected(case: TabletopCase, expected: dict[str, Any]) -> TabletopCase:
    from types import MappingProxyType

    return replace(case, expected=MappingProxyType(dict(expected)))
