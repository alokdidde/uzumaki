"""Choose an object by a relation ("the leftmost fruit", "the fruit next to the orange") from 3D.

The language model only turns the request into a form: what kind of thing (``word``), which one
(``which``) and, for a relation to another object, that object's name (``relative_to``). Code
then picks the object from the named, measured objects, as seen from where the robot looks
(left and right as the person facing the table with the robot would say them)."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Protocol, TypeVar

#: The relations the planner may name (``any``: no relation, the object is named directly).
RELATIONS = (
    "any",
    "leftmost",
    "rightmost",
    "nearest",
    "farthest",
    "left of",
    "right of",
    "next to",
)
#: Words that mean "any named object" rather than one kind.
ANY_KIND = ("thing", "object", "one", "item")
#: What "fruit" covers among the names the robot uses.
FRUITS = ("apple", "orange", "lemon", "peach", "pear", "plum", "banana", "mango", "lime", "kiwi")


class Placed(Protocol):
    @property
    def x_m(self) -> float: ...
    @property
    def y_m(self) -> float: ...
    @property
    def name(self) -> str: ...


T = TypeVar("T", bound=Placed)


def _axes(
    viewer_xy: tuple[float, float], things: Sequence[Placed]
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Forward (from the viewer to the objects' middle) and right, as unit vectors."""
    mx = sum(t.x_m for t in things) / len(things)
    my = sum(t.y_m for t in things) / len(things)
    fx, fy = mx - viewer_xy[0], my - viewer_xy[1]
    norm = math.hypot(fx, fy) or 1.0
    fx, fy = fx / norm, fy / norm
    return (fx, fy), (fy, -fx)


def choose(
    things: Sequence[T],
    word: str,
    which: str,
    relative_to: str,
    viewer_xy: tuple[float, float],
) -> T | None:
    """The object the form means, or ``None`` when none fits (say "not found")."""
    if not things:
        return None
    word = word.strip().lower()
    kind = [
        t
        for t in things
        if t.name and (word in ANY_KIND or t.name == word or (word == "fruit" and t.name in FRUITS))
    ]
    if relative_to:
        kind = [t for t in kind if t.name != relative_to]
    if not kind:
        return None
    forward, right = _axes(viewer_xy, things)

    in_picture = all(getattr(t, "pixel_box", None) is not None for t in things)

    def side(t: T) -> float:
        """How far right ``t`` is: as the camera picture shows it (the column of its middle),
        which is what a person looking along with the robot means; else its bearing."""
        if in_picture:
            x0, _, x1, _ = t.pixel_box  # type: ignore[attr-defined]
            return float(x0 + x1) / 2
        dx, dy = t.x_m - viewer_xy[0], t.y_m - viewer_xy[1]
        return math.atan2(dx * right[0] + dy * right[1], dx * forward[0] + dy * forward[1])

    def depth(t: T) -> float:
        return t.x_m * forward[0] + t.y_m * forward[1]

    if which in ("any", ""):
        generic = word in ANY_KIND or word == "fruit"
        return kind[0] if len(kind) == 1 or not generic else None
    if which == "leftmost":
        return min(kind, key=side)
    if which == "rightmost":
        return max(kind, key=side)
    if which == "nearest":
        return min(kind, key=depth)
    if which == "farthest":
        return max(kind, key=depth)
    anchors = [t for t in things if t.name == relative_to]
    if not anchors:
        return None
    anchor = anchors[0]
    if which == "left of":
        left = [t for t in kind if side(t) < side(anchor)]
        return max(left, key=side) if left else None
    if which == "right of":
        right_side = [t for t in kind if side(t) > side(anchor)]
        return min(right_side, key=side) if right_side else None
    if which == "next to":
        return min(kind, key=lambda t: math.hypot(t.x_m - anchor.x_m, t.y_m - anchor.y_m))
    return None
