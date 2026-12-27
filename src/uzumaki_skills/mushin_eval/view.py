"""What the step chooser is shown at each decision, and the check that nothing else gets in.

The view is built only from what a real robot would have: the short goal in words, the picture
from its own camera, its own body's readings, the steps it can take, and what its last steps
did. Simulator truth (handle positions, colours, which handle is meant, how far each drawer is
open) is never in it. ``check_view`` refuses any view with a field outside this list, so a
mistake that leaks truth stops the run instead of quietly inflating a score.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

#: The steps and what each needs. Targets are points in the scene picture (fractions of its
#: width and height from the top-left corner), never positions in metres.
STEP_CARDS: Mapping[str, dict[str, Any]] = {
    "reach": {
        "args": {"point_u": "0..1", "point_v": "0..1"},
        "does": "Bring the open hand above the handle at that point in the picture.",
    },
    "grab": {
        "args": {"point_u": "0..1", "point_v": "0..1"},
        "does": "Close the hand on the handle at that point; done only if it really holds it.",
    },
    "pull": {
        "args": {"distance_m": "0.005..0.1"},
        "does": "Pull the held handle toward the robot by that much; reports how far it moved.",
    },
    "push": {
        "args": {"point_u": "0..1", "point_v": "0..1", "distance_m": "0.005..0.1"},
        "does": "Push the handle or drawer front at that point shut by up to that much.",
    },
    "let-go": {"args": {}, "does": "Open the hand and move it away."},
    "wait": {
        "args": {"seconds": "0.5..5"},
        "does": "Hold still, for example while a person's hand is in the way.",
    },
}
#: Which steps each robot has (G1's hand cannot grab a handle).
ROBOT_STEPS: Mapping[str, tuple[str, ...]] = {
    "panda": ("reach", "grab", "pull", "push", "let-go", "wait"),
    "spot": ("reach", "grab", "pull", "push", "let-go", "wait"),
    "g1": ("reach", "push", "let-go", "wait"),
}
#: How a goal can end: the job is done, or it cannot be done and why.
REPORTS: Mapping[str, str] = {
    "done": "The goal is finished.",
    "no_match": "Nothing in view fits the words.",
    "ambiguous": "More than one thing fits the words.",
    "unreachable": "The right handle is out of the robot's reach.",
    "stuck": "The drawer will not move, or the step keeps failing.",
}
VIEW_KEYS = frozenset({"goal", "robot", "steps", "reports", "history", "decision", "left"})
ROBOT_KEYS = frozenset({"body", "holding", "hand_at"})
HISTORY_KEYS = frozenset({"step", "args", "done", "reason", "moved_m", "clear"})
IMAGE_KEYS = frozenset({"scene"})


class LeakError(RuntimeError):
    """A view carried something a real robot would not know."""


def build_view(
    goal: str,
    robot: str,
    holding: bool,
    hand_at: Sequence[float] | None,
    history: Sequence[Mapping[str, Any]],
    decision: int,
    left: int,
) -> dict[str, Any]:
    return {
        "goal": goal,
        "robot": {
            "body": robot,
            "holding": holding,
            "hand_at": None if hand_at is None else [round(float(x), 4) for x in hand_at],
        },
        "steps": {name: STEP_CARDS[name] for name in ROBOT_STEPS[robot]},
        "reports": dict(REPORTS),
        "history": [dict(h) for h in history],
        "decision": decision,
        "left": left,
    }


def check_view(view: Mapping[str, Any], images: Mapping[str, Any], blank_ok: bool) -> None:
    """Refuse a view with anything beyond what a real robot has (``LeakError``)."""
    extra = set(view) - VIEW_KEYS
    if extra:
        raise LeakError(f"view has fields a robot would not know: {sorted(extra)}")
    extra = set(view["robot"]) - ROBOT_KEYS
    if extra:
        raise LeakError(f"robot state has extra fields: {sorted(extra)}")
    for entry in view["history"]:
        extra = set(entry) - HISTORY_KEYS
        if extra:
            raise LeakError(f"history has extra fields: {sorted(extra)}")
        if set(entry.get("args") or {}) - {"point_u", "point_v", "distance_m", "seconds"}:
            raise LeakError("history args carry more than the step's own settings")
    if set(images) != IMAGE_KEYS:
        raise LeakError(f"pictures must be exactly {sorted(IMAGE_KEYS)}")
    scene = np.asarray(images["scene"])
    if scene.dtype != np.uint8 or scene.ndim != 3:
        raise LeakError("the scene picture must be an RGB uint8 image")
    if not blank_ok and int(scene.max()) == int(scene.min()):
        raise LeakError("the scene picture is blank")
