"""Reading a drawer request ("the top drawer on the left", "the smaller blue handle") as
constraints, and matching them against handles described by colour, size, level and side.

Used by the rules' camera finder (on what it sees) and by the suite (on simulator truth, to
build look-alike twins). Words are matched as whole words.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

#: Colour names an ordinary finder knows (trained and new looks alike).
COLOUR_WORDS = ("blue", "red", "yellow", "grey", "green", "orange", "purple")


@dataclass(frozen=True)
class Constraints:
    colour: str | None = None
    size: str | None = None  # larger / smaller
    level: str | None = None  # top / bottom
    side: str | None = None  # left / right

    def kinds(self) -> tuple[str, ...]:
        """Which kinds of words the request uses, for the report (colour, size, level, side)."""
        return tuple(k for k in ("colour", "size", "level", "side") if getattr(self, k))


def parse_request(text: str) -> Constraints:
    words = set(re.findall(r"[a-z]+", text.lower()))
    colour = next((c for c in COLOUR_WORDS if c in words), None)
    size = "larger" if "larger" in words else "smaller" if "smaller" in words else None
    level = "top" if "top" in words else "bottom" if "bottom" in words else None
    side = "left" if "left" in words else "right" if "right" in words else None
    return Constraints(colour, size, level, side)


def matching(constraints: Constraints, handles: Sequence[Mapping[str, Any]]) -> list[int]:
    """Indices of the handles that fit. Each handle has ``colour``, ``size`` (``larger``,
    ``smaller`` or ``None``), ``level`` (``top``, ``bottom`` or ``None``) and ``side``."""
    out = []
    for k, h in enumerate(handles):
        if constraints.colour and h.get("colour") != constraints.colour:
            continue
        if constraints.size and h.get("size") != constraints.size:
            continue
        if constraints.level and h.get("level") != constraints.level:
            continue
        if constraints.side and h.get("side") != constraints.side:
            continue
        out.append(k)
    return out


def size_labels(lengths: Sequence[float], tolerance: float = 0.0) -> list[str | None]:
    """``larger`` for the longest, ``smaller`` for the shortest, ``None`` between (and for all
    when they are all alike). ``tolerance`` is a fraction of the longest, for measured sizes."""
    if not lengths:
        return []
    top, low = max(lengths), min(lengths)
    if top - low <= tolerance * top:
        return [None] * len(lengths)
    out: list[str | None] = []
    for length in lengths:
        if length >= top - tolerance * top:
            out.append("larger")
        elif length <= low + tolerance * top:
            out.append("smaller")
        else:
            out.append(None)
    return out
