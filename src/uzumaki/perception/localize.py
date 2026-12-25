"""Where a mobile robot is, from what its depth camera sees of the room's level surfaces.

The robot keeps a top-down map of what it has seen, in its own map frame: which cells are a table
top (or any raised level surface) and which are floor. A new look is classified the same way and
lined up with the map by correlative scan matching: every small shift and turn of the look within
a search window is scored by how many of its cells land on the same kind of cell in the map
(top on top, floor on floor) minus those that land on the other kind. Cells the map has not seen
score nothing, so a view cut off by the image's edge or by the arm adds no false evidence; table
edges, where top meets floor, are what pins the pose down.

Robot-agnostic: room-frame points (z up) in, a 2D correction (shift and turn about a pivot) out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

#: Map cell (m).
CELL_M = 0.01
#: A point is on a level if within this of its height (m).
LEVEL_BAND_M = 0.015
#: Floor this near a surface's outline counts as under it (m): its edge hides the floor's edge.
UNDER_MARGIN_M = 0.02
#: Search window and steps: coarse, then fine around the best coarse pose.
SEARCH_M = 0.06
SEARCH_DEG = 3.0
COARSE_STEP_M = 0.005
COARSE_STEP_DEG = 0.5
FINE_STEP_M = 0.001
FINE_STEP_DEG = 0.1
#: Points used per match (a random sample, fixed seed).
SAMPLE = 4000
#: Fewest points near a mapped edge for a match to be tried.
MIN_POINTS = 200
#: Only points this near a mapped top/floor edge are matched: inside a table or out on open
#: floor a point scores the same at every nearby pose, so it adds noise and no information.
EDGE_BAND_M = SEARCH_M + 0.03
#: Poses scoring within this of the best are equally good: their spread is the match's
#: uncertainty along each axis.
TIE_SCORE = 0.01


@dataclass(frozen=True)
class Correction:
    """Turn ``yaw_deg`` about ``pivot`` then shift by (``x_m``, ``y_m``): moves the look onto the
    map. ``score`` is the best match's, ``baseline`` the uncorrected one's (both per point), and
    ``edge_cells`` how many of the look's cells border the other kind (what constrains it)."""

    x_m: float
    y_m: float
    yaw_deg: float
    pivot: tuple[float, float]
    score: float
    baseline: float
    points: int
    #: Standard deviations of the poses as good as the best (m, m, degrees).
    sd_x_m: float = 0.0
    sd_y_m: float = 0.0
    sd_yaw_deg: float = 0.0


class LevelMap:
    """Top-down map of level surfaces (+1 per sighting) and floor (-1 per sighting) cells, in a
    fixed square around the origin."""

    def __init__(self, half_size_m: float = 4.0) -> None:
        self.half = half_size_m
        self.size = int(2 * half_size_m / CELL_M)
        self.evidence = np.zeros((self.size, self.size), np.float32)

    @property
    def empty(self) -> bool:
        return not np.any(self.evidence)

    def _index(self, xy: Any) -> tuple[Any, Any]:
        cells = np.floor((np.asarray(xy) + self.half) / CELL_M).astype(np.int64)
        inside = np.all((cells >= 0) & (cells < self.size), axis=1)
        return cells, inside

    def add(self, top: Any, floor: Any) -> None:
        """Add a look's classified points (room frame, already corrected). Each cell counts once
        per look."""
        for points, sign in ((top, 1.0), (floor, -1.0)):
            if len(points) == 0:
                continue
            cells, inside = self._index(points[:, :2])
            unique = np.unique(cells[inside], axis=0)
            np.add.at(self.evidence, (unique[:, 1], unique[:, 0]), sign)

    def _score(self, xy: Any, signs: Any) -> float:
        cells, inside = self._index(xy)
        values = np.zeros(len(xy), np.float32)
        values[inside] = np.sign(self.evidence[cells[inside, 1], cells[inside, 0]])
        return float(np.mean(values * signs))

    def _edges(self) -> Any:
        """Cells within ``EDGE_BAND_M`` of a place where mapped top meets mapped floor."""
        top = (self.evidence > 0).astype(np.uint8)
        floor = (self.evidence < 0).astype(np.uint8)
        # Top and floor meet across the gap left by floor counted as under the surface.
        reach = 2 * int(math.ceil((UNDER_MARGIN_M + CELL_M) / CELL_M)) + 1
        touch = np.ones((reach, reach), np.uint8)
        edge: Any = np.logical_and(cv2.dilate(top, touch), cv2.dilate(floor, touch)).astype(
            np.uint8
        )
        radius = int(math.ceil(EDGE_BAND_M / CELL_M))
        band = cv2.dilate(edge, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2))
        return band.astype(bool)

    def match(self, top: Any, floor: Any, pivot: tuple[float, float]) -> Correction | None:
        """Best shift and turn (about ``pivot``) of a look's top and floor points onto the map,
        with how well each axis is pinned down."""
        if self.empty:
            return None
        xy = np.vstack([np.asarray(top)[:, :2], np.asarray(floor)[:, :2]])
        signs = np.concatenate([np.ones(len(top)), -np.ones(len(floor))]).astype(np.float32)
        cells, inside = self._index(xy)
        near = np.zeros(len(xy), bool)
        near[inside] = self._edges()[cells[inside, 1], cells[inside, 0]]
        xy, signs = xy[near], signs[near]
        if len(xy) < MIN_POINTS:
            return None
        if len(xy) > SAMPLE:
            keep = np.random.default_rng(0).choice(len(xy), SAMPLE, replace=False)
            xy, signs = xy[keep], signs[keep]
        centre = np.asarray(pivot, dtype=float)
        local = xy - centre

        def scores(shifts: Any, turns: Any, around: tuple[float, float, float]) -> Any:
            rows = []
            for turn in turns:
                angle = math.radians(around[2] + turn)
                c, s = math.cos(angle), math.sin(angle)
                turned = local @ np.array([[c, s], [-s, c]]) + centre
                for dx in shifts:
                    for dy in shifts:
                        offset = (around[0] + dx, around[1] + dy)
                        rows.append(
                            (
                                self._score(turned + offset, signs),
                                offset[0],
                                offset[1],
                                around[2] + turn,
                            )
                        )
            return np.array(rows)

        def pick(rows: Any) -> Any:
            # Among equal scores, the smallest correction.
            size = np.abs(rows[:, 1]) + np.abs(rows[:, 2]) + 0.01 * np.abs(rows[:, 3])
            return rows[np.lexsort((size, -rows[:, 0]))[0]]

        coarse_rows = scores(
            np.arange(-SEARCH_M, SEARCH_M + 1e-9, COARSE_STEP_M),
            np.arange(-SEARCH_DEG, SEARCH_DEG + 1e-9, COARSE_STEP_DEG),
            (0.0, 0.0, 0.0),
        )
        coarse = pick(coarse_rows)
        fine = pick(
            scores(
                np.arange(-COARSE_STEP_M, COARSE_STEP_M + 1e-9, FINE_STEP_M),
                np.arange(-COARSE_STEP_DEG, COARSE_STEP_DEG + 1e-9, FINE_STEP_DEG),
                (float(coarse[1]), float(coarse[2]), float(coarse[3])),
            )
        )
        ties = coarse_rows[coarse_rows[:, 0] >= coarse[0] - TIE_SCORE]
        spread = np.sqrt(np.mean((ties[:, 1:] - coarse[1:]) ** 2, axis=0))
        quantum = np.array([COARSE_STEP_M, COARSE_STEP_M, COARSE_STEP_DEG]) / math.sqrt(12)
        sd = np.maximum(spread, quantum)
        baseline = scores(np.array([0.0]), np.array([0.0]), (0.0, 0.0, 0.0))[0, 0]
        return Correction(
            x_m=float(fine[1]),
            y_m=float(fine[2]),
            yaw_deg=float(fine[3]),
            pivot=(float(centre[0]), float(centre[1])),
            score=float(fine[0]),
            baseline=float(baseline),
            points=len(xy),
            sd_x_m=float(sd[0]),
            sd_y_m=float(sd[1]),
            sd_yaw_deg=float(sd[2]),
        )


def classify(
    points: Any, levels: list[float], floor_z_m: float, footprints: Any = ()
) -> tuple[Any, Any]:
    """Split room-frame points into those on a raised level (any of ``levels``) and those on the
    floor. Floor seen under a surface (between its legs) is left out: from above, that place is
    the surface. ``footprints`` are objects with ``contains(x, y, margin_m)`` (``Surface``)."""
    points = np.asarray(points)
    z = points[:, 2]
    top = np.zeros(len(points), bool)
    for level in levels:
        top |= np.abs(z - level) < LEVEL_BAND_M
    floor = (np.abs(z - floor_z_m) < LEVEL_BAND_M) & ~top
    if len(footprints):
        under = np.zeros(len(points), bool)
        candidates = np.flatnonzero(floor)
        for surface in footprints:
            c = math.cos(math.radians(surface.yaw_deg))
            s = math.sin(math.radians(surface.yaw_deg))
            dx = points[candidates, 0] - surface.x_m
            dy = points[candidates, 1] - surface.y_m
            u, v = c * dx + s * dy, -s * dx + c * dy
            under[candidates] |= (np.abs(u) <= surface.width_m / 2 + UNDER_MARGIN_M) & (
                np.abs(v) <= surface.length_m / 2 + UNDER_MARGIN_M
            )
        floor &= ~under
    return points[top], points[floor]
