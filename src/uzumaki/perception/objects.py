"""Objects standing on support surfaces, found from 3D points alone (no colour, no object model).

``find_objects`` takes room-frame points (z up, from any depth sensor; the robot's own body
already removed) and:

1. finds horizontal support surfaces as dense layers of point heights (a robot knows which way is
   up from its own pose or an IMU),
2. outlines each surface from above (filling the holes objects leave in it),
3. groups the points standing on a surface into objects, and
4. fits each object's footprint (a rotated rectangle, from its top face when it shows), height
   and top.

It knows nothing about the scene: not where the tables are, not the object's colour or size. A
surface must be large (``SURFACE_MIN_AREA_M2``), so the top of an object is not one. A mobile
robot knows the height of the floor it stands on and passes it as ``floor_z_m``: nothing is
looked for on the floor.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Protocol

import cv2
import numpy as np

#: Height histogram bin (m), the share of points a layer needs to count as a surface, the window
#: (m) its height and noise are measured in, and layers closer than this (m) are one surface.
LAYER_BIN_M = 0.01
LAYER_MIN_SHARE = 0.02
LAYER_WINDOW_M = 0.03
LAYER_MERGE_M = 0.04
#: A surface point lies within this many noise deviations (plus a floor in m) of its layer.
INLIER_SIGMAS = 2.5
INLIER_FLOOR_M = 0.003
#: Surface outline grid (m) and the closing that fills holes objects leave in it (cells).
SURFACE_CELL_M = 0.01
SURFACE_CLOSE_CELLS = 9
SURFACE_MIN_AREA_M2 = 0.02
#: Height map: about this many points per cell, within these cell sizes (m).
POINTS_PER_CELL = 8
CELL_RANGE_M = (0.004, 0.02)
#: A cell is raised when its median rise is this many standard errors (and at least
#: ``RAISED_MIN_M``) above the surface; objects are this tall at most.
RAISED_SIGMAS = 3.0
RAISED_MIN_M = 0.008
ABOVE_MAX_M = 0.35
#: Footprint sides are measured between these percentiles of the points along each side.
EXTENT_TRIM = 1.0
#: Objects lower than this many surface noise deviations are noise.
OBJECT_MIN_SIGMAS = 2.5
#: The fewest raised cells and points an object needs.
OBJECT_MIN_CELLS = 2
OBJECT_MIN_POINTS = 15
#: Footprint from points above this share of the object's height.
OUTLINE_SHARE = 0.5


@dataclass(frozen=True)
class Detection:
    """An object on a support surface, in the room frame."""

    x_m: float
    y_m: float
    yaw_deg: float
    #: Footprint sides (m), shorter first.
    width_m: float
    length_m: float
    height_m: float
    top_z_m: float
    support_z_m: float
    points: int
    #: Lowest point seen (m): near the surface for an object standing on it, when the view
    #: shows its sides.
    bottom_z_m: float = math.nan

    def as_dict(self) -> dict[str, Any]:
        return {
            "x_m": round(self.x_m, 4),
            "y_m": round(self.y_m, 4),
            "yaw_deg": round(self.yaw_deg, 2),
            "width_m": round(self.width_m, 4),
            "length_m": round(self.length_m, 4),
            "height_m": round(self.height_m, 4),
            "top_z_m": round(self.top_z_m, 4),
            "support_z_m": round(self.support_z_m, 4),
            "bottom_z_m": round(self.bottom_z_m, 4),
            "points": self.points,
        }


class ObjectFinder(Protocol):
    """Swappable object finder: room-frame points in, detections out."""

    def find(self, points: Any) -> list[Detection]: ...


class PointCloudFinder:
    """The geometric finder of this module (``find_objects``)."""

    def __init__(self, floor_z_m: float | None = None) -> None:
        self.floor_z_m = floor_z_m

    def find(self, points: Any) -> list[Detection]:
        return find_objects(points, self.floor_z_m)


def support_layers(points: Any) -> list[tuple[float, float]]:
    """Horizontal surfaces as (height m, height noise m): dense layers in the point heights,
    lowest first."""
    z = np.asarray(points)[:, 2]
    if len(z) == 0:
        return []
    low, high = float(z.min()), float(z.max())
    bins = max(1, int(math.ceil((high - low) / LAYER_BIN_M)))
    counts, edges = np.histogram(z, bins=bins, range=(low, low + bins * LAYER_BIN_M))
    layers: list[tuple[float, float]] = []
    threshold = LAYER_MIN_SHARE * len(z)
    for i in np.argsort(counts)[::-1]:
        if counts[i] < threshold:
            break
        centre = (edges[i] + edges[i + 1]) / 2
        if any(abs(centre - other) < LAYER_MERGE_M for other, _ in layers):
            continue
        near = z[np.abs(z - centre) < LAYER_WINDOW_M]
        height = float(np.median(near))
        sigma = float(1.4826 * np.median(np.abs(near - height)))
        if any(abs(height - other) < LAYER_MERGE_M for other, _ in layers):
            continue
        layers.append((height, max(sigma, 1e-4)))
    return sorted(layers)


def _fill_holes(mask: Any) -> Any:
    padded = np.pad(mask, 1)
    flood = padded.copy()
    seed = np.zeros((padded.shape[0] + 2, padded.shape[1] + 2), np.uint8)
    cv2.floodFill(flood, seed, (0, 0), 255)
    return mask | cv2.bitwise_not(flood)[1:-1, 1:-1]


def _cells(xy: Any, origin: Any, cell: float, shape: tuple[int, int]) -> tuple[Any, Any]:
    """Cell (column, row) of each point and whether it falls in the grid."""
    index = np.floor((xy - origin) / cell).astype(int)
    keep = (index[:, 0] >= 0) & (index[:, 1] >= 0)
    keep &= (index[:, 0] < shape[1]) & (index[:, 1] < shape[0])
    return np.clip(index, 0, [shape[1] - 1, shape[0] - 1]), keep


def _fit(points: Any, support_z: float, top: float) -> Detection:
    height = top - support_z
    bottom = float(np.percentile(points[:, 2], 3))
    outline = points[points[:, 2] > support_z + OUTLINE_SHARE * height]
    if len(outline) < 5:
        outline = points
    _, _, angle = cv2.minAreaRect(outline[:, :2].astype(np.float32))
    yaw = (angle + 45.0) % 90.0 - 45.0
    # Sides from trimmed extents along the rectangle's axes: the hull of noisy points is wider
    # than the object.
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    axes = np.array([[c, s], [-s, c]])
    local = outline[:, :2] @ axes.T
    low = np.percentile(local, EXTENT_TRIM, axis=0)
    high = np.percentile(local, 100 - EXTENT_TRIM, axis=0)
    centre = ((low + high) / 2) @ axes
    sides = high - low
    return Detection(
        x_m=float(centre[0]),
        y_m=float(centre[1]),
        yaw_deg=float(yaw),
        width_m=float(sides.min()),
        length_m=float(sides.max()),
        height_m=height,
        top_z_m=top,
        support_z_m=support_z,
        points=len(points),
        bottom_z_m=bottom,
    )


def _surface_objects(points: Any, height: float, sigma: float) -> list[Detection]:
    rise = points[:, 2] - height
    on = np.abs(rise) < INLIER_SIGMAS * sigma + INLIER_FLOOR_M
    origin = points[:, :2].min(axis=0) - 0.05
    span = points[:, :2].max(axis=0) + 0.05 - origin
    shape = (int(span[1] / SURFACE_CELL_M) + 1, int(span[0] / SURFACE_CELL_M) + 1)
    index, keep = _cells(points[on, :2], origin, SURFACE_CELL_M, shape)
    surface = np.zeros(shape, np.uint8)
    surface[index[keep, 1], index[keep, 0]] = 255
    kernel = np.ones((SURFACE_CLOSE_CELLS, SURFACE_CLOSE_CELLS), np.uint8)
    surface = _fill_holes(cv2.morphologyEx(surface, cv2.MORPH_CLOSE, kernel))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(surface)
    large = [
        label
        for label in range(1, count)
        if stats[label, cv2.CC_STAT_AREA] * SURFACE_CELL_M**2 >= SURFACE_MIN_AREA_M2
    ]
    if not large:
        return []
    area = sum(int(stats[label, cv2.CC_STAT_AREA]) for label in large) * SURFACE_CELL_M**2
    # Candidate points: over the surface's outline, not below it, not too tall.
    index, keep = _cells(points[:, :2], origin, SURFACE_CELL_M, shape)
    over = keep & np.isin(labels[index[:, 1], index[:, 0]], large)
    over &= (rise > -(INLIER_SIGMAS * sigma + INLIER_FLOOR_M)) & (rise < ABOVE_MAX_M)
    candidates = points[over]
    density = max(int(np.count_nonzero(on & over)), 1) / area
    cell = float(np.clip(math.sqrt(POINTS_PER_CELL / density), *CELL_RANGE_M))
    fine = (int(span[1] / cell) + 1, int(span[0] / cell) + 1)
    index, _ = _cells(candidates[:, :2], origin, cell, fine)
    flat = index[:, 1] * fine[1] + index[:, 0]
    order = np.argsort(flat, kind="stable")
    flat_sorted = flat[order]
    starts = np.flatnonzero(np.r_[True, flat_sorted[1:] != flat_sorted[:-1]])
    raised = np.zeros(fine, np.uint8)
    medians = np.zeros(fine, np.float32)
    lifted = candidates[:, 2] - height
    for begin, stop in zip(starts, np.r_[starts[1:], len(order)], strict=True):
        members = lifted[order[begin:stop]]
        n = len(members)
        if n < 3:
            continue
        median = float(np.median(members))
        threshold = max(RAISED_MIN_M, RAISED_SIGMAS * 1.2533 * sigma / math.sqrt(n))
        if median > threshold:
            row, col = divmod(int(flat_sorted[begin]), fine[1])
            raised[row, col] = 255
            medians[row, col] = median
    groups, group_labels = cv2.connectedComponents(raised, connectivity=8)
    member = group_labels[index[:, 1], index[:, 0]]
    detections = []
    for group in range(1, groups):
        cells = group_labels == group
        if np.count_nonzero(cells) < OBJECT_MIN_CELLS:
            continue
        top = height + float(np.percentile(medians[cells], 90))
        if top - height < OBJECT_MIN_SIGMAS * sigma:
            continue
        chosen = candidates[(member == group) & (lifted > RAISED_MIN_M)]
        if len(chosen) >= OBJECT_MIN_POINTS:
            detections.append(_fit(chosen, height, top))
    return detections


#: A layer this close (m) to the floor height is the floor.
FLOOR_BAND_M = 0.05


def find_objects(points: Any, floor_z_m: float | None = None) -> list[Detection]:
    """Objects standing on large surfaces (not the floor), most points first."""
    points = np.asarray(points, dtype=float)
    points = points[np.all(np.isfinite(points), axis=1)]
    detections: list[Detection] = []
    for height, sigma in support_layers(points):
        if floor_z_m is not None and abs(height - floor_z_m) < FLOOR_BAND_M:
            continue
        detections.extend(_surface_objects(points, height, sigma))
    return sorted(detections, key=lambda d: -d.points)
