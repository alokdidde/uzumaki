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
from dataclasses import dataclass, replace
from typing import Any, Protocol

import cv2
import numpy as np

from uzumaki.perception.geometry import CameraPose, Intrinsics, project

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
#: Points a surface cell needs, and the shortest side (m) a reported surface (a table) has.
SURFACE_CELL_MIN_POINTS = 3
SURFACE_MIN_SIDE_M = 0.2
#: Height map: about this many points per cell, within these cell sizes (m).
POINTS_PER_CELL = 8
CELL_RANGE_M = (0.004, 0.02)
#: A cell is raised when its median rise is this many standard errors (and at least
#: ``RAISED_MIN_M``) above the surface; objects are this tall at most.
RAISED_SIGMAS = 3.0
RAISED_MIN_M = 0.008
ABOVE_MAX_M = 0.35
#: Marks: chromaticity distance from the surface's colour, the darkest grey level (0-255) a mark
#: pixel may have, the grid they are grouped on (m), the fewest points, and side limits (m).
MARK_CHROMA = 0.06
MARK_MIN_BRIGHTNESS = 25.0
MARK_CELL_M = 0.005
MARK_MIN_POINTS = 30
#: Longest side over shortest side for a mark; longer is an edge strip.
MARK_MAX_ASPECT = 3.0
#: Percent of a surface's points trimmed from each end when measuring its sides.
SURFACE_EXTENT_TRIM = 0.3
#: A mark's centre lies this far inside its surface's outline.
MARK_EDGE_MARGIN_M = 0.04
MARK_MIN_SIDE_M = 0.015
MARK_MAX_SIDE_M = 0.3
#: A mark this close (m) to an object's footprint is that object's base.
MARK_OBJECT_GAP_M = 0.02
#: An object whose lowest seen point is this far above the surface is held, not standing (m).
MARK_HOVER_M = 0.03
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


@dataclass(frozen=True)
class Surface:
    """A large horizontal surface (a table top), in the room frame: its height, height noise
    and outline as a rotated rectangle."""

    height_m: float
    noise_m: float
    x_m: float
    y_m: float
    yaw_deg: float
    width_m: float
    length_m: float
    area_m2: float

    def corners(self) -> Any:
        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        half = (self.width_m / 2, self.length_m / 2)
        return np.array(
            [
                (self.x_m + c * sx * half[0] - s * sy * half[1],
                 self.y_m + s * sx * half[0] + c * sy * half[1])
                for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))
            ]
        )  # fmt: skip

    def bounds(self) -> tuple[float, float, float, float]:
        """Axis-aligned x min, x max, y min, y max (m)."""
        corners = self.corners()
        return (
            float(corners[:, 0].min()),
            float(corners[:, 0].max()),
            float(corners[:, 1].min()),
            float(corners[:, 1].max()),
        )

    def contains(self, x: float, y: float, margin_m: float = 0.0) -> bool:
        c, s = math.cos(math.radians(self.yaw_deg)), math.sin(math.radians(self.yaw_deg))
        dx, dy = x - self.x_m, y - self.y_m
        u, v = c * dx + s * dy, -s * dx + c * dy
        return abs(u) <= self.width_m / 2 + margin_m and abs(v) <= self.length_m / 2 + margin_m

    def as_dict(self) -> dict[str, Any]:
        return {
            "height_m": round(self.height_m, 4),
            "x_m": round(self.x_m, 4),
            "y_m": round(self.y_m, 4),
            "yaw_deg": round(self.yaw_deg, 2),
            "width_m": round(self.width_m, 4),
            "length_m": round(self.length_m, 4),
        }


@dataclass(frozen=True)
class Scene:
    """What one look found: surfaces, the objects standing on them, and flat marks on them."""

    surfaces: list[Surface]
    objects: list[Detection]
    marks: list[Detection]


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


def _fit(points: Any, support_z: float, top: float, flat: bool = False) -> Detection:
    height = top - support_z
    bottom = float(np.percentile(points[:, 2], 3))
    outline = points if flat else points[points[:, 2] > support_z + OUTLINE_SHARE * height]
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


def _surface_scene(
    points: Any, height: float, sigma: float
) -> tuple[list[Surface], list[Detection]]:
    rise = points[:, 2] - height
    on = np.abs(rise) < INLIER_SIGMAS * sigma + INLIER_FLOOR_M
    origin = points[:, :2].min(axis=0) - 0.05
    span = points[:, :2].max(axis=0) + 0.05 - origin
    shape = (int(span[1] / SURFACE_CELL_M) + 1, int(span[0] / SURFACE_CELL_M) + 1)
    index, keep = _cells(points[on, :2], origin, SURFACE_CELL_M, shape)
    counts = np.zeros(shape, np.int32)
    np.add.at(counts, (index[keep, 1], index[keep, 0]), 1)
    # A cell with a stray point or two is edge noise, not surface.
    surface = (counts >= SURFACE_CELL_MIN_POINTS).astype(np.uint8) * 255
    kernel = np.ones((SURFACE_CLOSE_CELLS, SURFACE_CLOSE_CELLS), np.uint8)
    surface = _fill_holes(cv2.morphologyEx(surface, cv2.MORPH_CLOSE, kernel))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(surface)
    large = [
        label
        for label in range(1, count)
        if stats[label, cv2.CC_STAT_AREA] * SURFACE_CELL_M**2 >= SURFACE_MIN_AREA_M2
    ]
    if not large:
        return [], []
    surfaces = []
    for label in large:
        rows, cols = np.nonzero(labels == label)
        centres = np.column_stack([cols + 0.5, rows + 0.5]) * SURFACE_CELL_M + origin
        (sx, sy), (sw, sl), angle = cv2.minAreaRect(centres.astype(np.float32))
        yaw = (angle + 45.0) % 90.0 - 45.0
        if abs(yaw - angle) > 45.0:
            sw, sl = sl, sw
        # Sides from the trimmed extents of the surface's own points along the rectangle's axes:
        # the cell outline is up to a cell wider, and stereo smears edges outward a little.
        member = on.copy()
        member[on] = keep & (labels[index[:, 1], index[:, 0]] == label)
        c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
        axes = np.array([[c, s], [-s, c]])
        local = (points[member, :2] - (sx, sy)) @ axes.T
        if len(local) >= 50:
            low = np.percentile(local, SURFACE_EXTENT_TRIM, axis=0)
            high = np.percentile(local, 100 - SURFACE_EXTENT_TRIM, axis=0)
            centre = np.array([sx, sy]) + ((low + high) / 2) @ axes
            sx, sy = float(centre[0]), float(centre[1])
            sw, sl = float(high[0] - low[0]), float(high[1] - low[1])
        else:
            sw, sl = sw + SURFACE_CELL_M, sl + SURFACE_CELL_M
        surfaces.append(
            Surface(
                height_m=height,
                noise_m=sigma,
                x_m=float(sx),
                y_m=float(sy),
                yaw_deg=float(yaw),
                width_m=float(sw),
                length_m=float(sl),
                area_m2=float(len(rows)) * SURFACE_CELL_M**2,
            )
        )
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
    return surfaces, detections


#: A layer this close (m) to the floor height is the floor.
FLOOR_BAND_M = 0.05


def find_objects(points: Any, floor_z_m: float | None = None) -> list[Detection]:
    """Objects standing on large surfaces (not the floor), most points first."""
    return find_scene(points, floor_z_m).objects


def find_scene(points: Any, floor_z_m: float | None = None, colours: Any = None) -> Scene:
    """Surfaces above the floor, the objects standing on them and, given each point's RGB colour,
    the flat marks on them (``find_marks``)."""
    points = np.asarray(points, dtype=float)
    finite = np.all(np.isfinite(points), axis=1)
    points = points[finite]
    if colours is not None:
        colours = np.asarray(colours)[finite]
    surfaces: list[Surface] = []
    detections: list[Detection] = []
    for height, sigma in support_layers(points):
        if floor_z_m is not None and abs(height - floor_z_m) < FLOOR_BAND_M:
            continue
        found_surfaces, found = _surface_scene(points, height, sigma)
        surfaces.extend(found_surfaces)
        detections.extend(found)
    # Objects may stand on any large patch of surface seen (a close view shows only part of a
    # table); a surface reported as a table must be wide enough in both directions.
    surfaces = [s for s in surfaces if min(s.width_m, s.length_m) >= SURFACE_MIN_SIDE_M]
    marks = [] if colours is None else find_marks(points, colours, surfaces, detections)
    return Scene(
        sorted(surfaces, key=lambda s: -s.area_m2),
        sorted(detections, key=lambda d: -d.points),
        marks,
    )


def _chroma(colours: Any) -> Any:
    rgb = np.asarray(colours, dtype=np.float32) + 1.0
    return rgb / rgb.sum(axis=1, keepdims=True)


def find_marks(
    points: Any,
    colours: Any,
    surfaces: list[Surface],
    objects: list[Detection] = (),  # type: ignore[assignment]
) -> list[Detection]:
    """Flat patches lying on a surface's level whose colour differs from that surface's (a
    target mark, a sticker): compared by chromaticity, so shadows (darker, same colour) do not
    count. A mark lies inside a surface's outline and away from the objects standing on it (whose
    bases show at the surface level). Largest first; ``height_m`` is 0 and ``top_z_m`` the surface
    height."""
    marks: list[Detection] = []
    chroma = _chroma(colours)
    brightness = np.asarray(colours, dtype=np.float32).sum(axis=1) / 3.0
    for surface in surfaces:
        level = np.abs(points[:, 2] - surface.height_m) < (
            INLIER_SIGMAS * surface.noise_m + INLIER_FLOOR_M
        )
        inside = np.array(
            [surface.contains(x, y) for x, y in points[level, :2][:: max(1, level.sum() // 4000)]]
        )
        sample = chroma[level][:: max(1, level.sum() // 4000)][inside]
        if len(sample) < 50:
            continue
        reference = np.median(sample, axis=0)
        differs = np.linalg.norm(chroma - reference, axis=1) > MARK_CHROMA
        differs &= brightness > MARK_MIN_BRIGHTNESS
        candidates = points[level & differs]
        if len(candidates) < MARK_MIN_POINTS:
            continue
        origin = candidates[:, :2].min(axis=0) - 0.02
        span = candidates[:, :2].max(axis=0) + 0.02 - origin
        shape = (int(span[1] / MARK_CELL_M) + 1, int(span[0] / MARK_CELL_M) + 1)
        index, keep = _cells(candidates[:, :2], origin, MARK_CELL_M, shape)
        grid = np.zeros(shape, np.uint8)
        np.add.at(grid, (index[keep, 1], index[keep, 0]), 1)
        occupied: Any = (grid >= 2).astype(np.uint8) * 255
        occupied = cv2.morphologyEx(occupied, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        groups, group_labels = cv2.connectedComponents(occupied)
        member = group_labels[index[:, 1], index[:, 0]]
        for group in range(1, groups):
            chosen = candidates[(member == group) & keep]
            if len(chosen) < MARK_MIN_POINTS:
                continue
            fit = _fit(chosen, surface.height_m, surface.height_m, flat=True)
            if fit.length_m > MARK_MAX_SIDE_M or fit.width_m < MARK_MIN_SIDE_M:
                continue
            # A long thin strip is a lit or shaded table edge, not a mark.
            if fit.length_m > MARK_MAX_ASPECT * fit.width_m:
                continue
            if not surface.contains(fit.x_m, fit.y_m, -MARK_EDGE_MARGIN_M):
                continue
            # Only objects standing on the surface show their bases at its level; one held up in
            # the air (its lowest point well above) does not.
            if any(
                math.hypot(fit.x_m - o.x_m, fit.y_m - o.y_m) < o.length_m / 2 + MARK_OBJECT_GAP_M
                for o in objects
                if not o.bottom_z_m - surface.height_m > MARK_HOVER_M
            ):
                continue
            if any(math.hypot(fit.x_m - m.x_m, fit.y_m - m.y_m) < 0.01 for m in marks):
                continue
            marks.append(fit)
    return sorted(marks, key=lambda d: -d.points)


def plane_points(pixels: Any, plane_z_m: float, intrinsics: Intrinsics, pose: CameraPose) -> Any:
    """Where the viewing rays of image pixels (N, 2: row, column) meet the level plane
    ``plane_z_m``: room-frame points (N, 3); NaN for rays that never reach it."""
    pixels = np.asarray(pixels, dtype=np.float64).reshape(-1, 2)
    cx, cy = intrinsics.centre
    f = intrinsics.focal_px
    rays = (
        np.stack([(pixels[:, 1] - cx) / f, -(pixels[:, 0] - cy) / f, -np.ones(len(pixels))], axis=1)
        @ np.asarray(pose.rotation).T
    )
    origin = np.asarray(pose.position, dtype=np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = (plane_z_m - origin[2]) / rays[:, 2]
    t = np.where(t > 0, t, np.nan)
    return origin + rays * t[:, None]


def refine_marks(
    marks: list[Detection], image: Any, intrinsics: Intrinsics, pose: CameraPose
) -> list[Detection]:
    """Measure each mark again in the colour image, which is far finer than the depth: the mark's
    pixels (by chromaticity against the surface around it) are cast onto the surface plane and
    the rectangle refitted. A mark whose image patch cannot be separated keeps its first fit."""
    image = np.asarray(image)
    refined: list[Detection] = []
    for mark in marks:
        refined.append(_refine_mark(mark, image, intrinsics, pose) or mark)
    return refined


def _refine_mark(
    mark: Detection, image: Any, intrinsics: Intrinsics, pose: CameraPose
) -> Detection | None:
    reach = max(mark.length_m, 0.02)
    ring = np.array(
        [
            [mark.x_m + dx * reach, mark.y_m + dy * reach, mark.top_z_m]
            for dx in (-1.0, 0.0, 1.0)
            for dy in (-1.0, 0.0, 1.0)
        ]
    )
    cols, rows, depth = project(ring, intrinsics, pose)
    if not np.all(np.isfinite(cols)) or np.any(depth <= 0):
        return None
    top, bottom = int(max(0, rows.min())), int(min(image.shape[0], rows.max() + 1))
    left, right = int(max(0, cols.min())), int(min(image.shape[1], cols.max() + 1))
    if bottom - top < 8 or right - left < 8:
        return None
    patch = image[top:bottom, left:right].reshape(-1, 3)
    chroma = _chroma(patch).reshape(bottom - top, right - left, 3)
    border = np.concatenate([chroma[0], chroma[-1], chroma[:, 0], chroma[:, -1]], axis=0)
    reference = np.median(border, axis=0)
    brightness = patch.astype(np.float32).sum(axis=1).reshape(bottom - top, right - left) / 3.0
    differs = (np.linalg.norm(chroma - reference, axis=2) > MARK_CHROMA) & (
        brightness > MARK_MIN_BRIGHTNESS
    )
    mask = cv2.morphologyEx(
        differs.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    groups, labels = cv2.connectedComponents(mask)
    centre_col, centre_row = cols[4] - left, rows[4] - top
    best, best_distance = 0, math.inf
    for group in range(1, groups):
        member_rows, member_cols = np.nonzero(labels == group)
        if len(member_rows) < MARK_MIN_POINTS:
            continue
        distance = math.hypot(member_cols.mean() - centre_col, member_rows.mean() - centre_row)
        if distance < best_distance:
            best, best_distance = group, distance
    if best == 0:
        return None
    member_rows, member_cols = np.nonzero(labels == best)
    # The patch must lie inside the window, or it is part of something larger (an edge, a cloth).
    if (
        member_rows.min() == 0
        or member_cols.min() == 0
        or member_rows.max() == bottom - top - 1
        or member_cols.max() == right - left - 1
    ):
        return None
    pixels = np.stack([member_rows + top, member_cols + left], axis=1)
    flat = plane_points(pixels, mark.top_z_m, intrinsics, pose)
    flat = flat[np.isfinite(flat).all(axis=1)]
    if len(flat) < MARK_MIN_POINTS:
        return None
    fit = _fit(flat, mark.support_z_m, mark.top_z_m, flat=True)
    if math.hypot(fit.x_m - mark.x_m, fit.y_m - mark.y_m) > mark.length_m:
        return None
    return replace(fit, points=mark.points)


#: A pixel belongs to a mark seen again if its chromaticity is within this of the mark's centre.
MARK_SEED_MATCH = 0.04


def find_mark_in_image(
    image: Any,
    plane_z_m: float,
    intrinsics: Intrinsics,
    pose: CameraPose,
    expected: Detection,
    within_m: float,
    size_tolerance_m: float,
    exclude: Any = None,
) -> Detection | None:
    """Find a mark seen before again in a colour image of the surface it lies on. Its colour is
    sampled here (the light can make it look different from before): the typical colour, near
    where it is expected, of the pixels that differ from the table; the patch of that colour
    around there, cast onto the level plane ``plane_z_m``, is refitted as a rectangle and kept
    if near ``expected`` and of its size.
    ``exclude`` masks pixels known not to be on the plane (the robot's own body, anything the
    depth puts above it)."""
    image = np.asarray(image)
    cols, rows, depth = project(
        np.array([[expected.x_m, expected.y_m, plane_z_m]]), intrinsics, pose
    )
    if not (np.isfinite(cols[0]) and depth[0] > 0):
        return None
    centre = (int(round(float(rows[0]))), int(round(float(cols[0]))))
    if not (0 <= centre[0] < image.shape[0] and 0 <= centre[1] < image.shape[1]):
        return None
    flat = _chroma(image.reshape(-1, 3)).reshape(image.shape[0], image.shape[1], 3)
    usable = np.ones(image.shape[:2], bool)
    if exclude is not None:
        usable &= ~np.asarray(exclude, bool)
    usable &= image.astype(float).mean(axis=2) >= MARK_MIN_BRIGHTNESS
    if not usable.any():
        return None
    # The seed: around where the mark is expected (as far out as it may be), the pixels whose
    # colour differs from the table's; their typical colour is the mark's here.
    pixels_per_m = intrinsics.focal_px / max(float(depth[0]), 1e-3)
    radius = max(2, int(pixels_per_m * (within_m + max(expected.width_m, expected.length_m) / 2)))
    grid_rows, grid_cols = np.ogrid[: image.shape[0], : image.shape[1]]
    near = (grid_rows - centre[0]) ** 2 + (grid_cols - centre[1]) ** 2 <= radius**2
    table = np.median(flat[usable], axis=0)
    differs = usable & near & (np.linalg.norm(flat - table, axis=2) > MARK_CHROMA)
    # Other things than the mark can differ too (the held object's edge, a shadow's rim): the
    # seed is the patch of them nearest the expected middle.
    patches, patch_labels, stats, centroids = cv2.connectedComponentsWithStats(
        differs.astype(np.uint8)
    )
    seeds = [
        (math.hypot(cx - centre[1], cy - centre[0]), patch)
        for patch, (cx, cy) in enumerate(centroids)
        if patch > 0 and stats[patch, cv2.CC_STAT_AREA] >= MARK_MIN_POINTS
    ]
    if not seeds:
        return None
    colour = np.median(flat[patch_labels == min(seeds)[1]], axis=0)
    mask = usable & (np.linalg.norm(flat - colour, axis=2) < MARK_SEED_MATCH)
    opened = cv2.morphologyEx(
        mask.astype(np.uint8) * 255, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    groups, labels = cv2.connectedComponents(opened)
    best: Detection | None = None
    best_distance = within_m
    for group in range(1, groups):
        member_rows, member_cols = np.nonzero(labels == group)
        if len(member_rows) < MARK_MIN_POINTS:
            continue
        cast = plane_points(
            np.column_stack([member_rows, member_cols]), plane_z_m, intrinsics, pose
        )
        cast = cast[np.isfinite(cast).all(axis=1)]
        if len(cast) < MARK_MIN_POINTS:
            continue
        fit = _fit(cast, plane_z_m, plane_z_m, flat=True)
        if (
            abs(fit.width_m - expected.width_m) > size_tolerance_m
            or abs(fit.length_m - expected.length_m) > size_tolerance_m
        ):
            continue
        distance = math.hypot(fit.x_m - expected.x_m, fit.y_m - expected.y_m)
        if distance < best_distance:
            best, best_distance = replace(fit, points=len(cast)), distance
    return best
