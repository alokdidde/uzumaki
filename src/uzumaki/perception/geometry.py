"""Pinhole camera geometry in the OpenGL convention MuJoCo and most renderers use: the camera looks
along its -z axis, x points right and y up. Image rows grow downward."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class Intrinsics:
    """A pinhole camera with square pixels and the principal point at the image centre."""

    width: int
    height: int
    fovy_deg: float

    @property
    def focal_px(self) -> float:
        return (self.height / 2) / math.tan(math.radians(self.fovy_deg) / 2)

    @property
    def centre(self) -> tuple[float, float]:
        return (self.width - 1) / 2, (self.height - 1) / 2


@dataclass(frozen=True)
class CameraPose:
    """Camera-to-room transform: ``position`` (3,) and ``rotation`` (3, 3), columns the camera's
    x, y, z axes in the room frame."""

    position: Any
    rotation: Any

    def to_room(self, points: Any) -> Any:
        return np.asarray(points) @ np.asarray(self.rotation).T + np.asarray(self.position)


def points_from_depth(depth: Any, intrinsics: Intrinsics, pose: CameraPose, stride: int = 1) -> Any:
    """Room-frame points (N, 3) of the valid (finite, positive) pixels of a depth image in metres,
    depth measured along the viewing axis; every ``stride``-th row and column."""
    return points_and_pixels(depth, intrinsics, pose, stride)[0]


def points_and_pixels(
    depth: Any, intrinsics: Intrinsics, pose: CameraPose, stride: int = 1
) -> tuple[Any, Any]:
    """``points_from_depth`` and each point's pixel (N, 2: row, column) in the image, so image
    results (colours, masks) map to points."""
    depth = np.asarray(depth, dtype=np.float32)[::stride, ::stride]
    rows, cols = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    rows = rows * stride
    cols = cols * stride
    valid = np.isfinite(depth) & (depth > 0)
    z = depth[valid]
    cx, cy = intrinsics.centre
    f = intrinsics.focal_px
    camera = np.stack([(cols[valid] - cx) / f * z, -(rows[valid] - cy) / f * z, -z], axis=1)
    return pose.to_room(camera), np.stack([rows[valid], cols[valid]], axis=1)


def project(points: Any, intrinsics: Intrinsics, pose: CameraPose) -> tuple[Any, Any, Any]:
    """Pixel columns, rows and depth of room-frame points seen by a camera (depth <= 0: behind)."""
    local = (np.asarray(points) - np.asarray(pose.position)) @ np.asarray(pose.rotation)
    depth = -local[:, 2]
    safe = np.where(depth > 1e-6, depth, np.nan)
    cx, cy = intrinsics.centre
    f = intrinsics.focal_px
    return cx + f * local[:, 0] / safe, cy - f * local[:, 1] / safe, depth


#: Floor points for a level fit: within this of the floor's height, as the camera now sees it.
FLOOR_FIT_BAND_M = 0.1
#: ... and within this of the fitted plane on the refits.
FLOOR_INLIER_M = 0.01


def level_from_floor(points: Any, floor_z_m: float, pivot: Any) -> tuple[Any, float] | None:
    """How to turn (about ``pivot``, the camera) and lift a camera's room-frame points so the
    floor they show is level at ``floor_z_m``: (3x3 rotation, lift in m), or ``None`` when too
    little floor shows. A camera's tilt and height errors show as a tilted or shifted floor; its
    turn about the vertical and its sideways shift do not."""
    points = np.asarray(points)
    near = points[np.abs(points[:, 2] - floor_z_m) < FLOOR_FIT_BAND_M]
    if len(near) < 2000:
        return None
    fit = near
    for _ in range(3):
        design = np.column_stack([fit[:, 0], fit[:, 1], np.ones(len(fit))])
        (a, b, c), *_ = np.linalg.lstsq(design, fit[:, 2], rcond=None)
        residual = near[:, 2] - (a * near[:, 0] + b * near[:, 1] + c)
        fit = near[np.abs(residual) < FLOOR_INLIER_M]
        if len(fit) < 1000:
            return None
    normal = np.array([-a, -b, 1.0])
    normal /= np.linalg.norm(normal)
    axis = np.cross(normal, [0.0, 0.0, 1.0])
    sin = float(np.linalg.norm(axis))
    if sin < 1e-9:
        rotation = np.eye(3)
    else:
        axis /= sin
        angle = math.atan2(sin, float(normal[2]))
        k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
        rotation = np.eye(3) + math.sin(angle) * k + (1 - math.cos(angle)) * (k @ k)
    centre = np.asarray(pivot, dtype=float)
    levelled = (fit - centre) @ rotation.T + centre
    return rotation, float(floor_z_m - np.median(levelled[:, 2]))
