"""Active stereo depth: a description of a stereo camera and depth by matching its image pair.

A ``StereoMount`` describes a camera like an Intel RealSense D400: two infrared imagers
``baseline_m`` apart along the left imager's x axis, an infrared dot projector between them, and
the range it reports. Depth comes only from matching the left and right images (OpenCV's
semi-global block matcher), so it fails where a real one does: on surfaces the dots do not reach
(projector shadows), near object edges, closer than the matcher's disparity range and with growing
error at a distance.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import cv2
import numpy as np

from uzumaki.perception.geometry import Intrinsics

#: Matching window (pixels) and the semi-global smoothness penalties per window pixel.
BLOCK_PX = 7
P1_PER_PX = 8
P2_PER_PX = 32


@dataclass(frozen=True)
class StereoMount:
    """A stereo depth camera on a robot (or on the room, for a fixed scene camera).

    ``body`` is the body it is fixed to (``"world"``: the room); ``pos`` and ``quat`` place the
    left imager on that body, in the renderer's camera convention (looking along -z, y up).
    ``role`` says what it is for: ``scene`` (find objects) or ``wrist`` (correct the last
    centimetres before a grip)."""

    name: str
    body: str
    pos: tuple[float, float, float]
    quat: tuple[float, float, float, float]
    intrinsics: Intrinsics
    baseline_m: float
    min_depth_m: float
    max_depth_m: float
    role: str = "scene"
    #: Projected dot pattern: share of projector pixels that are dots, and their brightness at 1 m.
    dot_density: float = 0.04
    dot_gain: float = 0.6
    #: Sensor read noise (grey levels, 0-255) added to each infrared image.
    noise_grey: float = 2.0

    @property
    def disparities(self) -> int:
        """Disparity search range in pixels (a multiple of 16) covering ``min_depth_m``."""
        needed = self.intrinsics.focal_px * self.baseline_m / self.min_depth_m
        return int(math.ceil(needed / 16.0) * 16)


def depth_from_pair(left: Any, right: Any, mount: StereoMount) -> Any:
    """Depth (m, float32, NaN where no reliable match) from a rectified 8-bit infrared pair."""
    matcher = cv2.StereoSGBM.create(
        minDisparity=0,
        numDisparities=mount.disparities,
        blockSize=BLOCK_PX,
        P1=P1_PER_PX * BLOCK_PX * BLOCK_PX,
        P2=P2_PER_PX * BLOCK_PX * BLOCK_PX,
        disp12MaxDiff=1,
        uniquenessRatio=10,
        speckleWindowSize=80,
        speckleRange=2,
        mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY,
    )
    disparity = matcher.compute(np.asarray(left, np.uint8), np.asarray(right, np.uint8))
    disparity = disparity.astype(np.float32) / 16.0
    with np.errstate(divide="ignore"):
        depth = mount.intrinsics.focal_px * mount.baseline_m / disparity
    valid = (disparity > 0.5) & (depth >= mount.min_depth_m) & (depth <= mount.max_depth_m)
    return np.where(valid, depth, np.nan).astype(np.float32)
