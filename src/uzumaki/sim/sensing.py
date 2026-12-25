"""Simulated active stereo cameras, and the robot side that turns their images into positions.

Two halves, kept apart on purpose:

**The sensor** (``StereoSensor``) is physics: it renders what the two infrared imagers of a
``StereoMount`` would see, from the true scene. Each imager's image is the scene's ambient
infrared (the grey level of the colour render, so object colour and lighting matter) plus the
camera's projected dot pattern where the projector lights a surface (with projector shadows and
1/d^2 fall-off), plus read noise. It never computes depth for the robot.

**The robot side** (``CameraEye``) gets only those two images and what a real robot knows about
itself: its joint readings, its base pose and its own model. It computes depth by matching the
images (``uzumaki.perception.stereo``), removes its own body from the view by rendering its model
at the measured joint positions (a robot self filter), turns depth into room-frame points with
the camera pose from its own kinematics, and finds objects with an ``ObjectFinder``.

``add_stereo_cameras`` adds each mount to a model as three renderer cameras: ``<name>_left``,
``<name>_right`` (``baseline_m`` along the left camera's x axis) and ``<name>_proj`` (the
projector, half way between, with a wider field).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any

import cv2
import mujoco
import numpy as np

from uzumaki.perception.geometry import (
    CameraPose,
    Intrinsics,
    points_and_pixels,
    points_from_depth,
)
from uzumaki.perception.objects import (
    Detection,
    ObjectFinder,
    PointCloudFinder,
    Surface,
    find_scene,
    refine_marks,
)
from uzumaki.perception.stereo import StereoMount, depth_from_pair

#: Projector field of view relative to the imagers', and its pattern resolution relative to theirs.
PROJECTOR_FOV_SCALE = 1.25
PROJECTOR_RES_SCALE = 1.5
#: A surface point is lit by the projector unless something is this much (m) closer to it.
SHADOW_TOLERANCE_M = 0.01
#: Ambient infrared: share of the colour render's grey level.
AMBIENT_SHARE = 0.45
#: Self filter: pixels within this (m) of the robot's own rendered depth, or nearer, are the robot;
#: the mask grows by this many pixels to cover edges.
SELF_TOLERANCE_M = 0.03
SELF_GROW_PX = 4


def _look_quat(forward: Any, up: Any = (0.0, 0.0, 1.0)) -> tuple[float, float, float, float]:
    """Camera quaternion (renderer convention: looks along -z, y up) looking along ``forward``."""
    f = np.asarray(forward, float) / np.linalg.norm(forward)
    right = np.cross(f, np.asarray(up, float))
    right = right / np.linalg.norm(right)
    true_up = np.cross(right, f)
    rotation = np.stack([right, true_up, -f], axis=1)
    quat = np.zeros(4)
    mujoco.mju_mat2Quat(quat, rotation.flatten())
    return (float(quat[0]), float(quat[1]), float(quat[2]), float(quat[3]))


def looking(forward: Any, up: Any = (0.0, 0.0, 1.0)) -> tuple[float, float, float, float]:
    """Public helper for robot descriptions: a mount quaternion looking along ``forward`` (body
    frame) with ``up`` as the image's up direction."""
    return _look_quat(forward, up)


def add_stereo_cameras(spec: Any, mounts: tuple[StereoMount, ...]) -> None:
    """Add each mount's left, right and projector cameras to an ``MjSpec`` before it compiles."""
    for mount in mounts:
        body = spec.worldbody if mount.body == "world" else spec.body(mount.body)
        rotation = np.zeros(9)
        mujoco.mju_quat2Mat(rotation, np.asarray(mount.quat, float))
        x_axis = rotation.reshape(3, 3)[:, 0]
        for suffix, shift, scale in (
            ("left", 0.0, 1.0),
            ("right", mount.baseline_m, 1.0),
            ("proj", mount.baseline_m / 2, PROJECTOR_FOV_SCALE),
        ):
            camera = body.add_camera()
            camera.name = f"{mount.name}_{suffix}"
            camera.pos = list(np.asarray(mount.pos, float) + shift * x_axis)
            camera.quat = list(mount.quat)
            camera.fovy = min(170.0, mount.intrinsics.fovy_deg * scale)
        width = max(int(spec.visual.global_.offwidth), mount.intrinsics.width)
        height = max(int(spec.visual.global_.offheight), mount.intrinsics.height)
        spec.visual.global_.offwidth = width
        spec.visual.global_.offheight = height


def _pose(model: Any, data: Any, camera: str) -> CameraPose:
    cam = model.camera(camera).id
    return CameraPose(data.cam_xpos[cam].copy(), data.cam_xmat[cam].reshape(3, 3).copy())


@dataclass
class StereoFrame:
    """One capture: the infrared pair (uint8) and, for videos, the left colour image."""

    left: Any
    right: Any
    colour: Any


class StereoSensor:
    """Physics side of one stereo camera: renders its infrared pair from the true scene."""

    def __init__(self, model: Any, mount: StereoMount, seed: int = 0) -> None:
        self.model = model
        self.mount = mount
        intr = mount.intrinsics
        self.renderer = mujoco.Renderer(model, intr.height, intr.width)
        self.rng = np.random.default_rng(seed)
        self.projector = Intrinsics(
            intr.width, intr.height, min(170.0, intr.fovy_deg * PROJECTOR_FOV_SCALE)
        )
        pattern_w = int(intr.width * PROJECTOR_RES_SCALE)
        pattern_h = int(intr.height * PROJECTOR_RES_SCALE)
        dots = np.zeros((pattern_h, pattern_w), np.float32)
        count = int(pattern_w * pattern_h * mount.dot_density)
        pattern_rng = np.random.default_rng(1234)
        ys = pattern_rng.integers(0, pattern_h, count)
        xs = pattern_rng.integers(0, pattern_w, count)
        dots[ys, xs] = pattern_rng.uniform(0.5, 1.0, count)
        blurred = cv2.GaussianBlur(dots, (0, 0), 0.8)
        self.pattern: Any = blurred / max(float(blurred.max()), 1e-6)

    def _render(self, data: Any, camera: str, depth: bool) -> Any:
        if depth:
            self.renderer.enable_depth_rendering()
        self.renderer.update_scene(data, camera=camera)
        image = self.renderer.render().copy()
        if depth:
            self.renderer.disable_depth_rendering()
        return image

    def _imager(self, data: Any, camera: str, projector_depth: Any, projector: CameraPose) -> Any:
        intr = self.mount.intrinsics
        colour = self._render(data, camera, depth=False)
        depth = self._render(data, camera, depth=True)
        grey = cv2.cvtColor(colour, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
        points = points_from_depth(depth, intr, _pose(self.model, data, camera))
        local = (points - projector.position) @ projector.rotation
        reach = -local[:, 2]
        f = self.projector.focal_px * PROJECTOR_RES_SCALE
        pcx = (self.pattern.shape[1] - 1) / 2
        pcy = (self.pattern.shape[0] - 1) / 2
        with np.errstate(divide="ignore", invalid="ignore"):
            u = pcx + f * local[:, 0] / reach
            v = pcy - f * local[:, 1] / reach
        map_x = u.reshape(intr.height, intr.width).astype(np.float32)
        map_y = v.reshape(intr.height, intr.width).astype(np.float32)
        dots = cv2.remap(self.pattern, map_x, map_y, cv2.INTER_LINEAR, borderValue=0.0)
        # Shadow: the projector sees something nearer along this ray.
        su = map_x / PROJECTOR_RES_SCALE
        sv = map_y / PROJECTOR_RES_SCALE
        nearest = cv2.remap(projector_depth, su, sv, cv2.INTER_NEAREST, borderValue=0.0)
        lit = (reach.reshape(intr.height, intr.width) <= nearest + SHADOW_TOLERANCE_M) & (
            reach.reshape(intr.height, intr.width) > 0
        )
        distance = np.maximum(reach.reshape(intr.height, intr.width), 0.1)
        signal = AMBIENT_SHARE * grey + self.mount.dot_gain * dots * lit / distance**2
        noise = self.rng.normal(0.0, self.mount.noise_grey / 255.0, signal.shape)
        image = np.clip((signal + noise) * 255.0, 0, 255).astype(np.uint8)
        return image, colour

    def capture(self, data: Any) -> StereoFrame:
        name = self.mount.name
        projector_depth = self._render(data, f"{name}_proj", depth=True).astype(np.float32)
        projector = _pose(self.model, data, f"{name}_proj")
        left, colour = self._imager(data, f"{name}_left", projector_depth, projector)
        right, _ = self._imager(data, f"{name}_right", projector_depth, projector)
        return StereoFrame(left, right, colour)


@dataclass
class Look:
    """What the robot computed from one capture, kept for reports and videos."""

    camera: str
    at_ms: int
    frame: StereoFrame
    depth: Any
    self_mask: Any
    pose: CameraPose
    points: Any
    detections: list[Detection]
    chosen: Detection | None = None
    #: Each point's pixel (row, column) in the left image and its colour there (RGB).
    pixels: Any = None
    colours: Any = None
    #: Surfaces and flat marks this look found (scene cameras).
    surfaces: list[Surface] = field(default_factory=list)
    marks: list[Detection] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)


class CameraEye:
    """Robot side: images plus self-knowledge in, room-frame detections out.

    ``self_model`` and ``self_data`` are the robot's own kinematic model with its joints (and base)
    set from its readings; ``robot_geoms`` are the geoms of its body. Nothing here reads the
    physics state."""

    def __init__(
        self,
        self_model: Any,
        robot_geoms: set[int],
        mounts: tuple[StereoMount, ...],
        finder: ObjectFinder | None = None,
        floor_z_m: float | None = None,
    ) -> None:
        self.model = self_model
        self.robot_geoms = robot_geoms
        self.mounts = {mount.name: mount for mount in mounts}
        self.finder = finder or PointCloudFinder(floor_z_m)
        self.floor_z_m = floor_z_m
        self._renderers: dict[str, Any] = {}

    def _self_depth(self, self_data: Any, mount: StereoMount) -> Any:
        """Depth of the robot's own body alone, rendered from its model at its joint readings."""
        renderer = self._renderers.get(mount.name)
        if renderer is None:
            intr = mount.intrinsics
            renderer = self._renderers[mount.name] = mujoco.Renderer(
                self.model, intr.height, intr.width
            )
        renderer.enable_depth_rendering()
        renderer.update_scene(self_data, camera=f"{mount.name}_left")
        scene = renderer.scene
        for i in range(scene.ngeom):
            geom = scene.geoms[i]
            if geom.objtype != int(mujoco.mjtObj.mjOBJ_GEOM) or geom.objid not in self.robot_geoms:
                geom.pos[:] = (0.0, 0.0, -1000.0)
        depth = renderer.render().copy()
        renderer.disable_depth_rendering()
        far = self.model.stat.extent * self.model.vis.map.zfar
        return np.where(depth >= far * 0.99, np.inf, depth)

    def see(self, name: str, frame: StereoFrame, self_data: Any, at_ms: int) -> Look:
        mount = self.mounts[name]
        mujoco.mj_kinematics(self.model, self_data)
        mujoco.mj_comPos(self.model, self_data)
        mujoco.mj_camlight(self.model, self_data)
        pose = _pose(self.model, self_data, f"{name}_left")
        depth = depth_from_pair(frame.left, frame.right, mount)
        own = self._self_depth(self_data, mount)
        mask = np.isfinite(own)
        mask = cv2.dilate(mask.astype(np.uint8), np.ones((2 * SELF_GROW_PX + 1,) * 2, np.uint8))
        mask = mask.astype(bool) | (np.isfinite(depth) & (depth >= own - SELF_TOLERANCE_M))
        clean = np.where(mask, np.nan, depth)
        points, pixels = points_and_pixels(clean, mount.intrinsics, pose)
        colours = frame.colour[pixels[:, 0], pixels[:, 1]]
        detections = self.finder.find(points)
        look = Look(
            name, at_ms, frame, depth, mask, pose, points, detections, None, pixels, colours
        )
        if mount.role == "scene":
            scene = find_scene(points, self.floor_z_m, colours)
            look.surfaces = scene.surfaces
            look.marks = refine_marks(scene.marks, frame.colour, mount.intrinsics, pose)
        return look


def nearest(detections: list[Detection], x: float, y: float, within_m: float) -> Detection | None:
    """The detection closest to (x, y), if within ``within_m``."""
    best = None
    best_distance = within_m
    for detection in detections:
        distance = math.hypot(detection.x_m - x, detection.y_m - y)
        if distance <= best_distance:
            best, best_distance = detection, distance
    return best
