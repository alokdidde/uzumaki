"""A video of one camera-only TidyBot case that shows how every position was calculated.

    python -m uzumaki.sim.camera_video [--case ID] [--look N] [--out FILE]

Each frame (1920x1080) has the simulation overview on the left and, on the right, the robot's
latest look: (1) its camera image with the found object outlined, (2) the depth it computed by
stereo matching, (3) the 3D points from above with the fitted footprint. Below the overview: the
calculated position, width and height, the gripper's planned opening and where the fingers
stopped, the grip check, what does each step, and what the simulator still gives the robot. The
true position is drawn only as a marker labelled "scoring only": the robot never sees it.

Needs an offscreen OpenGL backend (``MUJOCO_GL=osmesa`` or ``egl``) and ffmpeg.
"""

from __future__ import annotations

import argparse
import math
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import cv2
import mujoco
import numpy as np

from uzumaki.baseline import run_case
from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
from uzumaki.fixture_env import FETCH_PROTOCOL, PROTOCOL_TOOLS
from uzumaki.perception.geometry import project
from uzumaki.registry import load_snapshot
from uzumaki.sim import tidybot
from uzumaki.sim.camera_compare import STILL_GIVEN
from uzumaki.sim.run import FETCH_SKILLS

WIDTH, HEIGHT = 1920, 1080
FPS = 30
#: Seconds the video pauses on each new measurement, finger stop and grip check.
PAUSE_S = 2.5
OVERVIEW = (1280, 720)
PANEL = (640, 360)
FONT = cv2.FONT_HERSHEY_SIMPLEX
WHITE = (240, 240, 240)
GREY = (160, 160, 160)
GREEN = (80, 220, 120)
ORANGE = (60, 170, 255)
MAGENTA = (220, 80, 220)
RED = (80, 80, 240)
#: What makes each panel, shown under its title.
WHO = {
    "camera": "simulated infrared stereo camera + dot projector",
    "depth": "stereo matching: OpenCV semi-global block matching (no learned model)",
    "points": "geometry: depth + camera pose from joint readings; own body removed",
    "numbers": "geometry: flat surfaces + rectangle fit on the points (no learned model)",
}


def _text(
    image: Any,
    text: str,
    at: tuple[int, int],
    scale: float = 0.55,
    colour: tuple[int, int, int] = WHITE,
    weight: int = 1,
) -> None:
    (w, h), base = cv2.getTextSize(text, FONT, scale, weight)
    x, y = at
    region = image[max(0, y - h - 4) : y + base + 2, max(0, x - 4) : x + w + 4]
    region[:] = (region * 0.35).astype(np.uint8)
    cv2.putText(image, text, at, FONT, scale, colour, weight, cv2.LINE_AA)


def _fit(image: Any, size: tuple[int, int]) -> Any:
    return cv2.resize(image, size, interpolation=cv2.INTER_AREA)


def _box_corners(detection: Any) -> Any:
    c, s = math.cos(math.radians(detection.yaw_deg)), math.sin(math.radians(detection.yaw_deg))
    half = (detection.width_m / 2, detection.length_m / 2)
    corners = []
    for z in (detection.support_z_m, detection.top_z_m):
        for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            lx, ly = sx * half[0], sy * half[1]
            corners.append((detection.x_m + c * lx - s * ly, detection.y_m + s * lx + c * ly, z))
    return np.array(corners)


class LookPanels:
    """The three right-hand panels for one look (drawn once, reused every frame)."""

    def __init__(self, look: Any, mount: Any, truth: tuple[float, float] | None) -> None:
        name = "head" if mount.role == "scene" else "wrist"
        self.camera = self._camera(look, mount, name)
        self.depth = self._depth(look, mount)
        self.points = self._points(look, truth)

    def _camera(self, look: Any, mount: Any, name: str) -> Any:
        image = cv2.cvtColor(look.frame.colour, cv2.COLOR_RGB2BGR)
        scale = PANEL[0] / image.shape[1]
        image = _fit(image, (PANEL[0], int(image.shape[0] * scale)))
        canvas = np.zeros((PANEL[1], PANEL[0], 3), np.uint8)
        canvas[: min(PANEL[1], image.shape[0])] = image[: PANEL[1]]
        if look.chosen is not None:
            u, v, depth = project(_box_corners(look.chosen), mount.intrinsics, look.pose)
            if np.all(depth > 0):
                pts = np.column_stack([u, v]) * scale
                pts = pts.astype(np.int32)
                for loop in (pts[:4], pts[4:]):
                    cv2.polylines(canvas, [loop], True, GREEN, 2, cv2.LINE_AA)
                for i in range(4):
                    cv2.line(canvas, tuple(pts[i]), tuple(pts[i + 4]), GREEN, 2, cv2.LINE_AA)
        _text(canvas, f"1. What the {name} camera sees (object outlined)", (10, 24), 0.6)
        _text(canvas, WHO["camera"], (10, 46), 0.45, GREY)
        return canvas

    def _depth(self, look: Any, mount: Any) -> Any:
        depth = np.nan_to_num(look.depth, nan=0.0)
        valid = depth[depth > 0]
        near, far = (
            (float(np.percentile(valid, 2)), float(np.percentile(valid, 98)))
            if len(valid)
            else (mount.min_depth_m, mount.max_depth_m)
        )
        far = max(far, near + 0.05)
        scaled = np.clip((depth - near) / (far - near), 0, 1)
        image = cv2.applyColorMap((255 - scaled * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        image[depth <= 0] = (20, 20, 20)
        image[look.self_mask & (depth > 0)] = (90, 90, 90)
        canvas = _fit(image, PANEL)
        _text(canvas, "2. Depth from matching the two images", (10, 24), 0.6)
        _text(canvas, WHO["depth"], (10, 46), 0.45, GREY)
        _text(canvas, "near = red, far = blue, black = no match, grey = own body", (10, 350), 0.45)
        return canvas

    def _points(self, look: Any, truth: tuple[float, float] | None) -> Any:
        canvas = np.full((PANEL[1], PANEL[0], 3), 18, np.uint8)
        chosen = look.chosen
        centre = (chosen.x_m, chosen.y_m) if chosen is not None else (0.0, 0.0)
        span = 0.6 if look.camera == "head" else 0.2  # metres across the panel
        metres_per_px = span / PANEL[0]
        points = look.points
        if len(points) > 120_000:
            points = points[:: len(points) // 120_000 + 1]
        u = ((points[:, 0] - centre[0]) / metres_per_px + PANEL[0] / 2).astype(int)
        v = (-(points[:, 1] - centre[1]) / metres_per_px + PANEL[1] / 2 + 20).astype(int)
        keep = (u >= 0) & (u < PANEL[0]) & (v >= 0) & (v < PANEL[1])
        z = points[keep, 2]
        colours = cv2.applyColorMap(
            (np.clip(0.25 + z / 0.08, 0, 1) * 255).astype(np.uint8).reshape(-1, 1),
            cv2.COLORMAP_VIRIDIS,
        ).reshape(-1, 3)
        canvas[v[keep], u[keep]] = colours
        if chosen is not None:
            corners = _box_corners(chosen)[:4, :2]
            pu = ((corners[:, 0] - centre[0]) / metres_per_px + PANEL[0] / 2).astype(np.int32)
            pv = (-(corners[:, 1] - centre[1]) / metres_per_px + PANEL[1] / 2 + 20).astype(np.int32)
            cv2.polylines(canvas, [np.column_stack([pu, pv])], True, GREEN, 2, cv2.LINE_AA)
            cv2.circle(canvas, (PANEL[0] // 2, PANEL[1] // 2 + 20), 4, GREEN, -1)
        if truth is not None:
            tu = int((truth[0] - centre[0]) / metres_per_px + PANEL[0] / 2)
            tv = int(-(truth[1] - centre[1]) / metres_per_px + PANEL[1] / 2 + 20)
            cv2.drawMarker(canvas, (tu, tv), MAGENTA, cv2.MARKER_CROSS, 18, 2)
            _text(canvas, "+ true centre: scoring only, never seen by the robot", (10, 350), 0.45,
                  MAGENTA)  # fmt: skip
        _text(canvas, "3. The 3D points from above (colour = height)", (10, 24), 0.6)
        _text(canvas, WHO["points"], (10, 46), 0.45, GREY)
        _text(canvas, f"{span * 100:.0f} cm across", (PANEL[0] - 120, 72), 0.45, GREY)
        return canvas


class CameraVideo:
    """Frame hook: renders the overview and composes the explained frame live."""

    def __init__(self, path: Path, camera: tuple[float, ...]) -> None:
        self.path = path
        self.view = camera
        self.world: Any = None
        self.truth: tuple[float, float] | None = None
        self.true_size = 0.0
        self._renderer: Any = None
        self._camera: Any = None
        self._next = 0.0
        self._panels: dict[int, LookPanels] = {}
        self._events: tuple[Any, ...] = (0,)
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise RuntimeError("ffmpeg is required")
        self._encoder = subprocess.Popen(
            [
                ffmpeg, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-", "-pix_fmt", "yuv420p",
                "-vcodec", "libx264", "-crf", "20", str(path),
            ],
            stdin=subprocess.PIPE,
        )  # fmt: skip

    def __call__(self, model: Any, data: Any) -> None:
        if self.world is None or not hasattr(self.world, "looks"):
            return
        if self._renderer is None:
            self._renderer = mujoco.Renderer(model, OVERVIEW[1], OVERVIEW[0])
            camera = mujoco.MjvCamera()
            x, y, z, distance, azimuth, elevation = self.view
            camera.lookat[:] = [x, y, z]
            camera.distance, camera.azimuth, camera.elevation = distance, azimuth, elevation
            self._camera = camera
            self._next = data.time
        if data.time + 1e-9 < self._next:
            return
        self._next += 1.0 / FPS
        self._renderer.update_scene(data, self._camera)
        overview = cv2.cvtColor(self._renderer.render(), cv2.COLOR_RGB2BGR)
        frame = cv2.cvtColor(self.compose(overview), cv2.COLOR_BGR2RGB).tobytes()
        assert self._encoder.stdin is not None
        self._encoder.stdin.write(frame)
        # Pause on each new measurement so it can be read.
        found = sum(1 for look in self.world.looks if look.chosen is not None)
        events = (found, *(bool(g.contact_width_m) for g in self.world.grips),
                  *(bool(g.verdict) for g in self.world.grips))  # fmt: skip
        if events != self._events:
            self._events = events
            for _ in range(int(PAUSE_S * FPS)):
                self._encoder.stdin.write(frame)

    def hold(self, seconds: float) -> None:
        """Repeat the last frame (an end card)."""
        if self._renderer is None:
            return
        overview = cv2.cvtColor(self._renderer.render(), cv2.COLOR_RGB2BGR)
        frame = cv2.cvtColor(self.compose(overview), cv2.COLOR_BGR2RGB).tobytes()
        assert self._encoder.stdin is not None
        for _ in range(int(seconds * FPS)):
            self._encoder.stdin.write(frame)

    def _look_panels(self) -> LookPanels | None:
        world = self.world
        if not world.looks:
            return None
        index = len(world.looks) - 1
        # A look whose object is in the hand shows nothing new: keep the last look that found one.
        for i in range(index, -1, -1):
            if world.looks[i].chosen is not None:
                index = i
                break
        if index not in self._panels:
            look = world.looks[index]
            mount = next(m for m in world.mounts.values() if m.name == look.camera)
            self._panels[index] = LookPanels(look, mount, self.truth)
        return self._panels[index]

    def compose(self, overview: Any) -> Any:
        world = self.world
        frame = np.full((HEIGHT, WIDTH, 3), 12, np.uint8)
        frame[60 : 60 + OVERVIEW[1], : OVERVIEW[0]] = overview
        what, who = world.phase
        _text(frame, "TidyBot, camera only: no object position from the simulator", (16, 26),
              0.75, WHITE, 2)  # fmt: skip
        _text(frame, f"Now: {what}", (16, 52), 0.6, ORANGE)
        if who:
            _text(frame, f"done by: {who}", (OVERVIEW[0] - 560, 52), 0.5, GREY)
        panels = self._look_panels()
        if panels is not None:
            frame[0:360, OVERVIEW[0] :] = panels.camera
            frame[360:720, OVERVIEW[0] :] = panels.depth
            frame[720:1080, OVERVIEW[0] :] = panels.points
        self._numbers(frame)
        return frame

    def _numbers(self, frame: Any) -> None:
        world = self.world
        x0, y0 = 16, 60 + OVERVIEW[1] + 28
        estimate = world.estimate
        _text(frame, "4. Calculated by the robot", (x0, y0), 0.65, WHITE, 2)
        _text(frame, WHO["numbers"], (x0, y0 + 22), 0.45, GREY)
        if estimate is not None:
            source = "wrist" if world.grips and world.grips[-1].wrist_estimate else "head"
            rows = [
                f"position  x {estimate.x_m * 100:6.1f} cm   y {estimate.y_m * 100:6.1f} cm"
                f"   ({source} camera)",
                f"width {estimate.width_m * 100:4.1f} cm   height {estimate.height_m * 100:4.1f} cm"
                f"   turn {estimate.yaw_deg:5.1f} deg",
                f"grasp height = height / 2 = {estimate.height_m * 50:4.1f} cm",
            ]
            for i, row in enumerate(rows):
                _text(frame, row, (x0, y0 + 50 + 24 * i), 0.55)
        if self.truth is not None and estimate is not None:
            error = math.hypot(estimate.x_m - self.truth[0], estimate.y_m - self.truth[1])
            note = (
                f"scoring only (robot never sees): position off by {error * 1000:.1f} mm,"
                f" true width {self.true_size * 100:.1f} cm"
            )
            _text(frame, note, (x0, y0 + 50 + 24 * 3), 0.5, MAGENTA)
        self._gripper(frame, 640, y0)
        _text(frame, "Still given by the simulator: " + "; ".join(STILL_GIVEN[:2]), (x0, 1048),
              0.45, RED)  # fmt: skip
        _text(frame, "   and " + "; ".join(STILL_GIVEN[2:]) + ". Decisions: rule planner "
              "(stand-in for Gemma/Mushin).", (x0, 1070), 0.45, RED)  # fmt: skip

    def _gripper(self, frame: Any, x0: int, y0: int) -> None:
        world = self.world
        _text(frame, "5. Gripper: how wide it opens, where the fingers stop", (x0, y0), 0.65,
              WHITE, 2)  # fmt: skip
        _text(frame, "finger encoder + gripper calibration; stop = fingers stall", (x0, y0 + 22),
              0.45, GREY)  # fmt: skip
        left, right, top = x0 + 10, x0 + 600, y0 + 46
        max_width = world.gripper.max_width
        scale = (right - left) / max_width

        def mark(width: float | None, colour: tuple[int, int, int], label: str, row: int) -> None:
            if width is None:
                return
            u = int(left + width * scale)
            cv2.line(frame, (u, top - 6), (u, top + 26), colour, 2)
            _text(frame, label, (min(u + 4, right - 170), top + 44 + 18 * row), 0.45, colour)

        cv2.rectangle(frame, (left, top), (right, top + 20), (60, 60, 60), -1)
        now = world._finger_width()
        cv2.rectangle(frame, (left, top), (int(left + now * scale), top + 20), (200, 200, 200), -1)
        _text(frame, f"fingers now {now * 100:.1f} cm", (left, top - 10), 0.45)
        record = world.grips[-1] if world.grips else None
        if record is not None:
            mark(record.measured_width_m, GREEN, f"measured {record.measured_width_m * 100:.1f}"
                 if record.measured_width_m else "", 0)  # fmt: skip
            mark(record.opening_width_m, ORANGE, f"open to {record.opening_width_m * 100:.1f}"
                 if record.opening_width_m else "", 1)  # fmt: skip
            mark(record.contact_width_m, WHITE, f"stopped at {record.contact_width_m * 100:.1f}"
                 if record.contact_width_m else "", 2)  # fmt: skip
            if record.verdict:
                ok = record.verdict.startswith("holding")
                _text(frame, f"6. Check: {record.verdict}", (x0, y0 + 166), 0.55,
                      GREEN if ok else RED, 1)  # fmt: skip

    def close(self) -> None:
        if self._encoder.stdin is not None:
            self._encoder.stdin.close()
        self._encoder.wait()
        if self._renderer is not None:
            self._renderer.close()


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m uzumaki.sim.camera_video")
    parser.add_argument("--case", default="nominal")
    parser.add_argument("--look", type=int, help="random room seed (default: the plain room)")
    parser.add_argument("--out", type=Path, default=Path("build/camera-video/nominal.mp4"))
    options = parser.parse_args(argv)
    case = next(c for c in tidybot.load_tidybot_cases() if c.case_id == options.case)
    snapshot = load_snapshot(
        FETCH_SKILLS, {tool: PICK_PLACE_V1_TOOL_VERSION for tool in PROTOCOL_TOOLS[FETCH_PROTOCOL]}
    )
    options.out.parent.mkdir(parents=True, exist_ok=True)
    video = CameraVideo(options.out, (0.35, -0.15, -0.05, 2.1, 60.0, -32.0))
    appearance = (
        None
        if options.look is None
        else (lambda c: tidybot.appearance_for(f"{c.case_id}:{options.look}"))
    )
    factory = tidybot.tidybot_environment(tidybot.RIG.assets.verify(), video, "camera", appearance)

    def build(case: Any) -> Any:
        env = factory(case)
        world: Any = env.world
        video.world = world
        video.truth = world._initial_pose[:2]  # scoring only
        video.true_size = case.box_size_m  # scoring only
        return env

    try:
        run = run_case(case, snapshot, build, protocol=FETCH_PROTOCOL)
        video.hold(3.0)
    finally:
        video.close()
    print(f"{case.case_id}: {(run.verdict or {}).get('primary')} -> {options.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
