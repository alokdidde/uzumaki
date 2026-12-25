"""Offscreen video of a simulated case, written as MP4 through ``ffmpeg``.

MuJoCo is imported only when the first frame is rendered, so commands can add the video options
without the simulator installed.

Rendering needs an OpenGL backend: set ``MUJOCO_GL=egl`` (GPU) or ``MUJOCO_GL=osmesa`` (software,
slower) on headless machines. Frames are sampled on simulation time, so the video plays in real
time regardless of how fast the physics ran.

The default 640x480 at 20 fps is for quick looks and README GIFs. For footage to edit into a video,
pass ``--video-size 1920x1080 --video-fps 30`` (``VIDEO_SIZES`` names common sizes): frames are
rendered natively at that size, not upscaled.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from uzumaki.sim import SimUnavailable
from uzumaki.sim.look import LOOKS, PROPS, current_props, use_props
from uzumaki.sim.look import current as current_look
from uzumaki.sim.look import use as use_look

#: Named sizes accepted by ``parse_size`` besides ``WIDTHxHEIGHT``.
VIDEO_SIZES = {"480p": (640, 480), "720p": (1280, 720), "1080p": (1920, 1080), "4k": (3840, 2160)}


def parse_size(text: str) -> tuple[int, int]:
    """``WIDTHxHEIGHT`` or a name from ``VIDEO_SIZES``; both sides even (H.264 with yuv420p)."""
    named = VIDEO_SIZES.get(text.lower())
    if named is not None:
        return named
    try:
        width, height = (int(part) for part in text.lower().split("x"))
    except ValueError:
        names = ", ".join(VIDEO_SIZES)
        raise ValueError(f"video size must be WIDTHxHEIGHT or one of {names}") from None
    if width <= 0 or height <= 0 or width % 2 or height % 2:
        raise ValueError("video width and height must be positive and even")
    return width, height


def add_video_options(parser: argparse.ArgumentParser) -> None:
    """``--video-size`` and ``--video-fps``, shared by every command with ``--video``."""
    parser.add_argument(
        "--video-size",
        type=_size_argument,
        default=(640, 480),
        metavar="WxH",
        help="frame size for --video: WIDTHxHEIGHT or 480p, 720p, 1080p, 4k (default 640x480)",
    )
    parser.add_argument(
        "--video-fps", type=int, default=20, help="frames per second for --video (default 20)"
    )
    parser.add_argument(
        "--look",
        choices=LOOKS,
        default=current_look(),
        help="how scenes are lit and dressed (rendering only; default UZUMAKI_LOOK, else plain)",
    )
    parser.add_argument(
        "--props",
        choices=PROPS,
        default=current_props(),
        help="how the studio look draws the box and target (default UZUMAKI_PROPS, else bright)",
    )


def apply_video_options(options: argparse.Namespace) -> None:
    """Make the chosen ``--look`` apply to every scene built after this call."""
    use_look(options.look)
    use_props(options.props)


def recorder_for(options: argparse.Namespace, camera: tuple[float, ...] | None) -> VideoRecorder:
    """A recorder at the size and rate the options name, from ``camera`` if the robot has one."""
    width, height = getattr(options, "video_size", (640, 480))
    extra: dict[str, Any] = {} if camera is None else {"camera": camera}
    # Lower CRF (higher quality) for footage meant for editing.
    crf = 18 if width * height > 640 * 480 else 23
    fps = getattr(options, "video_fps", 20)
    return VideoRecorder(fps=fps, width=width, height=height, crf=crf, **extra)


def _size_argument(text: str) -> tuple[int, int]:
    try:
        return parse_size(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(str(error)) from None


class VideoRecorder:
    """Frame hook for ``SimWorld``: samples the scene at ``fps`` from a fixed overview camera.

    Frames go straight to an ``ffmpeg`` process as they are rendered (a minute of 1080p raw frames
    would be gigabytes in memory); ``write`` finishes the encode and moves the file into place.
    """

    def __init__(
        self,
        fps: int = 20,
        width: int = 640,
        height: int = 480,
        camera: tuple[float, ...] = (0.0, -0.05, 0.09, 0.85, -90.0, -32.0),
        crf: int = 23,
    ) -> None:
        self.fps = fps
        self.view = camera
        self.width = width
        self.height = height
        self.crf = crf
        self.frame_count = 0
        self._renderer: Any = None
        self._camera: Any = None
        self._encoder: subprocess.Popen[bytes] | None = None
        self._scratch: Path | None = None
        self._next_time = 0.0

    def __call__(self, model: Any, data: Any) -> None:
        if self._renderer is None:
            import mujoco

            # The offscreen buffer must be at least the frame size; models default to 640x480.
            visual = model.vis.global_
            visual.offwidth = max(visual.offwidth, self.width)
            visual.offheight = max(visual.offheight, self.height)
            self._renderer = mujoco.Renderer(model, self.height, self.width)
            camera = mujoco.MjvCamera()
            x, y, z, distance, azimuth, elevation = self.view
            camera.lookat[:] = [x, y, z]
            camera.distance = distance
            camera.azimuth = azimuth
            camera.elevation = elevation
            self._camera = camera
            self._next_time = data.time
        if data.time + 1e-9 < self._next_time:
            return
        self._next_time += 1.0 / self.fps
        self._renderer.update_scene(data, self._camera)
        encoder = self._encoder or self._start_encoder()
        assert encoder.stdin is not None
        encoder.stdin.write(self._renderer.render().tobytes())
        self.frame_count += 1

    def _start_encoder(self) -> subprocess.Popen[bytes]:
        ffmpeg = shutil.which("ffmpeg")
        if ffmpeg is None:
            raise SimUnavailable("ffmpeg is required to write videos")
        handle, name = tempfile.mkstemp(prefix="uzumaki-video-", suffix=".mp4")
        os.close(handle)
        self._scratch = Path(name)
        command = [
            ffmpeg, "-y", "-loglevel", "error",
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{self.width}x{self.height}",
            "-r", str(self.fps), "-i", "-",
            "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", str(self.crf),
            "-movflags", "+faststart", str(self._scratch),
        ]  # fmt: skip
        self._encoder = subprocess.Popen(command, stdin=subprocess.PIPE)
        return self._encoder

    def write(self, path: Path) -> Path:
        """Finish the encode (H.264, yuv420p) and move the video to ``path``."""
        if self._encoder is None or self._scratch is None:
            raise SimUnavailable("no frames were recorded")
        assert self._encoder.stdin is not None
        self._encoder.stdin.close()
        code = self._encoder.wait()
        self._encoder = None
        if code != 0:
            raise subprocess.CalledProcessError(code, "ffmpeg")
        # mkstemp makes the file private; give it the mode a normal new file would get.
        umask = os.umask(0)
        os.umask(umask)
        self._scratch.chmod(0o666 & ~umask)
        shutil.move(self._scratch, path)
        self._scratch = None
        return path

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
        if self._encoder is not None:
            if self._encoder.stdin is not None:
                self._encoder.stdin.close()
            self._encoder.kill()
            self._encoder.wait()
            self._encoder = None
        if self._scratch is not None:
            self._scratch.unlink(missing_ok=True)
            self._scratch = None
