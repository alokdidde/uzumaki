"""The robot's picture of the scene, and the knock-outs that take it away.

The picture is the scene camera the drawer steps' point targets refer to (``image_uv``), at
320 x 240. The robot's own body is left out of it, as a robot masks itself from its images
with its own model; real occlusion by the arm is therefore not tested yet (see the guide).

Knock-outs (``KNOCKOUTS``) change only what the decider is shown, never the world:

- ``blank``: a black picture.
- ``noise``: random pixels.
- ``swap``: the picture of another scene (its twin when it has one), taken at the same moment
  of that scene's own start.
- ``no_history``: no record of earlier steps.
- ``no_text``: the request's describing words are removed ("Open the drawer.").
"""

from __future__ import annotations

import re
import struct
import zlib
from typing import Any

import numpy as np

WIDTH, HEIGHT = 320, 240
KNOCKOUTS = ("none", "blank", "noise", "swap", "no_history", "no_text")


class SceneCamera:
    """Renders the scene camera of a tabletop world without the robot's own body."""

    def __init__(self, world: Any) -> None:
        import mujoco

        self.world = world
        model = world.model
        site_body = int(model.site_bodyid[world.kin.site])
        root = int(model.body_rootid[site_body])
        self.robot = [
            g for g in range(model.ngeom) if int(model.body_rootid[model.geom_bodyid[g]]) == root
        ]
        self.renderer = mujoco.Renderer(model, HEIGHT, WIDTH)
        self.camera = mujoco.MjvCamera()

    def picture(self) -> Any:
        """The scene now, as an ``HEIGHT x WIDTH x 3`` uint8 array."""
        world = self.world
        x, y, z, distance, azimuth, elevation = world.scene_view()
        self.camera.lookat[:] = [x, y, z]
        self.camera.distance = distance
        self.camera.azimuth = azimuth
        self.camera.elevation = elevation
        rgba = world.model.geom_rgba
        saved = rgba[self.robot].copy()
        rgba[self.robot, 3] = 0.0
        try:
            self.renderer.update_scene(world.data, self.camera)
            image = self.renderer.render().copy()
        finally:
            rgba[self.robot] = saved
        return image

    def close(self) -> None:
        self.renderer.close()


def knock_out(image: Any, kind: str, rng: np.random.Generator, swap: Any = None) -> Any:
    """The picture a decider is shown under knock-out ``kind``."""
    if kind == "blank":
        return np.zeros_like(image)
    if kind == "noise":
        return rng.integers(0, 256, size=image.shape, dtype=np.uint8)
    if kind == "swap":
        if swap is None:
            raise ValueError("swap needs another scene's picture")
        return swap
    return image


def plain_request(text: str) -> str:
    """The request without its describing words: "Open the drawer with the blue handle." ->
    "Open the drawer." (the ``no_text`` knock-out)."""
    verb = re.match(r"\s*(\w+)", text)
    return f"{verb.group(1) if verb else 'Open'} the drawer."


def png_bytes(image: Any) -> bytes:
    """A minimal PNG of an RGB uint8 image (no extra dependencies)."""
    image = np.ascontiguousarray(image, dtype=np.uint8)
    height, width, _ = image.shape
    raw = b"".join(b"\x00" + image[row].tobytes() for row in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        body = tag + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(raw, 6))
        + chunk(b"IEND", b"")
    )
