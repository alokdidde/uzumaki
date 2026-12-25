"""Objects by name: a word and a colour image in, the object's pixels and its place in 3D out.

Two steps, kept apart so either can be swapped:

1. **Grounding** (``Grounder``): a text-prompted segmentation model gets the colour image and a list
   of names and returns regions: a name, a score, a pixel box and a mask (the pixels that belong
   to it). ``YoloeGrounder`` runs Ultralytics YOLOE (``yoloe-26*-seg``) on the CPU or a GPU. It is
   an optional dependency (``pip install ultralytics``), imported only when used. Its code and
   weights are AGPL-3.0 (or an Ultralytics enterprise licence): nothing of it is vendored here.
2. **Measuring** (``locate``): the mask picks the matching 3D points from a depth image that is
   pixel-aligned with the colour image (``point_image``), and plain geometry measures the object
   from them: the surface it stands on, its top, its footprint (centre, width, length, yaw) and
   height. No model is involved in any number.

The grounding model only says *which* pixels; every position and size comes from the depth
camera. Mask edges are shrunk first (``MASK_ERODE_PX``) so table pixels at the rim do not leak in.

Like the rest of ``uzumaki.perception`` this imports no simulator.
"""

from __future__ import annotations

import dataclasses
import importlib
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import cv2
import numpy as np

from uzumaki.perception.geometry import CameraPose, Intrinsics
from uzumaki.perception.objects import Detection, support_layers

#: Mask pixels this far (px) from its edge are dropped before measuring.
MASK_ERODE_PX = 2
#: Points this far (m) above the surface belong to the object; it stands on the nearest layer
#: at most this far (m) below its lowest point.
ABOVE_SURFACE_M = 0.008
SUPPORT_BELOW_M = 0.12
#: Footprint from the points above this share of the object's height, sides between these
#: percentiles.
OUTLINE_SHARE = 0.4
EXTENT_TRIM = 2.0
#: A region needs this many 3D points to be measured.
MIN_POINTS = 25


@dataclass(frozen=True)
class Region:
    """What a grounding model found: a name from the prompt list, its score, a pixel box
    (x0, y0, x1, y1) and a boolean mask the size of the image."""

    name: str
    score: float
    box: tuple[int, int, int, int]
    mask: Any = field(repr=False, compare=False)


@dataclass(frozen=True)
class NamedDetection(Detection):
    """A ``Detection`` that also carries the name the grounding model gave it, its score and the
    pixel box in the image it was found in."""

    name: str = ""
    score: float = 0.0
    pixel_box: tuple[int, int, int, int] = (0, 0, 0, 0)

    def as_dict(self) -> dict[str, Any]:
        data = super().as_dict()
        data.update(name=self.name, score=round(self.score, 3), pixel_box=list(self.pixel_box))
        return data


class Grounder(Protocol):
    """Swappable text-prompted segmentation: colour image (H, W, 3 RGB uint8) and names in."""

    def ground(self, rgb: Any, names: list[str]) -> list[Region]: ...


class YoloeGrounder:
    """Ultralytics YOLOE, prompted with text. ``weights`` is a file name Ultralytics knows (it
    downloads it once) or a path. Region masks are returned at the image's size."""

    def __init__(
        self,
        weights: str = "yoloe-26m-seg.pt",
        conf: float = 0.15,
        imgsz: int = 1280,
        device: str = "cpu",
    ) -> None:
        try:
            ultralytics: Any = importlib.import_module("ultralytics")
        except ImportError as error:  # pragma: no cover - optional dependency
            raise RuntimeError(
                "YoloeGrounder needs the optional package ultralytics (AGPL-3.0):"
                " pip install ultralytics"
            ) from error
        self.weights = weights
        self.model = ultralytics.YOLOE(weights)
        self.conf = conf
        self.imgsz = imgsz
        self.device = device
        self._names: list[str] | None = None
        #: Seconds of the last call, for reports.
        self.last_seconds = 0.0

    def ground(self, rgb: Any, names: list[str]) -> list[Region]:
        if names != self._names:
            self.model.set_classes(list(names))
            self._names = list(names)
        started = time.perf_counter()
        bgr = np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1])
        result = self.model.predict(
            bgr, imgsz=self.imgsz, conf=self.conf, device=self.device, verbose=False
        )[0]
        self.last_seconds = time.perf_counter() - started
        height, width = bgr.shape[:2]
        regions: list[Region] = []
        if result.boxes is None or len(result.boxes) == 0:
            return regions
        masks = None
        if result.masks is not None:
            masks = result.masks.data.cpu().numpy()
        for i, (box, cls, score) in enumerate(
            zip(
                result.boxes.xyxy.tolist(),
                result.boxes.cls.tolist(),
                result.boxes.conf.tolist(),
                strict=True,
            )
        ):
            x0, y0, x1, y1 = (int(round(v)) for v in box)
            if masks is not None:
                mask = cv2.resize(
                    masks[i].astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST
                ).astype(bool)
            else:
                mask = np.zeros((height, width), bool)
                mask[y0:y1, x0:x1] = True
            regions.append(Region(names[int(cls)], float(score), (x0, y0, x1, y1), mask))
        return sorted(regions, key=lambda r: -r.score)


class JagGrounder:
    """Jag (Qwen3.5-0.8B with a box head, Apache 2.0): one picture and one phrase in, one box
    out. It runs in its own process (``python -m uzumaki.perception.jag_server``, which needs
    Jag's own requirements); this client sends it the picture. Jag always answers with a box,
    even when nothing in the picture fits the phrase. The box is a rectangle, so
    ``boxes_only`` asks the caller to cut the object out of it with depth (``box_mask``)."""

    boxes_only = True

    def __init__(self, base_url: str = "http://127.0.0.1:8090", timeout_s: float = 600.0):
        self.url = base_url.rstrip("/") + "/ground"
        self.timeout_s = timeout_s
        #: Seconds of the last call, for reports.
        self.last_seconds = 0.0

    def phrase(self, names: list[str]) -> str:
        return names[0] if names[0].startswith("the ") else f"the {names[0]}"

    def ground(self, rgb: Any, names: list[str]) -> list[Region]:
        import base64
        import json
        import urllib.request

        ok, png = cv2.imencode(".png", np.ascontiguousarray(np.asarray(rgb)[:, :, ::-1]))
        if not ok:
            raise RuntimeError("could not encode the picture")
        payload = {
            "image": base64.b64encode(png.tobytes()).decode(),
            "expression": self.phrase(names),
        }
        http = urllib.request.Request(
            self.url, json.dumps(payload).encode(), {"Content-Type": "application/json"}
        )
        started = time.perf_counter()
        with urllib.request.urlopen(http, timeout=self.timeout_s) as response:
            answer = json.load(response)
        self.last_seconds = time.perf_counter() - started
        height, width = np.asarray(rgb).shape[:2]
        x0, y0, x1, y1 = (int(round(v)) for v in answer["box"])
        x0, x1 = max(0, x0), min(width - 1, x1)
        y0, y1 = max(0, y0), min(height - 1, y1)
        if x1 <= x0 or y1 <= y0:
            return []
        mask = np.zeros((height, width), bool)
        mask[y0 : y1 + 1, x0 : x1 + 1] = True
        return [Region(names[0], 1.0, (x0, y0, x1, y1), mask)]


#: A point this far (m) above the surface under a box belongs to the object, not the surface.
ABOVE_SURFACE_M = 0.008


def box_mask(region: Region, points: Any, layers: list[tuple[float, float]]) -> Region | None:
    """Cut the object out of a box region with depth: the pixels whose points stand above the
    surface under the box, and of those the connected patch at the box's centre (or the largest,
    when the centre is on none). A neighbour that reaches into the box is left out when it does
    not touch that patch in the picture."""
    x0, y0, x1, y1 = region.box
    patch = np.asarray(points)[y0 : y1 + 1, x0 : x1 + 1]
    z = patch[..., 2]
    finite = np.isfinite(z)
    if not finite.any() or not layers:
        return None
    heights = np.array([h for h, _ in layers])
    counts = [int(np.count_nonzero(finite & (np.abs(z - h) < 0.01))) for h in heights]
    # The surface under the object is the lowest one the box shows a fair share of (a layer
    # higher up can be the tops of objects, which a support-layer fit also finds).
    enough = [h for h, c in zip(heights, counts, strict=True) if c >= 0.03 * finite.sum()]
    support = float(min(enough)) if enough else float(np.nanmin(z))
    above = finite & (z > support + ABOVE_SURFACE_M)
    opened: Any = cv2.morphologyEx(
        above.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)
    )
    count, labels_raw = cv2.connectedComponents(opened)
    labels: Any = np.asarray(labels_raw, dtype=np.int64)
    if count <= 1:
        return None
    cy, cx = (y1 - y0) // 2, (x1 - x0) // 2
    label = int(labels[cy, cx])
    if label == 0:
        sizes = np.bincount(labels.ravel())[1:]
        label = int(np.argmax(sizes)) + 1
    mask = np.zeros(np.asarray(points).shape[:2], bool)
    mask[y0 : y1 + 1, x0 : x1 + 1] = labels == label
    return dataclasses.replace(region, mask=mask)


def point_image(depth: Any, intrinsics: Intrinsics, pose: CameraPose) -> Any:
    """Room-frame point (H, W, 3) of every pixel of a depth image (NaN where depth is invalid),
    so that a mask on the pixel-aligned colour image selects 3D points directly."""
    depth = np.asarray(depth, dtype=np.float32)
    rows, cols = np.mgrid[0 : depth.shape[0], 0 : depth.shape[1]]
    valid = np.isfinite(depth) & (depth > 0)
    z = np.where(valid, depth, np.nan)
    cx, cy = intrinsics.centre
    f = intrinsics.focal_px
    camera = np.stack([(cols - cx) / f * z, -(rows - cy) / f * z, -z], axis=-1)
    return pose.to_room(camera.reshape(-1, 3)).reshape(depth.shape[0], depth.shape[1], 3)


def surfaces(points: Any, floor_z_m: float | None = None) -> list[tuple[float, float]]:
    """Support surfaces (height, noise) in a cloud of room points, the floor left out."""
    points = np.asarray(points, float).reshape(-1, 3)
    points = points[np.all(np.isfinite(points), axis=1)]
    layers = support_layers(points)
    if floor_z_m is not None:
        layers = [(h, s) for h, s in layers if abs(h - floor_z_m) >= 0.05]
    return layers


#: The ring around a mask that shows the surface it stands on (pixels), and the share of the
#: ring's points that must lie on a layer for it to count as that surface.
RING_PX = 12
RING_GAP_PX = 6
RING_SHARE = 0.2


def _support_around(
    mask: Any, points: Any, below: list[tuple[float, float]]
) -> tuple[float, float]:
    """The surface an object stands on: of the layers just below it, the highest that the
    picture also shows around it. A close-up of several fruits finds their tops as a layer too,
    but that layer is not around the fruit's own outline (the table is)."""

    def grown(px: int) -> Any:
        kernel = np.ones((2 * px + 1,) * 2, np.uint8)
        return cv2.dilate(mask.astype(np.uint8), kernel).astype(bool)

    # A gap first: the mask's own rim can miss the object's lower sides.
    ring = grown(RING_GAP_PX + RING_PX) & ~grown(RING_GAP_PX)
    z = np.asarray(points)[ring][:, 2]
    z = z[np.isfinite(z)]
    for height, sigma in sorted(below, reverse=True):
        if len(z) and np.count_nonzero(np.abs(z - height) < 0.01) >= RING_SHARE * len(z):
            return height, sigma
    return max(below)


def locate(
    region: Region,
    points: Any,
    layers: list[tuple[float, float]],
) -> NamedDetection | None:
    """Measure the object under ``region``'s mask from the pixel-aligned ``points`` (H, W, 3):
    the surface it stands on (the nearest of ``layers`` below it), its top, centre, footprint
    and height. ``None`` when too few valid points lie under the mask."""
    mask = np.asarray(region.mask, bool)
    if MASK_ERODE_PX > 0:
        kernel = np.ones((2 * MASK_ERODE_PX + 1,) * 2, np.uint8)
        eroded = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
        if np.count_nonzero(eroded) >= MIN_POINTS:
            mask = eroded
    chosen = np.asarray(points)[mask]
    chosen = chosen[np.all(np.isfinite(chosen), axis=1)]
    if len(chosen) < MIN_POINTS:
        return None
    low = float(np.percentile(chosen[:, 2], 5))
    below = [(h, s) for h, s in layers if low - SUPPORT_BELOW_M <= h <= low + 0.01]
    if not below:
        return None
    support_z, sigma = _support_around(np.asarray(region.mask, bool), points, below)
    above = chosen[chosen[:, 2] > support_z + max(ABOVE_SURFACE_M, 2.5 * sigma)]
    if len(above) < MIN_POINTS:
        return None
    top = float(np.percentile(above[:, 2], 97))
    height = top - support_z
    outline = above[above[:, 2] > support_z + OUTLINE_SHARE * height]
    if len(outline) < 5:
        outline = above
    _, _, angle = cv2.minAreaRect(outline[:, :2].astype(np.float32))
    yaw = (angle + 45.0) % 90.0 - 45.0
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    axes = np.array([[c, s], [-s, c]])
    local = outline[:, :2] @ axes.T
    lo = np.percentile(local, EXTENT_TRIM, axis=0)
    hi = np.percentile(local, 100 - EXTENT_TRIM, axis=0)
    centre = ((lo + hi) / 2) @ axes
    sides = hi - lo
    return NamedDetection(
        x_m=float(centre[0]),
        y_m=float(centre[1]),
        yaw_deg=float(yaw),
        width_m=float(sides.min()),
        length_m=float(sides.max()),
        height_m=height,
        top_z_m=top,
        support_z_m=support_z,
        points=len(above),
        bottom_z_m=float(np.percentile(chosen[:, 2], 3)),
        name=region.name,
        score=region.score,
        pixel_box=region.box,
    )


def default_weights_dir() -> Path:
    """Where downloaded grounding weights are kept (not in the repository)."""
    return Path.home() / ".cache" / "uzumaki" / "grounding"


# ---------------------------------------------------------------------------------- naming crops
#: Close-up tiles for a chat model: side (px), label band (px), and how much wider than the
#: object's pixel box a tile is cut.
TILE_PX = 160
TILE_LABEL_PX = 30
TILE_MARGIN = 1.6


def contact_sheet(rgb: Any, boxes: list[tuple[int, int, int, int]]) -> Any:
    """Numbered close-ups (1, 2, ...) of ``boxes`` in one RGB image, side by side."""
    image = np.asarray(rgb)
    tiles = []
    for number, (x0, y0, x1, y1) in enumerate(boxes, start=1):
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        half = max(x1 - x0, y1 - y0, 8) * TILE_MARGIN / 2
        top, bottom = int(max(cy - half, 0)), int(min(cy + half, image.shape[0]))
        left, right = int(max(cx - half, 0)), int(min(cx + half, image.shape[1]))
        crop = cv2.resize(
            image[top:bottom, left:right], (TILE_PX, TILE_PX), interpolation=cv2.INTER_CUBIC
        )
        tile = np.full((TILE_PX + TILE_LABEL_PX, TILE_PX, 3), 255, np.uint8)
        tile[TILE_LABEL_PX:] = crop
        cv2.putText(
            tile, str(number), (TILE_PX // 2 - 10, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2
        )
        tiles.append(tile)
    return np.hstack(tiles) if tiles else np.zeros((TILE_PX, TILE_PX, 3), np.uint8)


class ChatNamer:
    """Names close-ups with a vision chat model on an OpenAI-compatible server (for example
    Gemma 4 E2B on ``llama-server``), the answer constrained by a JSON schema to the vocabulary.
    The model only names; positions come from the depth camera.

    By default all close-ups go in one numbered contact sheet, one call. ``one_at_a_time`` asks
    about each in a call of its own instead: in the fruit test that was about four times slower
    on the CPU and no more accurate (Gemma 4 E2B sometimes swaps names between numbers on a
    sheet, and misnames single close-ups about as often)."""

    def __init__(
        self,
        base_url: str,
        model: str = "gemma",
        timeout_s: float = 600.0,
        one_at_a_time: bool = False,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.timeout_s = timeout_s
        self.one_at_a_time = one_at_a_time
        self.last_seconds = 0.0
        self.last_usage: dict[str, Any] = {}

    def name(
        self, rgb: Any, boxes: list[tuple[int, int, int, int]], vocabulary: list[str]
    ) -> list[str]:
        if not self.one_at_a_time or len(boxes) <= 1:
            return self._name_sheet(rgb, boxes, vocabulary)
        started = time.perf_counter()
        names = [self._name_sheet(rgb, [box], vocabulary)[0] for box in boxes]
        self.last_seconds = time.perf_counter() - started
        return names

    def pick(self, rgb: Any, boxes: list[tuple[int, int, int, int]], word: str) -> int | None:
        """Which of the numbered close-ups shows ``word``: its index, or ``None`` for none. One
        call, all close-ups side by side, so the model compares them instead of naming each."""
        import base64
        import json
        import urllib.request

        if not boxes:
            return None
        sheet = contact_sheet(rgb, boxes)
        ok, jpeg = cv2.imencode(".jpg", np.ascontiguousarray(sheet[:, :, ::-1]))
        if not ok:
            raise RuntimeError("could not encode the contact sheet")
        schema = {
            "type": "object",
            "properties": {
                "number": {"type": "integer", "enum": list(range(len(boxes) + 1))},
            },
            "required": ["number"],
        }
        prompt = (
            f"The picture shows {len(boxes)} numbered close-ups of things on a table. Which number"
            f" is the {word}? Answer 0 if none of them is."
        )
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,"
                                + base64.b64encode(jpeg.tobytes()).decode()
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 20,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "pick", "schema": schema},
            },
        }
        request = urllib.request.Request(
            self.url,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json", "User-Agent": "uzumaki-perception/1.0"},
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            body = json.load(response)
        self.last_seconds = time.perf_counter() - started
        try:
            number = int(json.loads(body["choices"][0]["message"]["content"])["number"])
        except (KeyError, ValueError, TypeError):
            return None
        return number - 1 if 1 <= number <= len(boxes) else None

    def _name_sheet(
        self, rgb: Any, boxes: list[tuple[int, int, int, int]], vocabulary: list[str]
    ) -> list[str]:
        import base64
        import json
        import urllib.request

        if not boxes:
            return []
        sheet = contact_sheet(rgb, boxes)
        ok, jpeg = cv2.imencode(".jpg", np.ascontiguousarray(sheet[:, :, ::-1]))
        if not ok:
            raise RuntimeError("could not encode the contact sheet")
        schema = {
            "type": "object",
            "properties": {
                "items": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "number": {"type": "integer"},
                            "name": {"type": "string", "enum": list(vocabulary)},
                        },
                        "required": ["number", "name"],
                    },
                }
            },
            "required": ["items"],
        }
        prompt = (
            f"The picture shows {len(boxes)} numbered close-ups of things on a table. Name each"
            f" one, choosing from: {', '.join(vocabulary)}."
            if len(boxes) > 1
            else f"The picture is a close-up of one thing on a table, numbered 1. Name it,"
            f" choosing from: {', '.join(vocabulary)}."
        )
        payload = {
            "model": self.model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/jpeg;base64,"
                                + base64.b64encode(jpeg.tobytes()).decode()
                            },
                        },
                        {"type": "text", "text": prompt},
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": 40 * len(boxes) + 40,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "names", "schema": schema},
            },
        }
        request = urllib.request.Request(
            self.url,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json", "User-Agent": "uzumaki-perception/1.0"},
        )
        started = time.perf_counter()
        with urllib.request.urlopen(request, timeout=self.timeout_s) as response:
            body = json.load(response)
        self.last_seconds = time.perf_counter() - started
        self.last_usage = body.get("usage", {})
        content = body["choices"][0]["message"]["content"]
        names = ["" for _ in boxes]
        try:
            for item in json.loads(content).get("items", []):
                index = int(item.get("number", 0)) - 1
                if 0 <= index < len(names) and item.get("name") in vocabulary:
                    names[index] = str(item["name"])
        except (ValueError, AttributeError):
            pass
        return names


def pixel_box(
    detection: Detection, intrinsics: Intrinsics, pose: CameraPose
) -> tuple[int, int, int, int] | None:
    """The image box (x0, y0, x1, y1) of a 3D detection's footprint box, from the support to its
    top; ``None`` when it is not in front of the camera."""
    from uzumaki.perception.geometry import project

    c, s = math.cos(math.radians(detection.yaw_deg)), math.sin(math.radians(detection.yaw_deg))
    corners = []
    for u in (-0.5, 0.5):
        for v in (-0.5, 0.5):
            dx = u * detection.width_m * c - v * detection.length_m * s
            dy = u * detection.width_m * s + v * detection.length_m * c
            for z in (detection.support_z_m, detection.top_z_m):
                corners.append((detection.x_m + dx, detection.y_m + dy, z))
    cols, rows, depth = project(np.array(corners), intrinsics, pose)
    if np.any(depth <= 0) or not np.all(np.isfinite(cols)):
        return None
    return (
        int(max(cols.min(), 0)),
        int(max(rows.min(), 0)),
        int(min(cols.max(), intrinsics.width - 1)),
        int(min(rows.max(), intrinsics.height - 1)),
    )
