"""An ordinary camera finder for drawer handles, for the rules that Mushin must beat.

It works on the picture alone: balance the colours (grey world), mark pixels by colour name,
group them into blobs and keep the bar-shaped ones (much wider than tall). Then it labels each
bar's size (longest, shortest), level (top or bottom in a stack) and side (left or right
chest) from where it sits in the picture, so a request's words can be matched to it.

It is deliberately ordinary: no learning, thresholds set on practice scenes only. It knows the
names of common colours, the new ones included, as any off-the-shelf finder would.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from uzumaki_skills.mushin_eval.words import Constraints, matching, size_labels

#: Hue (degrees) of each colour name.
HUES = {
    "red": 2.0,
    "orange": 32.0,
    "yellow": 52.0,
    "green": 134.0,
    "blue": 224.0,
    "purple": 274.0,
}
HUE_TOLERANCE = 22.0
MIN_SATURATION = 0.5
MIN_VALUE = 0.18
#: Grey: low saturation, middle brightness.
GREY_SATURATION = 0.12
GREY_VALUE = (0.55, 0.98)
#: A grey bar must also be this thick (pixels) and fill this much of its box: thin grey lines
#: (table edges) and posts are not handles.
GREY_THICKNESS_PX = (3, 12)
GREY_FILL = 0.5
GREY_MIN_PX = 15
#: A bar is at least this many pixels wide and this many times wider than tall.
MIN_BAR_PX = 14
MIN_ELONGATION = 2.2
MIN_PIXELS = 8
#: Bars whose centres are closer than this (fraction of the width) sit in one chest.
COLUMN_GAP = 0.08
#: Sizes within this fraction of the longest bar count as alike.
SIZE_TOLERANCE = 0.06


@dataclass(frozen=True)
class Bar:
    colour: str
    u: float
    v: float
    length_px: float
    height_px: float
    pixels: int
    size: str | None = None
    level: str | None = None
    side: str | None = None

    def words(self) -> dict[str, Any]:
        return {"colour": self.colour, "size": self.size, "level": self.level, "side": self.side}


def hsv(image: Any) -> tuple[Any, Any, Any]:
    """Hue (degrees), saturation and value of a grey-world balanced RGB uint8 image."""
    rgb = image.astype(np.float32) / 255.0
    means = rgb.reshape(-1, 3).mean(axis=0)
    if float(means.min()) > 0.02:
        rgb = np.clip(rgb * (means.mean() / means), 0.0, 1.0)
    top = rgb.max(axis=2)
    low = rgb.min(axis=2)
    span = top - low
    sat = np.where(top > 0, span / np.maximum(top, 1e-6), 0.0)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    safe = np.maximum(span, 1e-6)
    hue = np.where(
        top == r,
        ((g - b) / safe) % 6.0,
        np.where(top == g, (b - r) / safe + 2.0, (r - g) / safe + 4.0),
    )
    return hue * 60.0, sat, top


def _blobs(mask: Any) -> list[tuple[Any, Any]]:
    """Connected groups (4-neighbour) of a boolean mask, as (rows, cols) arrays."""
    seen = np.zeros_like(mask, dtype=bool)
    height, width = mask.shape
    out = []
    for r0, c0 in zip(*np.nonzero(mask), strict=True):
        if seen[r0, c0]:
            continue
        stack = [(int(r0), int(c0))]
        seen[r0, c0] = True
        rows, cols = [], []
        while stack:
            r, c = stack.pop()
            rows.append(r)
            cols.append(c)
            for rr, cc in ((r + 1, c), (r - 1, c), (r, c + 1), (r, c - 1)):
                if 0 <= rr < height and 0 <= cc < width and mask[rr, cc] and not seen[rr, cc]:
                    seen[rr, cc] = True
                    stack.append((rr, cc))
        out.append((np.array(rows), np.array(cols)))
    return out


def _masks(image: Any) -> dict[str, Any]:
    """Each pixel goes to the nearest colour name's hue, if near enough."""
    hue, sat, val = hsv(image)
    names = list(HUES)
    gaps = np.stack([np.abs((hue - HUES[name] + 180.0) % 360.0 - 180.0) for name in names], axis=-1)
    nearest_hue = gaps.argmin(axis=-1)
    coloured = (sat >= MIN_SATURATION) & (val >= MIN_VALUE) & (gaps.min(axis=-1) <= HUE_TOLERANCE)
    masks = {name: coloured & (nearest_hue == k) for k, name in enumerate(names)}
    masks["grey"] = (sat <= GREY_SATURATION) & (val >= GREY_VALUE[0]) & (val <= GREY_VALUE[1])
    return masks


def find_bars(image: Any, grey: bool = False) -> list[Bar]:
    """Every handle-shaped bar in the picture, labelled by size, level and side. Grey bars are
    looked for only when ``grey`` is set (grey is everywhere in a room)."""
    height, width = image.shape[:2]
    bars: list[Bar] = []
    for name, mask in _masks(image).items():
        if name == "grey" and not grey:
            continue
        for rows, cols in _blobs(mask):
            if rows.size < MIN_PIXELS:
                continue
            if (
                rows.min() <= 1
                or cols.min() <= 1
                or rows.max() >= height - 2
                or cols.max() >= width - 2
            ):
                continue  # cut by the picture's edge: not a whole handle
            long_px = float(cols.max() - cols.min() + 1)
            tall_px = float(rows.max() - rows.min() + 1)
            if long_px < MIN_BAR_PX or long_px < MIN_ELONGATION * tall_px:
                continue
            if name == "grey" and (
                not GREY_THICKNESS_PX[0] <= tall_px <= GREY_THICKNESS_PX[1]
                or rows.size < GREY_FILL * long_px * tall_px
                or long_px < GREY_MIN_PX
            ):
                continue
            bars.append(
                Bar(
                    colour=name,
                    u=round(float(cols.mean() + 0.5) / width, 4),
                    v=round(float(rows.mean() + 0.5) / height, 4),
                    length_px=long_px,
                    height_px=tall_px,
                    pixels=int(rows.size),
                )
            )
    return label(_merge(bars))


def _merge(bars: list[Bar]) -> list[Bar]:
    """One bar for blobs that overlap side to side and almost touch up and down: a highlight
    can split a bar in two, or tint part of it toward the next colour name. The colour with
    the most pixels names the bar."""
    merged: list[Bar] = []
    for bar in sorted(bars, key=lambda b: -b.pixels):
        for k, kept in enumerate(merged):
            half = (kept.length_px + bar.length_px) / 4 / 320
            if abs(kept.u - bar.u) <= half and abs(kept.v - bar.v) <= 0.022:
                total = kept.pixels + bar.pixels
                merged[k] = Bar(
                    colour=kept.colour,
                    u=round((kept.u * kept.pixels + bar.u * bar.pixels) / total, 4),
                    v=round((kept.v * kept.pixels + bar.v * bar.pixels) / total, 4),
                    length_px=max(kept.length_px, bar.length_px),
                    height_px=kept.height_px + bar.height_px,
                    pixels=total,
                )
                break
        else:
            merged.append(bar)
    return merged


def label(bars: Sequence[Bar]) -> list[Bar]:
    """Size, level and side of each bar, from where they sit relative to each other."""
    if not bars:
        return []
    order = sorted(range(len(bars)), key=lambda k: bars[k].u)
    columns: list[list[int]] = []
    for k in order:
        if columns and bars[k].u - bars[columns[-1][-1]].u <= COLUMN_GAP:
            columns[-1].append(k)
        else:
            columns.append([k])
    sizes = size_labels([b.length_px for b in bars], SIZE_TOLERANCE)
    out = list(bars)
    for c, column in enumerate(columns):
        side = None if len(columns) != 2 else ("left" if c == 0 else "right")
        stacked = sorted(column, key=lambda k: bars[k].v)
        for rank, k in enumerate(stacked):
            level = None
            if len(stacked) == 2:
                level = "top" if rank == 0 else "bottom"
            out[k] = Bar(**{**bars[k].__dict__, "size": sizes[k], "level": level, "side": side})
    return out


def find(image: Any, words: Constraints) -> tuple[list[Bar], list[Bar]]:
    """(the bars that fit the words, every bar seen). Grey is searched when the words name it
    or when nothing coloured is in view (a plain one-drawer room)."""
    bars = find_bars(image, grey=words.colour == "grey")
    if not bars:
        bars = find_bars(image, grey=True)
    fits = [bars[k] for k in matching(words, [b.words() for b in bars])]
    return fits, bars


def nearest(bars: Sequence[Bar], u: float, v: float, colour: str | None = None) -> Bar | None:
    """The bar closest to (u, v), of ``colour`` if given."""
    pool = [b for b in bars if colour is None or b.colour == colour]
    if not pool:
        return None
    return min(pool, key=lambda b: (b.u - u) ** 2 + (b.v - v) ** 2)
