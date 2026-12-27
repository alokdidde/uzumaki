"""Fruit test: which method names the fruit the robot's cameras see, and finds the one asked for?

For each layout (``apart``, ``touching``) and each viewpoint (the head camera from the start pose,
about a metre away, and from the work station at table ``a``) the robot takes one look with its
head stereo camera, and every method names what it sees:

- **YOLOE-26 (s, m, l)**: text-prompted segmentation with the kitchen vocabulary; each region's
  mask picks its 3D points (``uzumaki.perception.grounding``).
- **3D clusters + Gemma**: the geometric finder's objects (``uzumaki.perception.objects``, no
  colour) are cut out of the colour image as numbered close-ups and a vision chat model (Gemma 4
  E2B on ``llama-server``) names each.
- **YOLOE masks + Gemma**: YOLOE's regions (whatever name it gave) as the close-ups, named by Gemma.
- **YOLOE masks + 3D clusters + Gemma**: as above, plus every 3D cluster no YOLOE region covers
  (what ``NamedEye`` does with a namer, and what the fetch run uses).

Scoring (the only place the true fruit positions are read): a fruit is *named right* when the
method's object nearest to it (within ``MATCH_M``) carries its name, and *found* when the object
the method would fetch for its name (the best-scored one so named) lies within ``MATCH_M`` of it.

``python -m uzumaki.sim.fruit_compare --base-url http://127.0.0.1:8080/v1 --out build/fruit``
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import resource
import statistics
import time
from pathlib import Path
from typing import Any

import numpy as np

from uzumaki.fetch_env import station
from uzumaki.perception.grounding import ChatNamer, YoloeGrounder, pixel_box
from uzumaki.sim.fruit import LAYOUTS, VOCABULARY, FruitScene, _fruit_body, new_fruit_world

MATCH_M = 0.04
#: ``head``: the head camera from the start pose, about a metre away. ``wrist``: at the work
#: station, the arm holds the wrist camera 0.3 m above the middle of the fruit.
VIEWS = ("head", "wrist")
FRUIT_WORDS = [word for word in VOCABULARY if word not in ("cup", "bowl", "box")]


def shuffled(
    fruits: tuple[tuple[str, float, float, float], ...], seed: str
) -> tuple[tuple[str, float, float, float], ...]:
    """The same places with the fruits swapped around and turned (seeded)."""
    # A hash of the whole seed text (the first bytes alone are the same for every shuffle).
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(seed.encode()).digest()[:8], "little")
    )
    names = [f[0] for f in fruits]
    order = rng.permutation(len(names))
    return tuple(
        (names[int(i)], x, y, float(rng.uniform(0, 360)))
        for i, (_, x, y, _) in zip(order, fruits, strict=True)
    )


def _truth(world: Any, scene: Any) -> dict[str, tuple[float, float]]:
    out = {}
    for name, *_ in scene.fruits:
        body = world.model.body(_fruit_body(name, scene.wanted))
        adr = world.model.jnt_qposadr[body.jntadr[0]]
        out[name] = (float(world.data.qpos[adr]), float(world.data.qpos[adr + 1]))
    return out


def _dedupe(items: list[dict[str, Any]], within_m: float = 0.02) -> list[dict[str, Any]]:
    """One object per place: the best-scored of the items within ``within_m`` of each other."""
    kept: list[dict[str, Any]] = []
    for item in sorted(items, key=lambda d: -d.get("score", 0.0)):
        if all(math.hypot(item["x_m"] - k["x_m"], item["y_m"] - k["y_m"]) > within_m for k in kept):
            kept.append(item)
    return kept


def score(items: list[dict[str, Any]], truth: dict[str, tuple[float, float]]) -> dict[str, Any]:
    """``items``: the method's objects (x_m, y_m, name, score)."""
    named: dict[str, str | None] = {}
    errors = []
    for fruit, (tx, ty) in truth.items():
        near = [i for i in items if math.hypot(i["x_m"] - tx, i["y_m"] - ty) <= MATCH_M]
        if not near:
            named[fruit] = None
            continue
        best = min(near, key=lambda i: math.hypot(i["x_m"] - tx, i["y_m"] - ty))
        named[fruit] = best["name"]
        errors.append(math.hypot(best["x_m"] - tx, best["y_m"] - ty))
    found: dict[str, bool] = {}
    for fruit, (tx, ty) in truth.items():
        candidates = sorted(
            (i for i in items if i["name"] == fruit), key=lambda i: -i.get("score", 0.0)
        )
        found[fruit] = bool(candidates) and (
            math.hypot(candidates[0]["x_m"] - tx, candidates[0]["y_m"] - ty) <= MATCH_M
        )
    return {
        "named": named,
        "named_right": sum(named[f] == f for f in truth),
        "found": found,
        "found_right": sum(found.values()),
        "fruits": len(truth),
        "position_error_mm": [round(e * 1000, 1) for e in errors],
    }


def _close(world: Any) -> None:
    """Free a world's offscreen renderers before the next world makes its own (OSMesa returned
    broken depth images when several worlds' renderers were alive at once)."""
    import gc

    for sensor in world.sensors.values():
        sensor.renderer.close()
    for renderer in world.eye._renderers.values():
        renderer.close()
    gc.collect()


def _rss_mib(pid: int | None = None) -> float:
    if pid is None:
        return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    try:
        for line in Path(f"/proc/{pid}/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    except OSError:
        pass
    return math.nan


def _server_pid() -> int | None:
    for entry in Path("/proc").iterdir():
        if entry.name.isdigit():
            try:
                argv0 = (entry / "cmdline").read_bytes().split(b"\0")[0]
                if argv0.endswith(b"llama-server"):
                    return int(entry.name)
            except OSError:
                continue
    return None


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--assets", type=Path, default=None, help="TidyBot asset cache")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--weights", default="yoloe-26s-seg.pt,yoloe-26m-seg.pt,yoloe-26l-seg.pt")
    parser.add_argument("--layouts", default=",".join(LAYOUTS))
    parser.add_argument("--no-gemma", action="store_true")
    parser.add_argument(
        "--shuffles", type=int, default=0, help="also this many seeded shuffles of each layout"
    )
    parser.add_argument("--out", type=Path, default=Path("build/fruit"))
    options = parser.parse_args(argv)
    from uzumaki.sim.tidybot import RIG

    assets = options.assets or RIG.assets.verify()
    options.out.mkdir(parents=True, exist_ok=True)
    grounders = {w: YoloeGrounder(w) for w in options.weights.split(",")}
    namer = None if options.no_gemma else ChatNamer(options.base_url)
    first = next(iter(grounders.values()))
    rows: list[dict[str, Any]] = []
    scenes = []
    for layout in options.layouts.split(","):
        scenes.append((layout, LAYOUTS[layout]))
        for k in range(options.shuffles):
            scenes.append((f"{layout}-s{k + 1}", shuffled(LAYOUTS[layout], f"{layout}:{k + 1}")))
    for layout, fruits in scenes:
        scene = FruitScene(layout, fruits, "orange")
        world, _, _, packed_scene = new_fruit_world(scene, assets, first)
        for view in VIEWS:
            camera = "scene"
            if view == "wrist":
                x, y, heading = station(0.0, -0.08) or (0.0, -0.52, 90.0)
                world._drive(np.array([x, y, math.radians(heading)]))
                pose = world._wrist_look_pose(0.0, -0.04, 0.0)
                if pose is None:
                    raise RuntimeError("no wrist look pose over the fruit")
                world._move(pose, 1.5, grip=world.rig.grip_open)
                camera = "wrist"
            truth = _truth(world, packed_scene)
            for weights, grounder in grounders.items():
                world.eye.grounder = grounder
                world.eye.wanted = "orange"
                look = world._look(camera)
                named = _dedupe(look.notes["named"])
                rows.append(
                    {
                        "layout": layout,
                        "view": view,
                        "method": f"YOLOE-{weights.split('-')[1]}",
                        "seconds": look.notes["grounding_s"],
                        **score(named, truth),
                        "objects": named,
                    }
                )
                if namer is not None and weights == options.weights.split(",")[1 % len(grounders)]:
                    boxes = [tuple(d["pixel_box"]) for d in named]
                    names = namer.name(look.frame.colour, boxes, FRUIT_WORDS)
                    items = [dict(d, name=n, score=1.0) for d, n in zip(named, names, strict=True)]
                    rows.append(
                        {
                            "layout": layout,
                            "view": view,
                            "method": f"YOLOE-{weights.split('-')[1]} masks + Gemma",
                            "seconds": round(look.notes["grounding_s"] + namer.last_seconds, 2),
                            **score(items, truth),
                            "objects": items,
                        }
                    )
                if namer is not None and weights == options.weights.split(",")[1 % len(grounders)]:
                    world.eye.namer = namer
                    hybrid = world._look(camera)
                    world.eye.namer = None
                    items = hybrid.notes["named"]
                    rows.append(
                        {
                            "layout": layout,
                            "view": view,
                            "method": f"YOLOE-{weights.split('-')[1]} masks + 3D clusters + Gemma",
                            "seconds": round(
                                hybrid.notes["grounding_s"] + hybrid.notes["naming_s"], 2
                            ),
                            "from_clusters": hybrid.notes["from_clusters"],
                            **score(items, truth),
                            "objects": items,
                        }
                    )
                if world.eye.grounder is first and namer is not None:
                    mount = world.mounts[camera]
                    clusters = world.eye.finder.find(look.points)
                    boxes, kept = [], []
                    for cluster in clusters:
                        box = pixel_box(cluster, mount.intrinsics, look.pose)
                        if box is not None:
                            boxes.append(box)
                            kept.append(cluster)
                    started = time.perf_counter()
                    names = namer.name(look.frame.colour, boxes, FRUIT_WORDS)
                    items = [
                        {**c.as_dict(), "name": n, "score": 1.0, "pixel_box": list(b)}
                        for c, n, b in zip(kept, names, boxes, strict=True)
                    ]
                    rows.append(
                        {
                            "layout": layout,
                            "view": view,
                            "method": "3D clusters + Gemma",
                            "seconds": round(time.perf_counter() - started, 2),
                            "clusters": len(kept),
                            **score(items, truth),
                            "objects": items,
                        }
                    )
                    _save_sheet(options.out / f"{layout}-{view}-clusters.jpg", look, boxes, names)
                if namer is not None and weights == options.weights.split(",")[1 % len(grounders)]:
                    # Gemma picks the one asked for among YOLOE's regions (one call per name).
                    boxes = [tuple(d["pixel_box"]) for d in named]
                    started = time.perf_counter()
                    items = []
                    for fruit in truth:
                        index = namer.pick(look.frame.colour, boxes, fruit)
                        if index is not None:
                            items.append(dict(named[index], name=fruit, score=1.0))
                    rows.append(
                        {
                            "layout": layout,
                            "view": view,
                            "method": f"YOLOE-{weights.split('-')[1]} masks, Gemma picks the one"
                            " asked for",
                            "seconds": round(
                                look.notes["grounding_s"]
                                + (time.perf_counter() - started) / max(len(truth), 1),
                                2,
                            ),
                            **score(items, truth),
                            "objects": items,
                        }
                    )
                _save_overlay(options.out / f"{layout}-{view}-{weights}.jpg", look, named)
            del truth
        _close(world)
    memory = {
        "this_process_peak_rss_mib": round(_rss_mib(), 1),
        "llama_server_rss_mib": round(_rss_mib(_server_pid()), 1) if _server_pid() else None,
        "yoloe_parameters_m": {
            w: round(sum(p.numel() for p in g.model.model.parameters()) / 1e6, 1)
            for w, g in grounders.items()
        },
    }
    report = {"rows": rows, "memory": memory, "match_m": MATCH_M, "cpu_threads": os.cpu_count()}
    (options.out / "fruit-compare.json").write_text(json.dumps(report, indent=1, default=str))
    (options.out / "fruit-compare.md").write_text(summary(report))
    print(summary(report))
    return 0


def summary(report: dict[str, Any]) -> str:
    totals: dict[tuple[str, str, str], list[float]] = {}
    for row in report["rows"]:
        key = (row["layout"].split("-")[0], row["view"], row["method"])
        total = totals.setdefault(key, [0, 0, 0, 0, 0.0])
        total[0] += row["named_right"]
        total[1] += row["found_right"]
        total[2] += row["fruits"]
        total[3] += 1
        total[4] += float(row["seconds"])
    lines = [
        "| layout | view | method | named right | found when asked | scenes | mean seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for (layout, view, method), (named, found, fruits, count, seconds) in sorted(totals.items()):
        lines.append(
            f"| {layout} | {view} | {method} | {named}/{fruits} ({100 * named / fruits:.0f}%)"
            f" | {found}/{fruits} ({100 * found / fruits:.0f}%) | {count} | {seconds / count:.1f} |"
        )
    lines += ["", "Per scene:", ""]
    lines += [
        "| layout | view | method | named right | found when asked | median position error"
        " | seconds |",
        "|---|---|---|---|---|---|---|",
    ]
    for row in report["rows"]:
        errors = row["position_error_mm"]
        median = f"{statistics.median(errors):.0f} mm" if errors else "-"
        lines.append(
            f"| {row['layout']} | {row['view']} | {row['method']}"
            f" | {row['named_right']}/{row['fruits']} | {row['found_right']}/{row['fruits']}"
            f" | {median} | {row['seconds']} |"
        )
    lines.append("")
    lines.append(f"Memory: {json.dumps(report['memory'])}")
    return "\n".join(lines)


def _save_overlay(path: Path, look: Any, items: list[dict[str, Any]]) -> None:
    import cv2

    image = np.ascontiguousarray(look.frame.colour[:, :, ::-1].copy())
    for item in items:
        x0, y0, x1, y1 = item["pixel_box"]
        cv2.rectangle(image, (x0, y0), (x1, y1), (60, 220, 60), 1)
        cv2.putText(
            image,
            f"{item['name']} {item.get('score', 0):.2f}",
            (x0, max(y0 - 4, 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.4,
            (60, 220, 60),
            1,
        )
    cv2.imwrite(str(path), image)


def _save_sheet(path: Path, look: Any, boxes: list[Any], names: list[str]) -> None:
    import cv2

    from uzumaki.perception.grounding import contact_sheet

    sheet = contact_sheet(look.frame.colour, boxes)
    for i, name in enumerate(names):
        cv2.putText(
            sheet, name, (i * 160 + 4, 185), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1
        )
    cv2.imwrite(str(path), np.ascontiguousarray(sheet[:, :, ::-1]))


if __name__ == "__main__":
    raise SystemExit(main())
