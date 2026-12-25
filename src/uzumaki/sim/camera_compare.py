"""Given vs camera-only sensing on the same TidyBot cases, with varied looks.

Runs every case of the TidyBot case set with the rule planner in three ways: ``given`` (the
simulator's pose plus a fixed offset, as before), ``camera`` in the default room, and ``camera``
in ``--looks`` seeded random rooms (box colour, light level and direction:
``tidybot.appearance_for``). For camera runs it scores, against the true state (which the robot
never sees), every measurement the robot made: the head camera's first estimate, the wrist
camera's estimate, the measured width and height, and the finger width at contact.

    python -m uzumaki.sim.camera_compare [--looks N] [--case ID] [--out DIR]

writes ``compare.json`` (every row) and ``compare.md`` (the summary table). Needs an offscreen
OpenGL backend (``MUJOCO_GL=osmesa`` or ``egl``).
"""

from __future__ import annotations

import argparse
import json
import math
import statistics
import sys
import time
from pathlib import Path
from typing import Any

from uzumaki.baseline import correctness_failures
from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
from uzumaki.fixture_env import FETCH_PROTOCOL, PROTOCOL_TOOLS, FixtureCase
from uzumaki.registry import load_snapshot
from uzumaki.sim import tidybot
from uzumaki.sim.run import FETCH_SKILLS, run_sim_case

#: Still given by the simulator in camera mode (reported with every result).
STILL_GIVEN = (
    "floor height (the robot stands on it)",
    "target position, only when no mark on a table was seen (counted as 'instruction')",
)


def _error(look: dict[str, Any] | None, truth: tuple[float, float, float]) -> float | None:
    if look is None:
        return None
    return round(math.hypot(look["x_m"] - truth[0], look["y_m"] - truth[1]), 4)


def _row(case: FixtureCase, sensing: str, look: str, run: Any, world: Any) -> dict[str, Any]:
    verdict = run.verdict or {}
    row: dict[str, Any] = {
        "case_id": case.case_id,
        "sensing": sensing,
        "look": look,
        "met_expectations": not correctness_failures(case, run, model_calls=0),
        "primary": verdict.get("primary"),
        "attempts": run.report.usage["attempts"]["used"],
        "final_xy_error_m": world.final_state()["xy_error_m"],
        "box_size_m": case.box_size_m,
    }
    if sensing != "camera":
        return row
    truth = world._initial_pose  # scoring only: settled pose before anything moved
    first = next((each for each in world.looks if each.chosen is not None), None)
    row["head_error_m"] = _error(first.chosen.as_dict() if first else None, truth)
    row["head_height_error_m"] = (
        None if first is None else round(first.chosen.height_m - case.box_size_m, 4)
    )
    # Where the target and tables came from (the cameras, or the instruction as a fallback).
    row["target_source"] = getattr(world, "target_source", None)
    mark = getattr(world, "target_mark", None)
    row["target_error_m"] = (
        None
        if mark is None
        else round(math.hypot(mark.x_m - case.target_xy_m[0], mark.y_m - case.target_xy_m[1]), 4)
    )
    row["table_error_m"] = _table_error(world)
    # How far the robot's believed base pose was from the truth: after each drive (wheels only)
    # and at the end (scoring only).
    track = getattr(world, "localization", [])
    row["drive_error_m"] = max(
        (e["error_m"] for e in track if e["event"].startswith("drive")), default=None
    )
    row["base_error_m"] = max((e["error_m"] for e in track), default=None)
    row["final_base_error_m"] = track[-1]["error_m"] if track else None
    grips = []
    for grip in world.grips:
        wrist = grip.wrist_estimate
        grips.append(
            {
                "wrist_error_m": _error(wrist, truth),
                "width_error_m": None
                if grip.measured_width_m is None
                else round(grip.measured_width_m - case.box_size_m, 4),
                "height_error_m": None
                if wrist is None
                else round(wrist["height_m"] - case.box_size_m, 4),
                "opening_m": grip.opening_width_m,
                "contact_width_m": grip.contact_width_m,
                "verdict": grip.verdict,
            }
        )
    row["grips"] = grips
    return row


def _table_error(world: Any) -> float | None:
    """Worst centre error of the found tables against the room's (scoring only)."""
    from uzumaki.fetch_env import TABLES

    found = list(getattr(world, "tables", []))
    if not found:
        return None
    worst = 0.0
    for tx, ty in TABLES.values():
        worst = max(worst, min(math.hypot(t.x_m - tx, t.y_m - ty) for t in found))
    return round(worst, 4)


def _median(values: list[float | None]) -> str:
    present = [abs(v) for v in values if v is not None]
    return "-" if not present else f"{1000 * statistics.median(present):.1f} mm"


def _worst(values: list[float | None]) -> str:
    present = [abs(v) for v in values if v is not None]
    return "-" if not present else f"{1000 * max(present):.1f} mm"


def summary(rows: list[dict[str, Any]]) -> str:
    lines = [
        "| sensing | room | cases met | completed | median final error | head error "
        "(median / worst) | wrist error (median / worst) | width error (median / worst) "
        "| target mark error (median / worst) | tables (worst centre error) "
        "| base error after drives, wheels only (worst) | base error after camera "
        "corrections (median / worst) |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    groups: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in rows:
        key = (row["sensing"], "default" if row["look"] == "default" else "varied")
        groups.setdefault(key, []).append(row)
    for (sensing, look), group in groups.items():
        completed = [r for r in group if r["primary"] == "completed"]
        grips = [g for r in group for g in r.get("grips", [])]
        lines.append(
            f"| {sensing} | {look} | {sum(r['met_expectations'] for r in group)}/{len(group)} "
            f"| {len(completed)} | {_median([r['final_xy_error_m'] for r in completed])} "
            f"| {_median([r.get('head_error_m') for r in group])} / "
            f"{_worst([r.get('head_error_m') for r in group])} "
            f"| {_median([g['wrist_error_m'] for g in grips])} / "
            f"{_worst([g['wrist_error_m'] for g in grips])} "
            f"| {_median([g['width_error_m'] for g in grips])} / "
            f"{_worst([g['width_error_m'] for g in grips])} "
            f"| {_median([r.get('target_error_m') for r in group])} / "
            f"{_worst([r.get('target_error_m') for r in group])} "
            f"| {_worst([r.get('table_error_m') for r in group])} "
            f"| {_worst([r.get('drive_error_m') for r in group])} "
            f"| {_median([r.get('final_base_error_m') for r in group])} / "
            f"{_worst([r.get('final_base_error_m') for r in group])} |"
        )
    failures = [r for r in rows if not r["met_expectations"]]
    fallback = [r["case_id"] for r in rows if r.get("target_source") == "instruction"]
    lines.append("")
    lines.append(
        "Target from the instruction (no mark seen): "
        + (", ".join(sorted(set(fallback))) if fallback else "none")
        + "."
    )
    lines.append("Still given by the simulator in camera mode: " + "; ".join(STILL_GIVEN) + ".")
    if failures:
        lines.append("")
        lines.append("Cases that missed their expectations:")
        for row in failures:
            verdicts = "; ".join(g["verdict"] for g in row.get("grips", []) if g["verdict"])
            lines.append(
                f"- {row['case_id']} ({row['sensing']}, room {row['look']}): {row['primary']}"
                + (f" ({verdicts})" if verdicts else "")
            )
    return "\n".join(lines) + "\n"


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m uzumaki.sim.camera_compare")
    parser.add_argument("--looks", type=int, default=2, help="random rooms per case")
    parser.add_argument("--case", action="append", help="case ID (default: all)")
    parser.add_argument("--out", type=Path, default=Path("build/camera-compare"))
    options = parser.parse_args(argv)
    asset_dir = tidybot.RIG.assets.verify()
    cases = tidybot.load_tidybot_cases()
    if options.case:
        cases = tuple(case for case in cases if case.case_id in options.case)
    snapshot = load_snapshot(
        FETCH_SKILLS, {tool: PICK_PLACE_V1_TOOL_VERSION for tool in PROTOCOL_TOOLS[FETCH_PROTOCOL]}
    )
    options.out.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    plans: list[tuple[str, str, Any]] = [("given", "default", None), ("camera", "default", None)]
    for index in range(options.looks):
        plans.append(("camera", f"look-{index + 1}", index))
    for case in cases:
        for sensing, look, seed in plans:
            appearance = (
                None
                if seed is None
                else (lambda c, s=seed: tidybot.appearance_for(f"{c.case_id}:{s}"))
            )
            started = time.monotonic()
            run, world = run_sim_case(
                case,
                snapshot,
                asset_dir=asset_dir,
                rig=tidybot.RIG,
                protocol=FETCH_PROTOCOL,
                sensing=sensing,
                appearance=appearance,
            )
            row = _row(case, sensing, look, run, world)
            row["wall_s"] = round(time.monotonic() - started, 1)
            rows.append(row)
            print(
                f"{'ok  ' if row['met_expectations'] else 'FAIL'} {case.case_id:24s} "
                f"{sensing:6s} {look:8s} {row['primary']}",
                flush=True,
            )
    (options.out / "compare.json").write_text(json.dumps(rows, indent=2) + "\n")
    text = summary(rows)
    (options.out / "compare.md").write_text(text)
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
