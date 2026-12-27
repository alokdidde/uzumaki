"""Command line for the Mushin end-to-end evaluation.

    python -m uzumaki_skills.mushin_eval run --out runs/e2e-dev [--split dev] [--scenes 300]
        [--deciders recipe,rules,ceiling] [--knockouts none,blank,noise,swap,no_history,no_text]
        [--robots panda,spot,g1] [--families several,slip,...] [--jobs 4]
        [--chat-url URL --chat-model ID [--chat-name gemma] [--chat-key-env VAR]]
        [--http-url URL [--http-name mushin]] [--history 4] [--decisions 14]
    python -m uzumaki_skills.mushin_eval report runs/e2e-dev
    python -m uzumaki_skills.mushin_eval list [--split dev] [--scenes 300]

``run`` plays every scene with every chooser (the ceiling only without knock-outs), writes one
line per goal to ``results.jsonl`` as it goes, then ``summary.json`` and ``report.md``.
``report`` rebuilds the summary and report from ``results.jsonl``. Needs MuJoCo and the robot
assets (``python -m uzumaki.sim.assets fetch panda spot g1``) and ``MUJOCO_GL=osmesa`` (or egl)
for the pictures.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from uzumaki_skills.mushin_eval.camera import KNOCKOUTS
from uzumaki_skills.mushin_eval.suite import ROBOT_GOALS, SUITE, SUITES, Scene, build_suite

_STATE: dict[str, Any] = {}


def _rigs(robots: Sequence[str]) -> dict[str, Any]:
    import uzumaki_skills
    from uzumaki.sim import arm

    uzumaki_skills.register()
    return {name: arm.rig_named(name) for name in robots}


def _decider(spec: dict[str, Any]) -> Any:
    from uzumaki_skills.mushin_eval import deciders

    kind = spec["kind"]
    if kind == "chat":
        key = os.environ.get(spec["key_env"]) if spec.get("key_env") else None
        return deciders.Chat(spec["url"], spec["model"], spec["name"], api_key=key)
    if kind == "http":
        return deciders.Http(spec["url"], spec["name"])
    return deciders.builtin(kind)


def _init(robots: Sequence[str], specs: list[dict[str, Any]], options: dict[str, Any]) -> None:
    _STATE["rigs"] = _rigs(robots)
    _STATE["specs"] = specs
    _STATE["options"] = options


def _swap_picture(partner: Scene) -> Any:
    from uzumaki_skills.mushin_eval.camera import SceneCamera
    from uzumaki_skills.mushin_eval.loop import make_world

    world = make_world(partner, _STATE["rigs"][partner.robot])
    camera = SceneCamera(world)
    try:
        return camera.picture()
    finally:
        camera.close()


def _play(job: tuple[Scene, Scene | None]) -> list[dict[str, Any]]:
    from uzumaki_skills.mushin_eval.loop import Limits, expected_answer, run_episode

    scene, partner = job
    rig = _STATE["rigs"][scene.robot]
    options = _STATE["options"]
    limits = Limits(decisions=options["decisions"], history=options["history"])
    expected = expected_answer(scene, rig)
    swap = (
        _swap_picture(partner) if partner is not None and "swap" in options["knockouts"] else None
    )
    out = []
    for spec in _STATE["specs"]:
        for knockout in options["knockouts"]:
            if spec["kind"] == "ceiling" and knockout != "none":
                continue
            started = time.perf_counter()
            record = run_episode(
                scene, rig, _decider(spec), expected, knockout, limits, swap_picture=swap
            )
            record["wall_s"] = round(time.perf_counter() - started, 2)
            out.append(record)
    return out


def _partners(scenes: list[Scene]) -> list[Scene | None]:
    """The scene whose picture a ``swap`` knock-out shows: the twin, else the next scene of the
    same robot and goal."""
    by_id = {s.scene_id: s for s in scenes}
    out: list[Scene | None] = []
    for scene in scenes:
        if scene.twin and scene.twin in by_id:
            out.append(by_id[scene.twin])
            continue
        same = [s for s in scenes if s.robot == scene.robot and s.goal == scene.goal]
        out.append(same[(same.index(scene) + 1) % len(same)] if len(same) > 1 else None)
    return out


def _specs(args: argparse.Namespace) -> list[dict[str, Any]]:
    specs = [{"kind": name, "name": name} for name in args.deciders.split(",") if name]
    if args.chat_url:
        specs.append(
            {
                "kind": "chat",
                "name": args.chat_name,
                "url": args.chat_url,
                "model": args.chat_model,
                "key_env": args.chat_key_env,
            }
        )
    if args.http_url:
        specs.append({"kind": "http", "name": args.http_name, "url": args.http_url})
    return specs


def run(args: argparse.Namespace) -> int:
    robots = args.robots.split(",")
    knockouts = args.knockouts.split(",")
    for k in knockouts:
        if k not in KNOCKOUTS:
            raise SystemExit(f"unknown knock-out {k!r}: {', '.join(KNOCKOUTS)}")
    families = args.families.split(",") if args.families else None
    rigs = _rigs(robots)
    scenes = build_suite(args.split, args.scenes, robots, families, rigs, args.suite)
    specs = _specs(args)
    options = {"knockouts": knockouts, "decisions": args.decisions, "history": args.history}
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {
        "suite": args.suite,
        "split": args.split,
        "scenes": len(scenes),
        "robots": robots,
        "deciders": [s["name"] for s in specs],
        "knockouts": knockouts,
        "limits": {"decisions": args.decisions, "history": args.history},
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    if args.split != "heldout":
        (out / "scenes.json").write_text(json.dumps([s.describe() for s in scenes], indent=1))
    jobs = list(zip(scenes, _partners(scenes), strict=True))
    started = time.time()
    with (out / "results.jsonl").open("w") as sink:
        if args.jobs > 1:
            import multiprocessing

            with multiprocessing.get_context("fork").Pool(
                args.jobs, _init, (robots, specs, options)
            ) as pool:
                for k, records in enumerate(pool.imap_unordered(_play, jobs), 1):
                    _write(sink, records, k, len(jobs), started)
        else:
            _init(robots, specs, options)
            for k, job in enumerate(jobs, 1):
                _write(sink, _play(job), k, len(jobs), started)
    return report(out)


def _write(sink: Any, records: list[dict[str, Any]], k: int, total: int, started: float) -> None:
    for record in records:
        sink.write(json.dumps(record) + "\n")
    sink.flush()
    if k % 10 == 0 or k == total:
        print(f"{k}/{total} scenes, {time.time() - started:.0f} s", file=sys.stderr)


def report(out: Path) -> int:
    from uzumaki_skills.mushin_eval.report import render
    from uzumaki_skills.mushin_eval.score import summarise

    records = [json.loads(line) for line in (out / "results.jsonl").open() if line.strip()]
    meta = json.loads((out / "meta.json").read_text())
    summary = summarise(records)
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    (out / "report.md").write_text(render(summary, meta))
    print((out / "report.md").read_text())
    return 0


def list_scenes(args: argparse.Namespace) -> int:
    robots = args.robots.split(",")
    scenes = build_suite(args.split, args.scenes, robots, None, _rigs(robots), args.suite)
    for family in SUITES[args.suite]:
        mine = [s for s in scenes if s.family == family.name]
        print(f"{family.name:14s} {len(mine):4d}  {family.about}")
    print(f"{'total':14s} {len(scenes):4d}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m uzumaki_skills.mushin_eval")
    sub = parser.add_subparsers(dest="command", required=True)
    play = sub.add_parser("run", help="play the suite and write the report")
    play.add_argument("--out", required=True)
    play.add_argument("--suite", default=SUITE, choices=list(SUITES))
    play.add_argument("--split", default="dev")
    play.add_argument("--scenes", type=int, default=300)
    play.add_argument("--robots", default=",".join(ROBOT_GOALS))
    play.add_argument("--families", default=None)
    play.add_argument("--deciders", default="recipe,rules,ceiling")
    play.add_argument("--knockouts", default="none")
    play.add_argument("--jobs", type=int, default=1)
    play.add_argument("--decisions", type=int, default=14)
    play.add_argument("--history", type=int, default=4)
    play.add_argument("--chat-url", default=None)
    play.add_argument("--chat-model", default="gemma")
    play.add_argument("--chat-name", default="gemma")
    play.add_argument("--chat-key-env", default=None)
    play.add_argument("--http-url", default=None)
    play.add_argument("--http-name", default="mushin")
    again = sub.add_parser("report", help="rebuild the report from results.jsonl")
    again.add_argument("out")
    show = sub.add_parser("list", help="count the scenes of each challenge")
    show.add_argument("--suite", default=SUITE, choices=list(SUITES))
    show.add_argument("--split", default="dev")
    show.add_argument("--scenes", type=int, default=300)
    show.add_argument("--robots", default=",".join(ROBOT_GOALS))
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args)
    if args.command == "report":
        return report(Path(args.out))
    return list_scenes(args)


if __name__ == "__main__":
    raise SystemExit(main())
