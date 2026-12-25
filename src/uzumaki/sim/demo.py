"""The MVP loop end to end on any robot, from one command (features 17 and 18, slim).

    python -m uzumaki.sim.demo [--embodiment NAME] [--task PACK] [--out DIR] [--case ID]
        [--provider NAME] [--model ID] [--rounds N] [--video] [--plugin MODULE]
        [--record FILE | --replay FILE]

The robot (default ``so101``), task pack and capability come from configuration exactly as in
``uzumaki.skillgen``; nothing here is specific to one body.

1. **Before.** The model planner gets the task with a skill library that has no skill able to
   do it (the pack's hand-authored set without every skill that uses one of the capability's
   actuating tools; on the SO-101: ``pick-box``, ``place-box``, ``pick-and-place`` and the
   candidate ``push-box``). It should abstain; the evaluator records the outcome.
2. **Missing capability.** If the planner abstained, the generator writes the pack's capability
   (``transfer-box``, ``handover-box`` or ``fetch-box``) and repairs it from traces on the 16
   development cases (``uzumaki.generator``).
3. **Confirmation.** The accepted program runs frozen on the withheld cases, which include the
   task case and which the generator never saw.
4. **Promotion.** ``uzumaki.promotion.promote`` validates the skill with its provenance, and the
   library is saved to ``<out>/library``.
5. **After.** The library is loaded back from disk, and the same planner gets the same task again.
   It can now choose ``transfer-box``; the evaluator decides whether the box reached the target.

Writes ``before/``, ``round-<n>.py`` and ``round-<n>/``, ``confirmation/``, ``after/`` bundles,
the ``library/`` directory, ``summary.json`` and, with ``--video``, ``after.mp4``. Exits 0 only if
the after-run completed. The model is called live through any backend in ``uzumaki.backends``
unless ``--replay`` answers from recorded exchanges. Withheld cases are development cases kept
from repair, not a held-out set, so the result is a development demonstration, not acceptance.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from uzumaki.backends import (
    add_model_options,
    cost_limit_reached,
    meter_of,
    model_provider,
    report_cost,
    save_exchanges,
)
from uzumaki.baseline import MODEL_BUDGETS, CaseRun, SkillBody, export_evidence, run_case
from uzumaki.generator import MAX_ROUNDS, PROMPT_VERSION, evaluate_program, generate_skill
from uzumaki.planner import PROMPT_VERSION as PLANNER_PROMPT
from uzumaki.planner import ModelPlanner
from uzumaki.plugins import load_plugins
from uzumaki.promotion import PromotionRefused, load_library, promote, save_library
from uzumaki.registry import SkillRegistry
from uzumaki.sim.video import add_video_options, apply_video_options, recorder_for
from uzumaki.skillgen import (
    DEVELOPMENT_CASES,
    Setup,
    case_rows,
    load_registry,
    resolve,
    skill_set_path,
    write_generation,
)

DEFAULT_CASE = "so101-dev-020"
#: The task case when ``--case`` is not given: this withheld case (the SO-101's so101-dev-020).
DEFAULT_WITHHELD_INDEX = 3


def actuating_tools(setup: Setup) -> frozenset[str]:
    """The capability's tools that move a part (not ``observe``-like reads, not ``abort``)."""
    return frozenset(
        tool for tool in setup.spec.tools if setup.pack.tools.get(tool) not in (None, "stop")
    )


def starting_library(path: Path, setup: Setup | None = None) -> SkillRegistry:
    """The hand-authored skill set without any skill that uses one of the capability's
    actuating tools, so no remaining skill can do the task (default: the SO-101 setup)."""
    setup = setup or resolve("so101")
    full = load_registry(path, setup.pack.tool_catalog)
    snapshot = full.snapshot()
    registry = SkillRegistry(full.tools)
    removed = actuating_tools(setup)
    for key in snapshot.keys():
        permitted = snapshot.get(*key).tool_permissions
        if removed & set(permitted):
            continue
        registry.register(snapshot.get(*key).document(), by="demo")
        if snapshot.state(*key) == "validated":
            registry.validate(*key, evidence_ref="hand-authored.review-1")
    return registry


def _planner_run(
    setup: Setup,
    case: Any,
    registry: SkillRegistry,
    bodies: dict[str, SkillBody],
    provider: Any,
    model: str,
    frame_hook: Any = None,
) -> CaseRun:
    snapshot = registry.snapshot()
    planner = ModelPlanner(snapshot, model, frozenset(bodies), card=setup.pack.card)
    return run_case(
        case,
        snapshot,
        setup.environment(frame_hook),
        bodies=bodies,
        selector=planner,
        planner_id=planner.model_version,
        budgets=MODEL_BUDGETS,
        provider=provider,
        protocol=setup.pack.protocol,
    )


def _decisions(run: CaseRun) -> list[dict[str, Any]]:
    return [
        {
            key: event["data"]["output"].get(key)
            for key in ("action", "skill_id", "skill_version", "reason")
        }
        for event in run.bundle["events"]
        if event["kind"] == "decision"
    ]


def _outcome(run: CaseRun) -> dict[str, Any]:
    verdict = run.verdict or {}
    return {
        "case_id": run.case_id,
        "primary": verdict.get("primary"),
        "progress": verdict.get("progress"),
        "status": run.report.status,
        "violations": verdict.get("violations", 0),
        "model_calls": run.report.usage["model_calls"]["used"],
        "decisions": _decisions(run),
    }


def _primary(run: CaseRun) -> Any:
    return (run.verdict or {}).get("primary")


def _key(label: str) -> tuple[str, int]:
    skill_id, version = label.split("@")
    return skill_id, int(version)


def _save_run(out: Path, name: str, runs: list[CaseRun]) -> None:
    (out / name).mkdir()
    export_evidence(runs, out / name)


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(prog="python -m uzumaki.sim.demo", description=__doc__)
    parser.add_argument(
        "--embodiment", default="so101", help="robot (python -m uzumaki.skillgen --list)"
    )
    parser.add_argument("--task", help="task pack (default: the embodiment's first)")
    parser.add_argument("--out", type=Path, default=Path("build/demo"))
    parser.add_argument("--skills", type=Path, help="skill set (default: the pack's)")
    parser.add_argument("--case", help="the task case (a withheld case)")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS)
    parser.add_argument("--video", action="store_true", help="video of the after-run")
    add_video_options(parser)
    parser.add_argument("--plugin", action="append", default=[], help="plugin module to load")
    add_model_options(parser)
    options = parser.parse_args(argv)
    apply_video_options(options)
    load_plugins(options.plugin)
    try:
        setup = resolve(options.embodiment, options.task)
    except Exception as error:  # unknown names, task mismatch, missing simulator or assets
        print(f"cannot run the demo on {options.embodiment}: {error}", file=sys.stderr)
        return 1
    cases = setup.adapter.cases(setup.pack.name)
    development, withheld = cases[:DEVELOPMENT_CASES], cases[DEVELOPMENT_CASES:]
    if not withheld:
        print(f"{options.embodiment} has no withheld cases for the demo", file=sys.stderr)
        return 2
    wanted = options.case or withheld[min(DEFAULT_WITHHELD_INDEX, len(withheld) - 1)].case_id
    task = next((case for case in withheld if case.case_id == wanted), None)
    if task is None:
        print(
            f"--case must be a withheld case ({withheld[0].case_id} to {withheld[-1].case_id}):"
            f" {wanted}",
            file=sys.stderr,
        )
        return 2
    provider = model_provider(options)
    if provider is None:
        return 1
    out: Path = options.out
    if out.exists() and any(out.iterdir()):
        print(
            f"output directory is not empty (evidence is never overwritten): {out}", file=sys.stderr
        )
        return 2
    out.mkdir(parents=True, exist_ok=True)
    environment = setup.environment()
    skills = options.skills or skill_set_path(setup.pack)
    if skills is None:
        print(f"task pack {setup.pack.name!r} has no skill set to start from", file=sys.stderr)
        return 2
    registry = starting_library(skills, setup)
    summary: dict[str, Any] = {
        "identity": {
            **setup.adapter.identity(),
            "embodiment": setup.embodiment.name,
            "task_pack": setup.pack.name,
            "model": options.model,
            "planner": PLANNER_PROMPT,
            "generator": PROMPT_VERSION,
        },
        "task": task.case_id,
    }
    try:
        before = _planner_run(setup, task, registry, {}, provider, options.model)
        _save_run(out, "before", [before])
        summary["before"] = _outcome(before)
        if cost_limit_reached(provider):
            summary["result"] = "cost_limit"
            return 1
        action = _decisions(before)[-1]["action"]
        print(f"1. before: the planner's last decision was {action}; outcome {_primary(before)}")
        abstained = any(d["action"] == "abstain" for d in _decisions(before))
        if summary["before"]["primary"] == "completed" or not abstained:
            print("the planner did not report a missing capability; nothing to generate")
            summary["result"] = "no_missing_capability"
            return 1
        print(f"2. missing capability: generating {setup.spec.skill_id}")
        report = generate_skill(
            setup.spec,
            registry,
            development,
            environment,
            provider=provider,
            model=options.model,
            card=setup.pack.generator,  # type: ignore[arg-type]
            robot=setup.robot,
            max_rounds=options.rounds,
        )
        write_generation(out, report)
        summary["generation"] = report.summary()
        for record in report.programs:
            passed = sum(r.passed for r in record.results)
            verdict = (
                "static checks failed"
                if record.static_rejections
                else f"{passed}/{len(record.results)} development cases"
            )
            print(f"   round {record.round}: {verdict}")
        accepted = report.accepted
        if cost_limit_reached(provider):
            summary["result"] = "cost_limit"
            return 1
        if accepted is None or accepted.skill is None:
            summary["result"] = f"generation_{report.status}"
            print(f"generation ended without an accepted program: {report.status}")
            return 1
        skill = registry.get(*_key(accepted.skill))
        confirmation = evaluate_program(
            registry.snapshot(), skill.key, accepted.source, withheld, environment
        )
        _save_run(out, "confirmation", [r.run for r in confirmation])
        summary["confirmation"] = case_rows(confirmation)
        print(
            f"3. confirmation (frozen, unseen cases): "
            f"{sum(r.passed for r in confirmation)}/{len(confirmation)}"
        )
        try:
            promotion = promote(registry, report, confirmation, by="uzumaki.sim.demo")
        except PromotionRefused as error:
            summary["result"] = f"promotion_refused:{error.reason}"
            print(f"promotion refused: {error.reason}")
            return 1
        library = save_library(
            out / "library", registry, {skill.label: accepted.source}, [promotion]
        )
        summary["promotion"] = {k: promotion[k] for k in ("skill", "skill_sha256", "evidence_ref")}
        print(f"4. promoted {skill.label} to validated; library in {library}")
        loaded, bodies = load_library(library, tools=setup.pack.tool_catalog)
        recorder = None
        if options.video:
            recorder = recorder_for(options, getattr(setup.adapter, "camera", None))
        after = _planner_run(setup, task, loaded, dict(bodies), provider, options.model, recorder)
        _save_run(out, "after", [after])
        summary["after"] = _outcome(after)
        if recorder is not None:
            summary["after"]["video"] = recorder.write(out / "after.mp4").name
            recorder.close()
        primary = summary["after"]["primary"]
        print(f"5. after: planner chose {_decisions(after)[0].get('skill_id')}; outcome {primary}")
        completed = primary == "completed" and summary["after"]["violations"] == 0
        summary["result"] = "completed" if completed else "after_run_not_completed"
        return 0 if completed else 1
    finally:
        save_exchanges(options, provider)
        meter = meter_of(provider)
        if meter is not None:
            summary["model_cost"] = meter.summary()
            report_cost(provider)
        if cost_limit_reached(provider) and summary.get("result") != "cost_limit":
            summary["result"] = "cost_limit"
        (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        print(f"demo {summary.get('result', 'failed')}; evidence in {out}")


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
