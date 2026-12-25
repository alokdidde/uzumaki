"""Generate and repair a missing skill for any embodiment and task pack, then confirm it on cases
the generator never saw.

Command line::

    python -m uzumaki.skillgen --embodiment NAME [--task PACK] [--skill ID] [--out DIR]
        [--development N] [--rounds N] [--skills FILE] [--plugin MODULE] [--video]
        [--provider NAME] [--model ID] [--record FILE | --replay FILE]
    python -m uzumaki.skillgen --list

Everything robot- and task-specific comes from configuration, never from this file:

- the embodiment (``uzumaki.embodiments``, or one a plugin registers) gives the robot
  description and the ``EnvironmentAdapter``: its case set, a fresh environment per case and the
  identity that pins the run;
- the task pack (``uzumaki.tasks``) gives the protocol, the tools, the ``GeneratorCard`` that
  describes the world to the model, the capability specs it may be asked to write and the
  hand-authored skill set the generated skill joins;
- binding the pack to the body (``TaskPack.bind``) gives the robot card: which effector each
  role uses and which parts each tool moves. Embodiment ``notes`` are added to it.

The first ``--development`` cases of the embodiment's set (default 16) are development cases: the
generator writes a program, it runs sandboxed on them, and failures go back as trace feedback for
at most ``--rounds`` rounds. An accepted program then runs frozen, with no feedback, on the rest
of the set (the confirmation cases). Confirmation cases are development cases withheld from
repair, not a held-out set.

Writes ``round-<n>.py`` (each program), ``round-<n>/<case>.json`` bundles, ``confirmation/``
bundles, ``summary.json``, ``model-provenance.json`` and, with ``--video`` on an adapter that
films, ``accepted-<case>.mp4`` of the accepted program on the first confirmation case. Exits 0
only if a program was accepted and passed every confirmation case.
"""

from __future__ import annotations

import argparse
import inspect
import json
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import Any

from uzumaki.backends import (
    add_model_options,
    meter_of,
    model_provider,
    report_cost,
    save_exchanges,
)
from uzumaki.baseline import export_evidence
from uzumaki.embodiments import EMBODIMENTS, REPO, Embodiment, EnvironmentAdapter, embodiment
from uzumaki.generator import (
    MAX_ROUNDS,
    PROMPT_VERSION,
    CapabilitySpec,
    CaseResult,
    GenerationReport,
    evaluate_program,
    generate_skill,
)
from uzumaki.plugins import load_plugins
from uzumaki.registry import SkillRegistry, load_skill_set, seal_skill
from uzumaki.sim.video import add_video_options, apply_video_options, recorder_for
from uzumaki.tasks import TASKS, TaskBinding, TaskPack, task_pack

#: Development cases (repair feedback); the rest of the set are confirmation cases.
DEVELOPMENT_CASES = 16


def load_registry(path: Path, tools: Mapping[str, str] | None = None) -> SkillRegistry:
    """A mutable registry of a hand-authored skill set (artifacts sealed first)."""
    document = json.loads(path.read_text(encoding="utf-8"))
    document["skills"] = [
        dict(entry, artifact=seal_skill(entry["artifact"])) for entry in document["skills"]
    ]
    with tempfile.TemporaryDirectory() as directory:
        sealed = Path(directory) / "skills.json"
        sealed.write_text(json.dumps(document), encoding="utf-8")
        return load_skill_set(sealed, tools=dict(tools) if tools is not None else None)


def skill_set_path(pack: TaskPack) -> Path | None:
    """The pack's hand-authored skill set (relative paths are relative to the repository)."""
    if pack.skill_set is None:
        return None
    path = Path(pack.skill_set)
    return path if path.is_absolute() else REPO / path


def case_rows(results: list[CaseResult]) -> list[dict[str, Any]]:
    return [
        {
            "case_id": r.case_id,
            "passed": r.passed,
            "failed_stage": r.failed_stage,
            "candidate_verdict": r.verdict,
            **r.observed,
        }
        for r in results
    ]


def write_generation(out: Path, report: GenerationReport) -> None:
    for record in report.programs:
        (out / f"round-{record.round}.py").write_text(record.source, encoding="utf-8")
        if record.results:
            directory = out / f"round-{record.round}"
            directory.mkdir()
            export_evidence([r.run for r in record.results], directory)


class Setup:
    """Everything one generation run needs, resolved from an embodiment and a task pack."""

    def __init__(
        self,
        target: Embodiment,
        pack: TaskPack,
        spec: CapabilitySpec,
        binding: TaskBinding,
        adapter: EnvironmentAdapter,
    ) -> None:
        self.embodiment = target
        self.pack = pack
        self.spec = spec
        self.binding = binding
        self.adapter = adapter

    @property
    def robot(self) -> dict[str, Any]:
        return self.binding.robot_card(self.embodiment.notes)

    def environment(self, frame_hook: Any = None) -> Callable[..., Any]:
        """A fresh-environment factory; with ``frame_hook`` only if the adapter can film."""
        if frame_hook is None:
            return self.adapter.environment(self.pack.name)
        if "frame_hook" not in inspect.signature(self.adapter.environment).parameters:
            raise ValueError(f"the {self.embodiment.name} adapter cannot film")
        film: Any = self.adapter.environment
        return film(self.pack.name, frame_hook=frame_hook)  # type: ignore[no-any-return]


def resolve(name: str, task: str | None = None, skill: str | None = None) -> Setup:
    """Resolve an embodiment name (and optional task pack and capability) to a ``Setup``.

    Raises ``KeyError`` (unknown names, or a pack with no generator card) or
    ``uzumaki.tasks.TaskMismatch`` (the body cannot do the task)."""
    target = embodiment(name)
    pack = task_pack(task or target.tasks[0])
    if pack.name not in target.tasks:
        raise KeyError(
            f"embodiment {target.name!r} does not declare task pack {pack.name!r}; it declares"
            f" {', '.join(target.tasks)}"
        )
    if pack.generator is None or not pack.specs:
        raise KeyError(f"task pack {pack.name!r} has no generator card or capability specs")
    spec = pack.spec(skill)
    binding = pack.bind(target.robot.body())
    return Setup(target, pack, spec, binding, target.adapter())


def listing() -> str:
    """Every embodiment with its task packs and the capabilities the generator can write."""
    lines = []
    for name, target in sorted(EMBODIMENTS.items()):
        packs = []
        for task in target.tasks:
            pack = TASKS.get(task)
            specs = ", ".join(s.skill_id for s in pack.specs) if pack else "?"
            packs.append(f"{task} ({specs or 'no generator'})")
        lines.append(f"{name:12} {'; '.join(packs)}  - {target.about}")
    return "\n".join(lines)


def main(argv: list[str], *, default_embodiment: str | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m uzumaki.skillgen", description=__doc__)
    parser.add_argument("--embodiment", default=default_embodiment, help="robot (see --list)")
    parser.add_argument("--task", help="task pack (default: the embodiment's first)")
    parser.add_argument("--skill", help="capability to write (default: the pack's first)")
    parser.add_argument("--out", type=Path, default=Path("build/generate"))
    parser.add_argument("--skills", type=Path, help="skill set (default: the pack's)")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS)
    parser.add_argument("--development", type=int, default=DEVELOPMENT_CASES)
    parser.add_argument("--plugin", action="append", default=[], help="plugin module to load")
    parser.add_argument("--video", action="store_true", help="video of the accepted program")
    add_video_options(parser)
    parser.add_argument("--list", action="store_true", help="list robots and capabilities")
    add_model_options(parser)
    options = parser.parse_args(argv)
    apply_video_options(options)
    load_plugins(options.plugin)
    if options.list:
        print(listing())
        return 0
    if options.embodiment is None:
        parser.error("--embodiment is required (see --list)")
    try:
        setup = resolve(options.embodiment, options.task, options.skill)
    except Exception as error:  # unknown names, task mismatch, missing simulator or assets
        print(f"cannot generate for {options.embodiment}: {error}", file=sys.stderr)
        return 1
    provider = model_provider(options)
    if provider is None:
        return 1
    if options.out.exists() and any(options.out.iterdir()):
        print(
            f"output directory is not empty (evidence is never overwritten): {options.out}",
            file=sys.stderr,
        )
        return 2
    cases = setup.adapter.cases(setup.pack.name)
    if not 1 <= options.development <= len(cases):
        parser.error(f"--development must be between 1 and {len(cases)}")
    development, confirmation = cases[: options.development], cases[options.development :]
    skills = options.skills or skill_set_path(setup.pack)
    registry = (
        load_registry(skills, setup.pack.tool_catalog)
        if skills is not None
        else SkillRegistry(setup.pack.tool_catalog)
    )
    options.out.mkdir(parents=True, exist_ok=True)
    environment = setup.environment()
    try:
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
    finally:
        save_exchanges(options, provider)
        report_cost(provider)
    write_generation(options.out, report)
    summary: dict[str, Any] = {
        "identity": {
            **setup.adapter.identity(),
            "embodiment": setup.embodiment.name,
            "task_pack": setup.pack.name,
            "body_sha256": setup.binding.body.sha256,
            "generator": f"{options.model}+{PROMPT_VERSION}",
        },
        "robot": setup.robot,
        "generation": report.summary(),
        "development": {
            f"round-{p.round}": case_rows(p.results) for p in report.programs if p.results
        },
    }
    meter = meter_of(provider)
    if meter is not None:
        summary["model_cost"] = meter.summary()
    for record in report.programs:
        verdict = (
            "static checks failed"
            if record.static_rejections
            else f"{sum(r.passed for r in record.results)}/{len(record.results)} development cases"
        )
        print(f"round {record.round}: {record.skill or 'not registered'}: {verdict}")
    accepted = report.accepted
    code = 1
    if accepted is not None and accepted.skill is not None:
        skill_id, version = accepted.skill.split("@")
        key = (skill_id, int(version))
        results = evaluate_program(
            registry.snapshot(), key, accepted.source, confirmation, environment
        )
        (options.out / "confirmation").mkdir()
        export_evidence([r.run for r in results], options.out / "confirmation")
        summary["confirmation"] = case_rows(results)
        passed = sum(r.passed for r in results)
        print(f"confirmation (frozen, no feedback): {passed}/{len(results)} cases")
        if options.video and confirmation:
            summary["video"] = _film(
                setup, registry, key, accepted.source, confirmation[0], options
            )
        code = 0 if passed == len(results) else 1
    (options.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"generation {report.status}; evidence in {options.out}")
    return code


def _film(
    setup: Setup,
    registry: SkillRegistry,
    key: tuple[str, int],
    source: str,
    case: Any,
    options: argparse.Namespace,
) -> str | None:
    recorder = recorder_for(options, getattr(setup.adapter, "camera", None))
    try:
        environment = setup.environment(recorder)
    except ValueError as error:
        print(f"no video: {error}", file=sys.stderr)
        return None
    filmed = evaluate_program(registry.snapshot(), key, source, [case], environment)
    name = recorder.write(options.out / f"accepted-{filmed[0].case_id}.mp4").name
    recorder.close()
    return name


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
