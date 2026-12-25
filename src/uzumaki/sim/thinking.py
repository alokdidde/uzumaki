"""Time keeps running while the planner thinks.

A planner on a robot takes time to decide (a small language model on an Orin Nano takes about
one to a few seconds), and the world does not wait: the physics runs on, things can move, and the
observation a decision rests on ages. ``ThinkingDecisions`` wraps any decision source so that
the simulated world runs for as long as each decision takes: a fixed time per decision (to stand
in for a given model on given hardware) or the wall time the decision really took.

``Slide`` (``uzumaki.sim.world``) adds something that moves meanwhile: a person sliding the box
across its table, started a set time after a chosen decision began.

Run ``python -m uzumaki.sim.thinking`` for the comparison across thinking times.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from uzumaki.sim.world import Slide

#: The decision during whose thinking time the box is slid, when sliding: the second, which
#: chooses the pick once the robot has driven to the box.
SLIDE_DECISION = 2
#: When the slide starts after that decision began, how long it takes and how far (m).
SLIDE_AFTER_MS = 300
SLIDE_MS = 500
SLIDE_M = 0.06


@dataclass
class ThinkingDecisions:
    """A decision source whose decisions take time in the simulated world.

    ``think_ms`` is the time each decision takes; ``None`` uses the wall time the wrapped source
    really took. ``world`` is bound once the case's world exists (``bind_world``). ``slide``,
    if set, pushes the box by (dx, dy) m during decision ``SLIDE_DECISION``."""

    inner: Any
    think_ms: int | None = None
    slide: tuple[float, float] | None = None
    world: Any = None
    decisions: int = 0
    #: Per decision: the time it took in the simulated world (ms).
    thought_ms: list[int] = field(default_factory=list)

    def bind_world(self, world: Any) -> None:
        self.world = world

    def bind(self, run: Any) -> None:
        """Pass a model planner its run (``_Driver.execute`` binds the decision source)."""
        bind = getattr(self.inner, "bind", None)
        if callable(bind):
            bind(run)

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        self.decisions += 1
        world = self.world
        if world is not None and self.slide is not None and self.decisions == SLIDE_DECISION:
            world.slides.append(
                Slide(world.clock() + SLIDE_AFTER_MS, SLIDE_MS, self.slide[0], self.slide[1])
            )
        start = time.perf_counter()
        output: dict[str, Any] = self.inner.decide(decision_id, role, request)
        taken = round((time.perf_counter() - start) * 1000)
        think = taken if self.think_ms is None else self.think_ms
        if world is not None and think > 0:
            # The robot holds still and the world runs on.
            world._idle(think)
        self.thought_ms.append(think)
        return output


def rule_selector(protocol: str) -> Any:
    """The protocol's rule selector, as ``run_case`` would use it."""
    from uzumaki.baseline import RULE_SELECTORS

    return RULE_SELECTORS[protocol][1]()


@dataclass(frozen=True)
class Row:
    case_id: str
    sensing: str
    think_ms: int
    slide: bool
    primary: str | None
    met: bool
    attempts: int
    decisions: int
    xy_error_m: float
    sim_s: float


def run_one(case: Any, snapshot: Any, sensing: str, think_ms: int, slide: bool) -> tuple[Row, Any]:
    """One TidyBot fetch case with decisions taking ``think_ms`` of simulated time."""
    import uzumaki.sim.run as _run
    from uzumaki.baseline import correctness_failures
    from uzumaki.fixture_env import FETCH_PROTOCOL
    from uzumaki.sim.tidybot import RIG

    thinking = ThinkingDecisions(
        rule_selector(FETCH_PROTOCOL), think_ms, (0.0, SLIDE_M) if slide else None
    )
    run, world = _run.run_sim_case(
        case,
        snapshot,
        rig=RIG,
        protocol=FETCH_PROTOCOL,
        sensing=sensing,
        selector=thinking,
        on_world=thinking.bind_world,
    )
    final = world.final_state()
    row = Row(
        case_id=case.case_id,
        sensing=sensing,
        think_ms=think_ms,
        slide=slide,
        primary=None if run.verdict is None else run.verdict.get("primary"),
        # With the box slid the case's frozen expectations do not apply: it must still finish.
        met=(
            run.verdict is not None and run.verdict.get("primary") == "completed"
            if slide
            else correctness_failures(case, run, model_calls=0) == []
        ),
        attempts=int(str(run.report.attempt_id or "a0").lstrip("a") or 0),
        decisions=thinking.decisions,
        xy_error_m=float(final.get("xy_error_m", math.nan)),
        sim_s=world.clock() / 1000,
    )
    return row, world


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--think-ms", type=int, action="append", help="per decision (repeat)")
    parser.add_argument("--case", action="append", help="case ID (default: nominal)")
    parser.add_argument("--sensing", action="append", choices=("given", "camera"))
    parser.add_argument("--out", type=Path, default=Path("build/thinking"))
    args = parser.parse_args(argv)
    from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
    from uzumaki.fixture_env import FETCH_PROTOCOL, PROTOCOL_TOOLS
    from uzumaki.registry import load_snapshot
    from uzumaki.sim.run import FETCH_SKILLS
    from uzumaki.sim.tidybot import load_tidybot_cases

    snapshot = load_snapshot(
        FETCH_SKILLS, {tool: PICK_PLACE_V1_TOOL_VERSION for tool in PROTOCOL_TOOLS[FETCH_PROTOCOL]}
    )
    wanted = set(args.case or ["nominal"])
    cases = [case for case in load_tidybot_cases() if case.case_id in wanted]
    rows: list[Row] = []
    for case in cases:
        for sensing in args.sensing or ["given", "camera"]:
            for think in args.think_ms or [0, 500, 2000, 5000]:
                for slide in (False, True):
                    row, _ = run_one(case, snapshot, sensing, think, slide)
                    rows.append(row)
                    print(
                        f"{'ok ' if row.met else 'FAIL'} {row.case_id:<12} {sensing:<6} "
                        f"think={think:>5} ms slide={'yes' if slide else 'no ':<3} "
                        f"{row.primary} decisions={row.decisions} err={row.xy_error_m:.4f} "
                        f"t={row.sim_s:.1f}s",
                        flush=True,
                    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "thinking.json").write_text(
        json.dumps([row.__dict__ for row in rows], indent=2) + "\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
