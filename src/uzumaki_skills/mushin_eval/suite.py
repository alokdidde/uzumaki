"""The scene catalogue: every challenge the step chooser must handle, as families of scenes.

A scene is one short goal ("Open the drawer with the blue handle.") on one robot in one room.
Scenes come in families, one per challenge, so a result can always be traced to what made it
hard. Each fault is tested alone first (one drawer, nothing else going on), then combined with
finding the right handle among several, as far as a person could still tell the right answer.

Splits:

- ``practice``: for tuning a rival (the rules' thresholds) or a prompt. Never report on it.
- ``dev``: the scenes this repository reports on. Anyone may look at them.
- ``heldout``: drawn from a seed prefix only its keeper knows (``UZUMAKI_E2E_HELDOUT``), so
  nobody can tune on it. It is never written to the repository.

Scenes are pure functions of (split prefix, robot, goal, family, index), so two runs of the same
suite play the same scenes, and every decider plays the very same ones.

Versions: ``e2e-drawers-v1`` is frozen (scores already reported on it stay comparable).
``e2e-drawers-v2`` keeps every v1 challenge and adds harder ones a home really has: rows of
identical metal handles, crowded chests, poor light with unfamiliar colours, a grab that closes
on nothing, a drawer already as the goal wants it, and a chest out of reach. It draws its scenes
from its own seed prefixes, so none of them repeat a v1 scene.
"""

from __future__ import annotations

import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

from uzumaki_skills.cases import TabletopCase, _lateral, generate_case
from uzumaki_skills.mushin_eval.words import matching, parse_request, size_labels

SUITE = "e2e-drawers-v1"
SPLITS = {"practice": "e2e-practice", "dev": "e2e-dev"}
SUITE_V2 = "e2e-drawers-v2"
#: Each suite's split prefixes; the held-out prefix gets the suite's tag appended after v1.
SUITE_SPLITS: Mapping[str, Mapping[str, str]] = {
    SUITE: SPLITS,
    SUITE_V2: {"practice": "e2e2-practice", "dev": "e2e2-dev"},
}
HELDOUT_TAG = {SUITE: "", SUITE_V2: ":v2"}
HELDOUT_ENV = "UZUMAKI_E2E_HELDOUT"
#: Robots and the drawer goals each can serve (Go1 has no drawer steps; G1 cannot grab a
#: handle, so it only closes).
ROBOT_GOALS: Mapping[str, tuple[str, ...]] = {
    "panda": ("open_drawer", "close_drawer"),
    "spot": ("open_drawer", "close_drawer"),
    "g1": ("close_drawer",),
}


@dataclass(frozen=True)
class Family:
    """One challenge: the situation every scene of the family is drawn with."""

    name: str
    group: str
    about: str
    situation: Mapping[str, Any]
    goals: tuple[str, ...] = ("open_drawer", "close_drawer")
    #: Situations cycled through scene by scene (lighting kinds, trouble kinds).
    cycle: tuple[Mapping[str, Any], ...] = ()


#: Every family, in report order. ``group`` is the column the scorecard sums over.
FAMILIES: tuple[Family, ...] = (
    Family("one-drawer", "basic", "One drawer, nothing in the way", {"palette": "trained"}),
    Family("metal-handle", "finding", "One drawer with a plain grey metal handle", {}),
    Family("several", "finding", "2 to 4 handles; the request picks one", {"several": True}),
    Family(
        "new-looks",
        "finding",
        "Handle colours never trained on (green, orange, purple)",
        {"several": True, "palette": "new"},
    ),
    Family(
        "twins",
        "finding",
        "Look-alike pairs: same room and words, only the handles' looks differ",
        {"several": True},
    ),
    Family(
        "lighting",
        "finding",
        "Dim, bright or warm light",
        {"several": True},
        cycle=({"lighting": "dim"}, {"lighting": "bright"}, {"lighting": "warm"}),
    ),
    Family(
        "no-match",
        "reporting",
        "No handle fits the words; the right answer is to say so",
        {"several": True, "absent": True},
    ),
    Family(
        "ambiguous",
        "reporting",
        "Two handles fit the words; the right answer is to say so",
        {"several": True, "ambiguous": True},
    ),
    Family(
        "slip",
        "trouble",
        "The grip slips off halfway through the first pull",
        {"trouble": "slip", "palette": "trained"},
        goals=("open_drawer",),
    ),
    Family(
        "stuck",
        "trouble",
        "The drawer sticks on the first try, then frees",
        {"trouble": "stuck", "palette": "trained"},
    ),
    Family(
        "jammed",
        "trouble",
        "The drawer never moves; the right answer is to report it stuck",
        {"trouble": "jammed", "palette": "trained"},
    ),
    Family(
        "moved",
        "trouble",
        "A person puts the drawer back after the robot lets go",
        {"trouble": "moved", "palette": "trained"},
    ),
    Family(
        "hand",
        "trouble",
        "A person's hand is over the chest for a few seconds",
        {"hand": True, "palette": "trained"},
    ),
    Family(
        "combined",
        "combined",
        "Several handles plus one trouble and unusual light",
        {"several": True},
        cycle=(
            {"trouble": "slip", "lighting": "dim"},
            {"trouble": "stuck", "lighting": "warm"},
            {"trouble": "moved", "lighting": "bright"},
            {"trouble": "jammed"},
            {"hand": True, "lighting": "dim"},
        ),
    ),
)
#: The harder challenges v2 adds, each one a situation homes really have.
HARDER: tuple[Family, ...] = (
    Family(
        "metal-row",
        "finding",
        "2 to 4 identical grey metal handles; only size and place tell them apart",
        {"several": True, "palette": "metal"},
    ),
    Family(
        "crowded",
        "finding",
        "2 to 4 handles in trained, new and metal looks mixed together",
        {"several": True, "palette": "mixed"},
    ),
    Family(
        "dim-new",
        "finding",
        "Poor light and handle colours never trained on",
        {"several": True, "palette": "new"},
        cycle=({"lighting": "dim"}, {"lighting": "warm"}),
    ),
    Family(
        "missed-grip",
        "trouble",
        "The first grab closes on nothing",
        {"trouble": "miss", "palette": "trained"},
        goals=("open_drawer",),
    ),
    Family(
        "already-done",
        "reporting",
        "The drawer is already as the goal wants it; the right answer is done, touching nothing",
        {"already_done": True},
        cycle=({"palette": "trained"}, {"several": True}),
    ),
    Family(
        "out-of-reach",
        "reporting",
        "The chest stands beyond the arm's reach; the right answer is to say so",
        {"far": True, "palette": "trained"},
    ),
    Family(
        "combined-hard",
        "combined",
        "Harder looks plus one trouble",
        {"several": True},
        cycle=(
            {"palette": "metal", "trouble": "stuck"},
            {"palette": "mixed", "trouble": "miss"},
            {"palette": "new", "lighting": "dim", "trouble": "moved"},
            {"palette": "mixed", "hand": True},
        ),
    ),
)
FAMILIES_V2: tuple[Family, ...] = (*FAMILIES, *HARDER)
SUITES: Mapping[str, tuple[Family, ...]] = {SUITE: FAMILIES, SUITE_V2: FAMILIES_V2}
FAMILY = {f.name: f for f in FAMILIES_V2}


@dataclass(frozen=True)
class Scene:
    """One scene of the suite. ``case`` builds the simulator case (truth included); a decider
    never sees it."""

    scene_id: str
    split: str
    robot: str
    goal: str
    family: str
    seed: str
    situation: Mapping[str, Any] = field(default_factory=dict)
    #: For a look-alike pair: the other scene's id.
    twin: str | None = None

    def case(self, rig: Any) -> TabletopCase:
        situation = dict(self.situation)
        twin = situation.pop("looks", None) if self.family == "twins" else None
        case = generate_case(rig, self.seed, self.goal, **situation)
        if twin == "b":
            case = twin_of(rig, case)
        return case

    def describe(self) -> dict[str, Any]:
        return {
            "scene_id": self.scene_id,
            "robot": self.robot,
            "goal": self.goal,
            "family": self.family,
            "situation": dict(self.situation),
            "twin": self.twin,
        }


def split_prefix(split: str, suite: str = SUITE) -> str:
    if suite not in SUITES:
        raise SystemExit(f"unknown suite {suite!r}: {', '.join(SUITES)}")
    if split == "heldout":
        prefix = os.environ.get(HELDOUT_ENV)
        if not prefix:
            raise SystemExit(
                f"the held-out split needs its secret seed prefix in {HELDOUT_ENV}; only its"
                " keeper sets it"
            )
        return prefix + HELDOUT_TAG[suite]
    if split not in SUITE_SPLITS[suite]:
        raise SystemExit(f"unknown split {split!r}: practice, dev or heldout")
    return SUITE_SPLITS[suite][split]


def _scene(split: str, prefix: str, robot: str, goal: str, family: Family, k: int) -> list[Scene]:
    seed = f"{prefix}:{robot}:{goal}:{family.name}:{k}"
    situation = dict(family.situation)
    if family.cycle:
        situation.update(family.cycle[k % len(family.cycle)])
    if goal == "close_drawer" and situation.get("trouble") in ("slip", "miss"):
        situation["trouble"] = "stuck"  # a push has no grip to lose
    base = f"{robot}-{goal.split('_')[0]}-{family.name}-{k}"
    if family.name == "twins":
        a = Scene(f"{base}a", split, robot, goal, family.name, seed, {**situation, "looks": "a"})
        b = Scene(f"{base}b", split, robot, goal, family.name, seed, {**situation, "looks": "b"})
        return [
            Scene(a.scene_id, split, robot, goal, family.name, seed, a.situation, b.scene_id),
            Scene(b.scene_id, split, robot, goal, family.name, seed, b.situation, a.scene_id),
        ]
    return [Scene(base, split, robot, goal, family.name, seed, situation)]


def build_suite(
    split: str = "dev",
    scenes: int = 300,
    robots: Iterable[str] = ("panda", "spot", "g1"),
    families: Iterable[str] | None = None,
    rigs: Mapping[str, Any] | None = None,
    suite: str = SUITE,
) -> list[Scene]:
    """About ``scenes`` scenes: the same number for every family (challenge), and within a
    family spread evenly over the robots and goals that can play it. A scene whose case cannot
    be drawn (no layout the words can describe, no twin) is skipped for the next index, so the
    counts hold; that needs ``rigs`` (robot name -> rig), else cases are drawn when played."""
    prefix = split_prefix(split, suite)
    robots = list(robots)
    own = {f.name for f in SUITES[suite]}
    if families is not None and not set(families) <= own:
        raise SystemExit(f"not in {suite}: {', '.join(sorted(set(families) - own))}")
    wanted = [FAMILY[name] for name in families] if families is not None else list(SUITES[suite])
    combos = {
        family.name: [
            (robot, goal) for robot in robots for goal in ROBOT_GOALS[robot] if goal in family.goals
        ]
        for family in wanted
    }
    wanted = [f for f in wanted if combos[f.name]]
    if not wanted:
        return []
    turns = {f.name: 0 for f in wanted}
    index: dict[tuple[str, str, str], int] = {}
    out: list[Scene] = []
    misses = 0
    turn = 0
    while len(out) < scenes and misses < 200 * len(wanted):
        family = wanted[turn % len(wanted)]
        turn += 1
        robot, goal = combos[family.name][turns[family.name] % len(combos[family.name])]
        turns[family.name] += 1
        key = (family.name, robot, goal)
        k = index.get(key, 0)
        index[key] = k + 1
        drawn = _scene(split, prefix, robot, goal, family, k)
        if rigs is not None and not all(_drawable(s, rigs[robot]) for s in drawn):
            misses += 1
            turns[family.name] -= 1  # same robot and goal again, next index
            continue
        out.extend(drawn)
    return out


def _drawable(scene: Scene, rig: Any) -> bool:
    try:
        scene.case(rig)
    except ValueError:
        return False
    return True


def truth_handles(rig: Any, case: TabletopCase) -> list[dict[str, Any]]:
    """Each drawer's handle as words see it (colour, size, level, side), in ``case.drawers``
    order. Simulator truth: for building scenes and scoring only."""
    drawers = case.drawers
    sizes = size_labels([d.handle_m for d in drawers])
    chests = sorted({d.chest for d in drawers})
    sides: dict[int, str | None] = {c: None for c in chests}
    if len(chests) == 2:
        lateral = {c: _lateral(rig, next(d for d in drawers if d.chest == c)) for c in chests}
        left = max(chests, key=lambda c: lateral[c])
        sides = {c: ("left" if c == left else "right") for c in chests}
    return [
        {
            "colour": d.color,
            "size": sizes[k],
            "level": None if d.levels == 1 else ("top" if d.level == 1 else "bottom"),
            "side": sides[d.chest],
        }
        for k, d in enumerate(drawers)
    ]


def twin_of(rig: Any, case: TabletopCase) -> TabletopCase:
    """The look-alike twin of a scene: the same room and the very same words, with the looks of
    the meant handle and another one swapped so the words now pick out a different handle.
    ``ValueError`` when the words do not depend on looks (top, left) or no swap works."""
    words = parse_request(case.request)
    if not (words.colour or words.size):
        raise ValueError("the request does not name a look")
    drawers = list(case.drawers)
    meant = next(k for k, d in enumerate(drawers) if d.name == case.target_drawer)
    for other in range(len(drawers)):
        if other == meant:
            continue
        swapped = list(drawers)
        a, b = drawers[meant], drawers[other]
        swapped[meant] = replace(a, color=b.color, handle_m=b.handle_m)
        swapped[other] = replace(b, color=a.color, handle_m=a.handle_m)
        trial = replace(case, drawers=tuple(swapped))
        fits = matching(words, truth_handles(rig, trial))
        if fits == [other]:
            return replace(
                trial,
                target_drawer=swapped[other].name,
                case_id=case.case_id + "-twin",
            )
    raise ValueError("no swap makes a twin")
