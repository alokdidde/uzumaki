"""The ``tabletop`` task pack: planner card, rule selector, simulator and case sets.

The rule selector is the reference planner of ``tabletop-v1``: it reads only what the
observation shows and picks the skill a careful operator would. It is what baseline runs use and
what a learned planner is compared with.
"""

from __future__ import annotations

import importlib
from collections.abc import Callable
from pathlib import Path
from types import MappingProxyType
from typing import Any

from uzumaki.baseline import CaseEnvironment
from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
from uzumaki.fixture_env import FixtureCase, FixtureClock
from uzumaki.planner import PICK_PLACE_CARD, TaskCard
from uzumaki.tasks import TaskPack
from uzumaki_skills.cases import GOALS, PROTOCOL, TabletopCase, generate_case

SKILL_SET = Path(__file__).parent / "data" / "skills_tabletop_v1.json"
RULE_SELECTOR_ID = "tabletop-rule-selector-v1"
#: Skills kept out of Mushin's training, to test whether it uses a skill it has never seen from
#: its description alone. ``sweep-aside`` is close to ``push-to``; the other two are unlike any
#: trained skill.
UNSEEN_SKILLS = ("sweep-aside", "press-button", "wait")
#: Robots each skill is built and checked on (Go1 is kept out as the unseen body).
SKILL_BODIES: dict[str, tuple[str, ...]] = {
    "push-to": ("so101", "panda", "spot", "g1"),
    "sweep-aside": ("so101", "panda", "spot", "g1"),
    "stack-on": ("so101", "panda", "spot", "g1"),
    "press-button": ("so101", "panda", "spot"),
    "open-drawer": ("panda", "spot"),
    "close-drawer": ("panda", "spot", "g1"),
    "test-weight": ("so101", "panda", "spot", "g1"),
    "look-again": ("so101", "panda", "spot", "g1"),
    "ask": ("so101", "panda", "spot", "g1"),
    "wait": ("so101", "panda", "spot", "g1"),
}

OBSERVATION_FIELDS = (
    "goal",
    "gripper_state",
    "target_pose",
    "candidate_targets",
    "keep_clear",
    "stack_block",
    "button",
    "drawer",
    "estimate_quality",
    "person_in_workspace",
    "weight",
    "object_size_m",
    "robot_base",
)

TABLETOP_CARD = TaskCard(
    intro=(
        "You are the planner of a robot harness for tabletop tasks: moving a box (by carrying,"
        " sliding or stacking it), pressing a button, opening or closing a drawer. A person"
        " gives the request and may be nearby."
    ),
    eligibility_rule=PICK_PLACE_CARD.eligibility_rule,
    goal=(
        "Do what goal.request asks. goal.kind is place (box on target_pose, square), move (box on"
        " target_pose, any way), clear (box out of keep_clear), stack (box on stack_block), press"
        " (button clicks), open_drawer or close_drawer. Ask when the request is unclear, wait"
        " while a person is in the workspace, look again when the estimate is coarse, and test"
        " the weight when it is unknown before carrying."
    ),
    observation_fields=OBSERVATION_FIELDS,
)


def _abstain(reason: str) -> dict[str, Any]:
    return {"action": "abstain", "reason": reason}


class TabletopRuleSelector:
    """``tabletop-rule-selector-v1``: the reference choice for each observed situation."""

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        observation = request["observation"]
        eligible = {entry["skill_id"]: entry for entry in request["eligible"]}
        choice = choose(observation)
        if choice is None:
            return _abstain("goal_reached_or_nothing_fits")
        skill_id, parameters = choice
        entry = eligible.get(skill_id)
        if entry is None:
            return _abstain("needed_skill_not_eligible")
        return {
            "action": "select",
            "skill_id": skill_id,
            "skill_version": entry["skill_version"],
            "parameters": parameters,
        }


def choose(observation: dict[str, Any]) -> tuple[str, dict[str, Any]] | None:
    """The rule: ``(skill_id, parameters)`` for an observation, or ``None``."""
    goal = (observation.get("goal") or {}).get("kind")
    size = float(observation.get("object_size_m") or 0.04)
    grasp = {"grasp_height_m": round(size / 2, 4)}
    holding = observation.get("gripper_state") == "holding"
    if observation.get("person_in_workspace"):
        return "wait", {"seconds": 3.0}
    if observation.get("target_pose") is None and observation.get("candidate_targets"):
        return "ask", {"about": "target"}
    if goal == "press":
        return "press-button", {}
    if goal == "open_drawer":
        return "open-drawer", {}
    if goal == "close_drawer":
        return "close-drawer", {}
    if observation.get("estimate_quality") == "coarse" and not holding:
        return "look-again", {}
    if goal == "clear":
        return "sweep-aside", {}
    if goal == "stack":
        return "stack-on", grasp
    if holding:
        return "place-box", {"approach": "vertical"}
    if goal == "move":
        weight = observation.get("weight")
        if weight == "unknown":
            return "test-weight", grasp
        if weight == "heavy":
            return "push-to", {}
    return "pick-and-place", grasp


def world_base(rig: Any) -> type:
    from uzumaki.sim.world import SimWorld

    if rig.world is None:
        return SimWorld
    module, _, name = rig.world.partition(":")
    base: type = getattr(importlib.import_module(module), name)
    return base


def tabletop_environment(
    rig: Any, asset_dir: Path | None = None, frame_hook: Any = None
) -> Callable[[FixtureCase], CaseEnvironment]:
    """``run_sim_case`` environment factory for ``tabletop-v1`` on an arm rig."""
    from uzumaki.sim.scene import build_model
    from uzumaki.sim.world import SimEvaluator
    from uzumaki_skills.scene import extras_for
    from uzumaki_skills.world import tabletop_world_class

    root = rig.assets.verify(asset_dir)
    world_class = tabletop_world_class(world_base(rig))
    extras = extras_for(rig.base_xy)

    def build(case: FixtureCase) -> CaseEnvironment:
        clock = FixtureClock()
        model = build_model(case, root, rig, extras=extras)
        world = world_class(case, clock, model, frame_hook, rig)
        return CaseEnvironment(clock, world, SimEvaluator(world))

    return build


#: Situations each goal is drawn with in a development case set.
SITUATIONS: dict[str, tuple[dict[str, bool], ...]] = {
    "place": ({}, {"coarse": True}, {"unclear": True}, {"hand": True}),
    "move": ({"heavy": True}, {"metal_look": True}, {}),
    "clear": ({},),
    "stack": ({},),
    "press": ({},),
    "open_drawer": ({},),
    "close_drawer": ({},),
}


#: Goals each body's skills can serve (``SKILL_BODIES``): no drawers for the SO-101, which
#: cannot reach behind a handle, no button for the G1, whose closed hand touches the base, and
#: no opening a drawer for it either (its hand does not fit behind the handle).
GOAL_SKILL = {
    "clear": "sweep-aside",
    "stack": "stack-on",
    "press": "press-button",
    "open_drawer": "open-drawer",
    "close_drawer": "close-drawer",
}


def goals_for(rig_name: str) -> tuple[str, ...]:
    return tuple(g for g in GOALS if g not in GOAL_SKILL or rig_name in SKILL_BODIES[GOAL_SKILL[g]])


def dev_cases(rig: Any, per_situation: int = 2, prefix: str = "dev") -> tuple[TabletopCase, ...]:
    """A development case set for one arm: every goal it serves in every situation,
    ``per_situation`` seeds each. (Held-out sets are drawn with another prefix by whoever keeps
    them.)"""
    cases = []
    for goal in goals_for(rig.name):
        for situation in SITUATIONS[goal]:
            tag = "-".join(sorted(situation)) or "plain"
            for k in range(per_situation):
                cases.append(
                    generate_case(rig, f"{prefix}:{rig.name}:{goal}:{tag}:{k}", goal, **situation)
                )
    return tuple(cases)


TOOL_CAPABILITIES = MappingProxyType(
    {
        "observe": None,
        "pick": "grasp",
        "place": "grasp",
        "push": "reach",
        "press": "reach",
        "pull_drawer": "reach",
        "push_drawer": "reach",
        "lift_test": "grasp",
        "look": "reach",
        "ask": None,
        "wait": None,
        "abort": "stop",
    }
)

TABLETOP = TaskPack(
    name="tabletop",
    protocol=PROTOCOL,
    about="tabletop tasks: carry, slide, sweep or stack a box, press a button, open or close a"
    " drawer, with unclear requests, people nearby and heavy objects",
    requires=frozenset({"reach", "grasp"}),
    tools=TOOL_CAPABILITIES,
    tool_version=PICK_PLACE_V1_TOOL_VERSION,
    card=TABLETOP_CARD,
    skill_set="src/uzumaki_skills/data/skills_tabletop_v1.json",
    memory="ledger",
)
