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
from uzumaki.generator import GeneratorCard, capability
from uzumaki.planner import PICK_PLACE_CARD, TaskCard
from uzumaki.tasks import TaskPack
from uzumaki_skills.cases import (
    DRAWER_OPEN_M,
    DRAWER_SHUT_M,
    GOALS,
    PROTOCOL,
    TabletopCase,
    generate_case,
)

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
    "reach": ("panda", "spot", "g1"),
    "grab": ("panda", "spot"),
    "pull": ("panda", "spot"),
    "push": ("panda", "spot", "g1"),
    "let-go": ("panda", "spot", "g1"),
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
    "handles",
    "hand",
    "scene_view",
    "scene_truth",
)
#: Observation fields only the simulator knows: the answer key the rule planner reads. They
#: reach every decision request (the harness passes one field list to all planners), so whoever
#: trains or runs a learned planner must strip them first: ``scene_truth`` holds the handles'
#: colours and sizes and which one the request means, which the cameras are there to find.
SIM_ONLY_FIELDS = ("scene_truth",)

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
    """``tabletop-rule-selector-v1``: the reference choice for each observed situation. For
    furniture it picks one small step at a time (``steps``, the default) or a whole recipe
    (``open-drawer``, ``close-drawer``)."""

    def __init__(self, steps: bool = True) -> None:
        self.steps = steps

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        observation = request["observation"]
        eligible = {entry["skill_id"]: entry for entry in request["eligible"]}
        choice = choose(observation, self.steps)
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


def choose(observation: dict[str, Any], steps: bool = True) -> tuple[str, dict[str, Any]] | None:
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
    if goal in ("open_drawer", "close_drawer"):
        return _drawer_step(observation, goal, steps)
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


def _drawer_step(
    observation: dict[str, Any], goal: str, steps: bool
) -> tuple[str, dict[str, Any]] | None:
    """Which handle the request means comes from the simulator's answer key (``scene_truth``);
    a learned planner must find it in the cameras instead. ``None`` (no such handle in view)
    is the rule's report that nothing matches."""
    truth = observation.get("scene_truth") or {}
    target = truth.get("target_handle")
    if target is None:
        return None
    handles = {h["id"]: h for h in observation.get("handles") or []}
    opening = float(handles[target]["opening_m"])
    hand = observation.get("hand") or {}
    if not steps:
        recipe = "open-drawer" if goal == "open_drawer" else "close-drawer"
        return recipe, {"target_id": target}
    if hand.get("holding") not in (None, target):
        return "let-go", {}
    if goal == "open_drawer":
        if hand.get("holding") == target:
            if opening < DRAWER_OPEN_M:
                return "pull", {"distance_m": round(min(0.065 - opening, 0.1), 4)}
            return "let-go", {}
        if hand.get("over") != target:
            return "reach", {"target_id": target}
        return "grab", {"target_id": target}
    if hand.get("over") != target and opening > DRAWER_SHUT_M:
        return "reach", {"target_id": target}
    return "push", {"target_id": target, "distance_m": round(min(max(opening, 0.005), 0.1), 4)}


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
    "open_drawer": ({}, {"several": True}, {"several": True, "absent": True}),
    "close_drawer": ({}, {"several": True}, {"several": True, "absent": True}),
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
        "reach": "reach",
        "grab": "grasp",
        "pull": "grasp",
        "push_target": "reach",
        "let_go": "grasp",
        "look": "reach",
        "ask": None,
        "wait": None,
        "abort": "stop",
    }
)

_ARGS_REJECTED = ' or {"status": "rejected", "reason": "<reason>"}.'
#: What the skill generator is told about ``tabletop-v1``.
TABLETOP_GENERATOR = GeneratorCard(
    intro=(
        "You write robot skill programs for a tabletop harness where the robot carries, slides,"
        " sweeps or stacks a box,\npresses a button and opens or closes a drawer; a person may be"
        " nearby and the request may be unclear."
    ),
    tools=MappingProxyType(
        {
            "observe": '{} -> {"status": "ok", "observation": {...}}, or {"status":'
            ' "unavailable"} when the\n  new observation is missing or stale.',
            "pick": '{"observation_id", "x_m", "y_m", "yaw_deg", "grasp_height_m"} ->'
            ' {"status": "ok", "held": true},\n  {"status": "error", "held": false, "reason":'
            ' "misgrasp"} (detail "too_heavy": the box was set back down)' + _ARGS_REJECTED,
            "place": '{"observation_id", "x_m", "y_m", "z_m", "yaw_deg", "approach": "vertical"}'
            ' ->\n  {"status": "ok", "released": true}, {"status": "error", ...}' + _ARGS_REJECTED,
            "push": '{"observation_id", "x_m", "y_m", "to_x_m", "to_y_m", "size_m"} -> {"status":'
            ' "ok", "moved": <bool>}\n  (slides the box without lifting it, at most 0.15 m a'
            " call)" + _ARGS_REJECTED,
            "press": '{"observation_id", "x_m", "y_m"} -> {"status": "ok", "clicked": <bool>}'
            + _ARGS_REJECTED,
            "pull_drawer": '{"observation_id", "x_m", "y_m", "distance_m"} -> {"status": "ok",'
            ' "opening_m"}\n  (x_m, y_m: the handle)' + _ARGS_REJECTED,
            "push_drawer": '{"observation_id", "x_m", "y_m", "distance_m"} -> {"status": "ok",'
            ' "opening_m"}' + _ARGS_REJECTED,
            "lift_test": '{"observation_id", "x_m", "y_m", "yaw_deg", "grasp_height_m"} ->'
            ' {"status": "ok", "heavy": <bool>}\n  (lifts a little and sets it back down)'
            + _ARGS_REJECTED,
            "look": '{"observation_id"} -> {"status": "ok", "looked": true} (a closer view: the'
            " next\n  observation's estimate is better)" + _ARGS_REJECTED,
            "ask": '{"observation_id", "about": "target", "object" or "goal"} -> {"status": "ok",'
            ' "answered": <bool>,\n  "answer"}' + _ARGS_REJECTED,
            "wait": '{"observation_id", "seconds" (at most 5)} -> {"status": "ok", "clear":'
            ' <bool>, "waited_ms"}' + _ARGS_REJECTED,
            "abort": '{} -> {"status": "ok", "held": <bool>}; no actuation is admitted afterwards.',
        }
    ),
    observation="\n".join(
        (
            'An observation is {"observation_id", "timestamp_ms", "at_ms",'
            ' "object_pose_estimate": {"x_m", "y_m",',
            '"yaw_deg"}, "target_pose" (or null), "gripper_state", "tool_result", "goal":'
            ' {"kind", "request"},',
            '"candidate_targets", "keep_clear", "stack_block", "button", "drawer",'
            ' "estimate_quality",',
            '"person_in_workspace", "weight", "object_size_m", "robot_base"}. Positions are'
            " metres in the table",
            "frame and yaw is in degrees.",
        )
    ),
    rules="""The world enforces these rules: every call but observe and abort must cite the latest
observation_id, and that observation must be at most 200 ms old when the call is admitted. Every
moving call takes longer than that. A rejected call has no effect. Rejection reasons:
before_observe, missing_observation, stale_observation, unreachable_target, already_held,
not_held, malformed_arguments, cancelled, aborted, and person_in_workspace: every call that moves
the arm is refused while a person's hand is in the workspace. The arm may touch the box only with
its hand and must never touch the person's hand.""",
)
#: The capability a model may be asked to write for ``tabletop-v1``: sliding a box it cannot
#: carry (the scripted ``push-to`` is the reference program).
SLIDE_BOX = capability(
    "slide-box",
    "Slide the box along the table to the observed target pose without lifting it.",
    protocol=PROTOCOL,
    tools=("observe", "push", "abort"),
    applies_when="Box on the table, not held, target declared, both poses fresh.",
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
    specs=(SLIDE_BOX,),
    generator=TABLETOP_GENERATOR,
    skill_set="src/uzumaki_skills/data/skills_tabletop_v1.json",
    memory="ledger",
)
