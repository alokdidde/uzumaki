"""Fetch a fruit by name: a spoken-style request, Gemma plans and decides, the cameras find it.

    python -m uzumaki.sim.fruit_fetch --request "Could you bring me the orange?" \\
        --fruit orange --layout touching --base-url http://127.0.0.1:8080/v1 --video out.mp4

The chain, and what does each part:

1. **Plan** (Gemma 4 E2B, the planning model): the request becomes a filled-in form, constrained
   by a JSON schema: the object to fetch as a word, the steps from the robot's skills, a sentence
   to say. Code checks the form (a pick and a place, an object word) and asks once more if not.
2. **Find by name** (YOLOE-26 + depth + Gemma naming, ``uzumaki.sim.fruit.NamedEye``): the word
   goes to the eyes. YOLOE marks each object's pixels, 3D clusters the depth camera finds fill in
   what it missed, Gemma names each numbered close-up, and the depth camera measures position,
   width and height. The head camera looks first; before the grip the wrist camera looks again
   from above the chosen object.
3. **Decide** (Gemma 4 E2B as the decision model, standing in for Mushin): the unchanged
   ``fetch-v1`` goal loop (``ModelPlanner`` with constrained output) chooses each skill call
   (observe, go_to, pick, place) from the observations, and what to do after a failure.
4. **Move**: the skills turn the measured place into hand moves, inverse kinematics into joint
   angles; the gripper opens to the measured width and closes until the fingers stall.

The scenario's fruit (``--fruit``) is what the evaluator scores, through the true state the robot
side cannot read. If the planner understands a different word, the robot looks for that word.

Still given by the simulator (as in camera mode, ``uzumaki.sim.camera_mode``): the robot's base
pose, the table layout, the target spot as numbers, the floor height.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

from uzumaki import baseline
from uzumaki.baseline import BASELINE_SKILL_BODIES, MODEL_BUDGETS, CaseEnvironment, run_case
from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
from uzumaki.fixture_env import FETCH_PROTOCOL, PROTOCOL_TOOLS
from uzumaki.gateway import GatewayProvider
from uzumaki.perception.grounding import ChatNamer, JagGrounder, YoloeGrounder
from uzumaki.perception.relations import RELATIONS
from uzumaki.planner import FETCH_CARD, ModelPlanner, TaskCard
from uzumaki.registry import load_snapshot
from uzumaki.sim.fruit import LAYOUTS, VOCABULARY, FruitScene, new_fruit_world, new_layout
from uzumaki.sim.world import SimEvaluator

#: The decision model's task card: the fetch card with the order of skills and how to choose the
#: grasp height spelled out (earlier live runs with Gemma 4 E2B needed both).
FRUIT_CARD = TaskCard(
    intro=FETCH_CARD.intro.replace("the object is", "the object (asked for by name) is"),
    eligibility_rule=FETCH_CARD.eligibility_rule,
    goal=FETCH_CARD.goal
    + " The object_pose_estimate is the object asked for, found by the robot's cameras. Read"
    " gripper_state first. If it is holding, the object is in the hand (its estimate is where it"
    " was seen last): choose go-to with to=target when within_reach.target is false, otherwise"
    " place-box. If it is open: choose go-to with to=object when within_reach.object is false,"
    " otherwise pick-box with grasp_height_m set to observation.target_pose.z_m (half the"
    " measured height).",
    observation_fields=FETCH_CARD.observation_fields,
)

SKILLS = ("go_to", "pick", "place")
FETCH_SKILLS = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "skills_fetch_v1.json"
PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "object": {"type": "string"},
        "steps": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "skill": {"type": "string", "enum": list(SKILLS)},
                    "what": {"type": "string", "enum": ["the object", "the red mark"]},
                },
                "required": ["skill", "what"],
            },
        },
        "which": {"type": "string", "enum": list(RELATIONS)},
        "relative_to": {"type": "string"},
        "say": {"type": "string"},
    },
    "required": ["object", "which", "relative_to", "steps", "say"],
}
PLAN_SYSTEM = (
    "You plan for a mobile robot with one arm, standing near two tables. Its skills: go_to (drive"
    " to where 'the object' or 'the red mark' is), pick (pick up the object), place (put the held"
    " object on the red mark, where the person collects it). The red mark is on the other table,"
    " out of reach from the first: after the pick, the robot must go_to the red mark before it"
    " can place. Turn the person's request into steps, ending with the place. 'object' is the"
    " one thing to fetch: one or two lowercase words, the name only (no colour or article"
    " unless needed to tell it apart; 'fruit' when the person names none). 'which' is 'any' when"
    " the object is named, otherwise how the person picks it: leftmost, rightmost, nearest,"
    " farthest (from the robot), or left of, right of, next to another thing, named in"
    " 'relative_to' (else empty). Left and right are as the robot sees the table. 'say' is one"
    " short sentence the robot says back. Answer only with JSON."
)


def check_form(form: dict[str, Any], holding: bool = False) -> list[str]:
    """What is wrong with the planner's form (empty: nothing). A good form is tidied in place:
    the object word lower-cased without an article, and steps after the place dropped (kept
    under ``dropped_steps``). ``holding``: the robot already holds the object (a new sequence
    after a failure), so the steps need no pick."""
    word = str(form.get("object", "")).strip().lower().removeprefix("the ").strip()
    steps = [s for s in form.get("steps", []) if isinstance(s, dict)]
    skills = [step.get("skill") for step in steps]
    problems = []
    if not word or len(word.split()) > 2:
        problems.append("object must be one or two words")
    if "place" not in skills or ("pick" not in skills and not holding):
        problems.append("steps need a pick and a place")
    elif "pick" in skills and skills.index("pick") > skills.index("place"):
        problems.append("the pick must come before the place")
    else:
        start = skills.index("pick") + 1 if "pick" in skills else 0
        between = steps[start : skills.index("place")]
        if not any(s.get("skill") == "go_to" and s.get("what") == "the red mark" for s in between):
            # The red mark is on the other table: the robot must drive there with the object.
            problems.append("after the pick, go_to the red mark before the place")
    which = form.get("which", "any")
    relative_to = str(form.get("relative_to", "")).strip().lower().removeprefix("the ").strip()
    if which not in RELATIONS:
        problems.append(f"which must be one of {list(RELATIONS)}")
    elif which in ("left of", "right of", "next to") and not relative_to:
        problems.append("relative_to must name the other thing")
    if problems:
        return problems
    form["relative_to"] = relative_to if which in ("left of", "right of", "next to") else ""
    first_place = skills.index("place")
    if first_place < len(steps) - 1:
        form["dropped_steps"] = steps[first_place + 1 :]
    form["steps"] = steps[: first_place + 1]
    form["object"] = word
    return []


def plan(
    base_url: str,
    request: str,
    model: str = "gemma",
    situation: str = "",
    holding: bool = False,
) -> dict[str, Any]:
    """Ask the planning model for the form; code checks it and asks once more if it is wrong.
    ``situation``: what happened so far (a new sequence after a failed step)."""
    problems: list[str] = []
    base = request if not situation else f"{request}\n{situation}"
    for _ in range(3):
        text = base if not problems else f"{base}\n(Earlier answer was wrong: {problems})"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": PLAN_SYSTEM},
                {"role": "user", "content": text},
            ],
            "temperature": 0,
            "max_tokens": 300,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "plan", "schema": PLAN_SCHEMA},
            },
        }
        started = time.perf_counter()
        http = urllib.request.Request(
            base_url.rstrip("/") + "/chat/completions",
            json.dumps(payload).encode(),
            {"Content-Type": "application/json", "User-Agent": "uzumaki-fruit/1.0"},
        )
        with urllib.request.urlopen(http, timeout=600) as response:
            body = json.load(response)
        seconds = time.perf_counter() - started
        try:
            form = json.loads(body["choices"][0]["message"]["content"])
        except (KeyError, ValueError):
            problems = ["not JSON"]
            continue
        problems = check_form(form, holding)
        if not problems:
            form["seconds"] = round(seconds, 2)
            form["usage"] = body.get("usage", {})
            return dict(form)
    raise RuntimeError(f"the planner's form stayed wrong: {problems}")


GATE_SCHEMA = {
    "type": "object",
    "properties": {
        "decision": {"type": "string", "enum": ["go", "retry", "stop"]},
        "reason": {"type": "string"},
    },
    "required": ["decision", "reason"],
}
GATE_SYSTEM = (
    "You are the decision model of a robot. Before each step of its plan you look at the robot's"
    " camera picture and its readings and decide: 'go' (do the next step as planned), 'retry'"
    " (the last step failed: do it again), or 'stop' (something is wrong that a retry will not"
    " fix: stop and tell the person). Answer only with JSON."
)
#: Each plan step as a fetch-v1 skill call; ``None`` parameters are filled in from the observation.
STEP_SKILLS: dict[tuple[str, str], tuple[str, dict[str, Any] | None]] = {
    ("go_to", "the object"): ("go-to", {"to": "object"}),
    ("go_to", "the red mark"): ("go-to", {"to": "target"}),
    ("pick", "the object"): ("pick-box", None),
    ("pick", "the red mark"): ("pick-box", None),
    ("place", "the object"): ("place-box", {}),
    ("place", "the red mark"): ("place-box", {}),
}


def _done(step: dict[str, Any], observation: dict[str, Any]) -> bool:
    """Whether the robot's readings say a plan step needs no doing now."""
    holding = observation.get("gripper_state") == "holding"
    reach = observation.get("within_reach") or {}
    skill, what = step["skill"], step["what"]
    if skill == "go_to" and what == "the object":
        return holding or bool(reach.get("object"))
    if skill == "go_to":
        return holding and bool(reach.get("target"))
    if skill == "pick":
        return holding
    return False


#: Decisions an attempt may take in a fetch (the harness default is 4, exactly the plan).
FETCH_DECISIONS_PER_ATTEMPT = 6

#: Failures of the same step in a row after which the robot stops and tells the person.
MAX_FAILURES = 3


def check_decision(failed: bool, dropped: bool, failures: int) -> str | None:
    """The decision code makes whatever the decision model would say (``None``: ask the model).
    A held object that is no longer held, without a place, was dropped: the robot cannot see
    where it went, so it stops. A step that failed ``MAX_FAILURES`` times in a row stops too."""
    if dropped:
        return "stop"
    if failed and failures >= MAX_FAILURES:
        return "stop"
    return None


class PlanFollower:
    """Decision source for the goal loop that follows the planner's steps, with a decision model
    deciding before each: go, retry or stop (Gemma 4 E2B here, standing in for Mushin).

    Code keeps the plan state: the next step is the first one the robot's readings do not show as
    done (gripper state, what is within reach). The decision model sees the request, the plan,
    the next step, the last step's result and the robot's latest camera picture, and gives one of
    three words. 'retry' is accepted only after a failed step; 'stop' ends the episode."""

    def __init__(self, base_url: str, model: str, form: dict[str, Any], world: Any) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.form = form
        self.world = world
        self.calls: list[dict[str, Any]] = []
        self.model_version = f"plan-follower+{model}"
        self._last: dict[str, Any] | None = None
        self._failures = 0
        self._held = False
        self._looked_again = False
        #: Set when the object was looked for twice and not seen.
        self.not_found = False
        #: Code checks around the decision model's word (logged per decision).
        self.overrides: list[dict[str, Any]] = []

    def bind(self, run: Any) -> None:
        self._run = run

    def _outcome(self) -> tuple[str, bool]:
        """The last step and what came of it, from the robot's own records."""
        world = self.world
        if self._last is None:
            return "none yet", False
        step = f"{self._last['skill']} {self._last['what']}"
        if self._last["skill"] == "pick" and world.grips:
            verdict = world.grips[-1].verdict or "no grip check"
            return f"{step}: {verdict}", not verdict.startswith("holding")
        result = getattr(world, "_last_result", None) or "done"
        failed = result not in ("arrived", "done", "picked", "placed", "released", None)
        return f"{step}: {result}", failed

    def _picture(self) -> bytes | None:
        import cv2

        looks = [look for look in self.world.looks if look.camera == "head"]
        if not looks:
            return None
        image = cv2.resize(looks[-1].frame.colour, (640, 360), interpolation=cv2.INTER_AREA)
        ok, jpeg = cv2.imencode(".jpg", image[:, :, ::-1])
        return jpeg.tobytes() if ok else None

    def _ask(self, text: str) -> dict[str, Any]:
        import base64

        content: list[dict[str, Any]] = []
        picture = self._picture()
        if picture is not None:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {
                        "url": "data:image/jpeg;base64," + base64.b64encode(picture).decode()
                    },
                }
            )
        content.append({"type": "text", "text": text})
        payload = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": GATE_SYSTEM},
                {"role": "user", "content": content},
            ],
            "temperature": 0,
            "max_tokens": 160,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "gate", "schema": GATE_SCHEMA},
            },
        }
        http = urllib.request.Request(
            self.url,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json", "User-Agent": "uzumaki-fruit/1.0"},
        )
        started = time.perf_counter()
        with urllib.request.urlopen(http, timeout=600) as response:
            body = json.load(response)
        seconds = time.perf_counter() - started
        try:
            answer = json.loads(body["choices"][0]["message"]["content"])
        except (KeyError, ValueError):
            answer = {"decision": "stop", "reason": "unreadable answer"}
        entry: dict[str, Any] = {
            "seconds": round(seconds, 2),
            "answer": json.dumps(answer),
            "prompt": text,
        }
        self.calls.append(entry)
        self.world.last_decision = entry
        return dict(answer)

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        observation = request["observation"]
        steps = self.form["steps"]
        outcome, failed = self._outcome()
        if self._last is not None and self._last["skill"] == "place" and not failed:
            # The last step is done: the robot put the object down. Its readings cannot show
            # that (an open gripper looks like the start), so the plan ends here.
            return {"action": "abstain", "reason": f"plan finished: {outcome}"}
        pending = [step for step in steps if not _done(step, observation)]
        if not pending:
            return {"action": "abstain", "reason": "every step of the plan is done"}
        step = pending[0]
        missing = (
            step["skill"] == "go_to"
            and step["what"] == "the object"
            and observation.get("gripper_state") != "holding"
            and getattr(self.world, "estimate", True) is None
        )
        if missing and self._looked_again:
            # Seen from the start and again up close: it is not there. Tell the person.
            self.not_found = True
            self.overrides.append({"outcome": outcome, "decision": "stop", "by": "code"})
            return {
                "action": "abstain",
                "reason": f"not found: no {self.form['object']} in the camera pictures",
            }
        if missing:
            # Nothing by that name in sight: drive up to the table and look again first.
            self._looked_again = True
            outcome = f"{outcome}; no {self.form['object']} seen yet, looking again from nearer"
        text = (
            f"Request: {self.world.request}\n"
            f"Plan: {', '.join(f'{s["skill"]} {s["what"]}' for s in steps)}"
            f" (object = {self.form['object']})\n"
            f"Last step and result: {outcome}\n"
            f"Gripper: {observation.get('gripper_state')}; within reach:"
            f" {json.dumps(observation.get('within_reach'))}\n"
            f"Next step: {step['skill']} {step['what']}\n"
            "The picture is the robot's head camera. Decide: go, retry or stop."
        )
        holding = observation.get("gripper_state") == "holding"
        last_skill = None if self._last is None else self._last["skill"]
        dropped = self._held and not holding and last_skill not in (None, "place")
        self._held = holding
        self._failures = self._failures + 1 if failed else 0
        forced = check_decision(failed, dropped, self._failures)
        if forced is not None:
            # A limit code keeps, whatever the model says: no need to ask it.
            self.overrides.append({"outcome": outcome, "decision": forced, "by": "code"})
            answer = {"decision": forced, "reason": "code limit"}
        else:
            answer = self._ask(text)
        decision = answer.get("decision")
        if decision == "retry" and not failed:
            decision = "go"  # nothing failed: a retry is the next step
        if decision == "go" and failed:
            # The step failed: going on means doing it again, which is a retry.
            self.overrides.append({"outcome": outcome, "decision": "retry", "by": "code"})
            decision = "retry"
        if decision == "stop":
            return {"action": "abstain", "reason": f"decision model: {answer.get('reason', '')}"}
        if decision == "retry" and self._last is not None:
            step = self._last if not _done(self._last, observation) else step
        skill_id, listed = STEP_SKILLS[(step["skill"], step["what"])]
        parameters: dict[str, Any] | None = listed
        if parameters is None:
            parameters = {"grasp_height_m": float(observation["target_pose"]["z_m"])}
        self._last = step
        return {
            "action": "select",
            "skill_id": skill_id,
            "skill_version": 1,
            "parameters": dict(parameters),
            "reason": f"plan step {step['skill']} {step['what']}; decision model:"
            f" {decision}: {answer.get('reason', '')}",
        }


class SequenceRunner:
    """Two levels: the planning model writes the sequence of steps and the skills carry it out,
    with no decision model before each step. Code only checks whether a step worked (fingers,
    cameras); when one fails, what happened goes back to the planning model, which writes the
    next sequence from where the robot is now. At most ``max_plans`` sequences in all."""

    def __init__(
        self, base_url: str, model: str, form: dict[str, Any], world: Any, max_plans: int = 3
    ) -> None:
        self.base_url = base_url
        self.model = model
        self.form = form
        self.world = world
        self.max_plans = max_plans
        self.plans: list[dict[str, Any]] = [form]
        self.calls: list[dict[str, Any]] = []
        self.model_version = f"sequence-runner+{model}"
        self._next = 0
        self._last: dict[str, Any] | None = None
        self._follower = PlanFollower(base_url, model, form, world)

    def bind(self, run: Any) -> None:
        self._run = run

    def decide(self, decision_id: str, role: str, request: dict[str, Any]) -> dict[str, Any]:
        observation = request["observation"]
        self._follower._last = self._last
        outcome, failed = self._follower._outcome()
        if self._last is not None and self._last["skill"] == "place" and not failed:
            return {"action": "abstain", "reason": f"plan finished: {outcome}"}
        steps = self.form["steps"]
        if failed or self._next >= len(steps):
            if len(self.plans) >= self.max_plans:
                return {"action": "abstain", "reason": f"no plans left after: {outcome}"}
            holding = observation.get("gripper_state") == "holding"
            done = ", ".join(f"{s['skill']} {s['what']}" for s in steps[: self._next])
            situation = (
                f"Steps done so far: {done or 'none'}. Last step and result: {outcome}."
                f" The robot is {'holding the object' if holding else 'holding nothing'};"
                f" within reach: {json.dumps(observation.get('within_reach'))}."
                " Write the steps from here."
            )
            started = time.perf_counter()
            self.form = plan(self.base_url, self.world.request, self.model, situation, holding)
            self.form["object"] = self.plans[0]["object"]  # the same thing to fetch
            self.plans.append(self.form)
            self.world.plan = self.form
            entry = {
                "seconds": round(time.perf_counter() - started, 2),
                "answer": json.dumps({"new_steps": self.form["steps"]}),
                "prompt": situation,
            }
            self.calls.append(entry)
            self.world.last_decision = entry
            steps = self.form["steps"]
            self._next = 0
        step = steps[self._next]
        self._next += 1
        skill_id, listed = STEP_SKILLS[(step["skill"], step["what"])]
        parameters: dict[str, Any] | None = listed
        if parameters is None:
            parameters = {"grasp_height_m": float(observation["target_pose"]["z_m"])}
        self._last = step
        return {
            "action": "select",
            "skill_id": skill_id,
            "skill_version": 1,
            "parameters": dict(parameters),
            "reason": f"sequence step {step['skill']} {step['what']}",
        }


class DecisionLog:
    """Wraps the goal loop's provider: keeps every decision for the report and the video."""

    def __init__(self, inner: Any) -> None:
        self.inner = inner
        self.calls: list[dict[str, Any]] = []
        self.world: Any = None

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        return self.request_within(request, 600_000)

    def request_within(self, request: dict[str, Any], timeout_ms: int) -> dict[str, Any]:
        started = time.perf_counter()
        result: dict[str, Any] = self.inner.request_within(request, max(timeout_ms, 600_000))
        text = result.get("text") or result.get("content") or ""
        entry = {"seconds": round(time.perf_counter() - started, 2), "answer": text}
        self.calls.append(entry)
        if self.world is not None:
            self.world.last_decision = entry
        return result


def run(options: argparse.Namespace) -> dict[str, Any]:
    from uzumaki.sim.tidybot import RIG

    report: dict[str, Any] = {"request": options.request, "scored_fruit": options.fruit}
    form = plan(options.base_url, options.request, options.model)
    report["plan"] = form
    print(f"plan ({form['seconds']} s): {json.dumps(form)}")
    grounder: Any
    namer: ChatNamer | None
    if options.finder == "jag":
        # Jag finds the thing from the request's words alone: no list of names, no namer.
        grounder = JagGrounder(options.jag_url)
        namer = None
    else:
        grounder = YoloeGrounder(options.weights)
        namer = ChatNamer(options.base_url, options.model)
    fruits = LAYOUTS[options.layout]
    if options.scene_seed:
        fruits = new_layout(options.layout, options.scene_seed)
    scene = FruitScene(f"{options.layout}-{options.fruit}", fruits, options.fruit)
    vocabulary = tuple(dict.fromkeys([form["object"], *VOCABULARY]))
    video = None
    if options.video is not None:
        from uzumaki.sim.fruit_video import FruitVideo

        video = FruitVideo(options.video, (0.35, -0.15, -0.05, 2.1, 60.0, -32.0))
    trace: list[tuple[float, float]] = []

    def hook(model: Any, data: Any) -> None:
        # Scoring only: the true height of the scored fruit, every quarter second.
        if not trace or data.time - trace[-1][0] >= 0.25:
            body = model.body("box")
            trace.append((round(float(data.time), 2), round(float(data.xpos[body.id][2]), 4)))
        if video is not None:
            video(model, data)

    world, clock, case, scene = new_fruit_world(
        scene, RIG.assets.verify(), grounder, hook, namer, wanted_word=form["object"]
    )
    world.eye.vocabulary = vocabulary
    if form.get("which", "any") != "any":
        world.eye.relation = (form["which"], form.get("relative_to", ""))
    if options.missed_grips:
        # Injected fault: the first picks close above the fruit (felt by the fingers).
        case = dataclasses.replace(case, misgrasp_picks=options.missed_grips)
        world.case = case
    world.plan = form
    world.request = options.request
    snapshot = load_snapshot(
        FETCH_SKILLS, {tool: PICK_PLACE_V1_TOOL_VERSION for tool in PROTOCOL_TOOLS[FETCH_PROTOCOL]}
    )
    provider = DecisionLog(
        GatewayProvider(base_url=options.base_url, key_env=None, structured_output=True)
    )
    provider.world = world
    planner: Any
    if options.decider == "free":
        # Gemma chooses every skill call itself from the observation (the goal loop's model
        # planner), with no plan steps.
        planner = ModelPlanner(
            snapshot,
            options.model,
            frozenset(BASELINE_SKILL_BODIES),
            card=FRUIT_CARD,
            structured=True,
        )
    elif options.decider == "sequence":
        planner = SequenceRunner(options.base_url, options.model, form, world)
    else:
        planner = PlanFollower(options.base_url, options.model, form, world)
    if video is not None:
        video.world = world
        video.truth = world._initial_pose[:2]  # scoring only
        video.true_size = case.box_size_m  # scoring only

    def environment(_: Any) -> CaseEnvironment:
        return CaseEnvironment(clock, world, SimEvaluator(world))

    started = time.monotonic()
    # A fetch can need a step or two more than its four (look again from nearer, drive to the
    # object the closer view named): more decisions per attempt, for this run only.
    saved_limit = baseline.MAX_DECISIONS_PER_ATTEMPT
    baseline.MAX_DECISIONS_PER_ATTEMPT = FETCH_DECISIONS_PER_ATTEMPT
    try:
        result = run_case(
            case,
            snapshot,
            environment,
            selector=planner,
            planner_id=planner.model_version,
            budgets=MODEL_BUDGETS,
            provider=provider,
            protocol=FETCH_PROTOCOL,
        )
        if video is not None:
            video.hold(4.0)
    finally:
        baseline.MAX_DECISIONS_PER_ATTEMPT = saved_limit
        if video is not None:
            video.close()
    verdict = result.verdict or {}
    report.update(
        {
            "primary": verdict.get("primary"),
            "status": result.report.status,
            "detail": result.report.detail,
            "final": world.final_state(),  # scoring only
            "wall_s": round(time.monotonic() - started, 1),
            "decider": options.decider,
            "finder": options.finder,
            "plans": getattr(planner, "plans", [form]),
            "target_source": getattr(world, "target_source", None),
            "tables_seen": len(getattr(world, "tables", [])),
            "decisions": provider.calls if options.decider == "free" else planner.calls,
            "code_overrides": getattr(planner, "overrides", []),
            "not_found": getattr(planner, "not_found", False),
            "looks": [
                {
                    "camera": look.camera,
                    "at_ms": look.at_ms,
                    "chosen": None if look.chosen is None else look.chosen.as_dict(),
                    "named": look.notes.get("named"),
                    "regions": look.notes.get("regions"),
                    "grounding_s": look.notes.get("grounding_s"),
                    "naming_s": look.notes.get("naming_s"),
                    "names_remembered": look.notes.get("names_remembered"),
                }
                for look in world.looks
            ],
            "grips": [grip.__dict__ for grip in world.grips],
            "contacts": world.contact_events,
            "tool_log": world.log,
            "true_height_trace": trace,  # scoring only
        }
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m uzumaki.sim.fruit_fetch")
    parser.add_argument("--request", default="Could you bring me the orange, please?")
    parser.add_argument("--fruit", default="orange", help="the fruit the evaluator scores")
    parser.add_argument("--layout", default="apart", choices=sorted(LAYOUTS))
    parser.add_argument(
        "--scene-seed",
        default="",
        help="a new layout of this kind: fruits swapped, turned and moved (seeded); for tests on"
        " layouts not used while tuning",
    )
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="gemma")
    parser.add_argument("--weights", default="yoloe-26m-seg.pt")
    parser.add_argument(
        "--decider",
        default="gate",
        choices=("gate", "free", "sequence"),
        help="gate: follow the plan, Gemma says go/retry/stop before each step (default);"
        " free: Gemma chooses every skill call itself; sequence: two levels, Gemma writes the"
        " steps and writes new ones after a failed step",
    )
    parser.add_argument(
        "--finder",
        default="yoloe",
        choices=("yoloe", "jag"),
        help="yoloe: YOLOE-26 masks named by Gemma (default); jag: Jag boxes from the request's"
        " words, cut out with depth (needs python -m uzumaki.perception.jag_server)",
    )
    parser.add_argument("--jag-url", default="http://127.0.0.1:8090")
    parser.add_argument(
        "--missed-grips", type=int, default=0, help="inject this many grips that close on air"
    )
    parser.add_argument("--video", type=Path)
    parser.add_argument("--out", type=Path, default=Path("build/fruit-fetch/report.json"))
    options = parser.parse_args(argv)
    report = run(options)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text(json.dumps(report, indent=1, default=str))
    print(
        f"{report['primary']} ({report['status']}): {len(report['decisions'])} decisions,"
        f" {report['wall_s']} s; target from {report['target_source']};"
        f" final {report['final']}"
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
