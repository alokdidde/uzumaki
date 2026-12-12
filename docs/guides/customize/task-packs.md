# Write a task pack

A task pack is everything task-specific, and nothing robot-specific: what the task needs from a body, the tools it uses, how the planner and the generator are told about it, which skills the generator may be asked to write, and the hand-authored skills it starts with. The world that implements the tools and the evaluator that judges outcomes come from each robot's adapter, so one pack runs on every body that can do it.

Three packs are built in (`uzumaki/tasks.py`):

| Pack | Protocol | Needs | Tools | Generated capability |
| --- | --- | --- | --- | --- |
| `pick-place` | `pick-place-v1` | one effector with `reach` and `grasp` | `observe`, `pick`, `place`, `abort` | `transfer-box` |
| `handover` | `handover-v1` | two effectors (roles `giver`, `taker`), each with `reach` and `grasp` | adds `handover` | `handover-box` |
| `fetch` | `fetch-v1` | one effector with `reach` and `grasp`, and `locomote` anywhere | adds `go_to` | `fetch-box` |

Before writing a new pack, check whether a new robot on an existing pack is what you need: a quadruped's jaw, a humanoid's hand and a single arm all run `pick-place` unchanged.

## The fields

```python
from types import MappingProxyType

from uzumaki.generator import GeneratorCard, capability
from uzumaki.planner import TaskCard
from uzumaki.tasks import TaskPack, register_task

STACK = TaskPack(
    name="stack",                       # what users type: --task stack
    protocol="stack-v1",                # versioned; skills declare the protocols they apply to
    about="stack a box on another box",
    requires=frozenset({"reach", "grasp"}),           # on one effector
    tools=MappingProxyType({                           # tool -> capability it uses
        "observe": None,                               # reads state, occupies no part
        "pick": "grasp",
        "place": "grasp",
        "abort": "stop",
    }),
    tool_version="1.0",
    card=STACK_CARD,                    # the planner's TaskCard
    generator=STACK_GENERATOR,          # the generator's GeneratorCard
    specs=(STACK_BOX,),                 # capabilities the generator may write
    skill_set="/abs/path/skills_stack_v1.json",   # hand-authored skills (or None)
)
register_task(STACK)
```

| Field | Meaning |
| --- | --- |
| `requires` | Capabilities one effector must have. `bind` picks the first effector of the body that has them (or the one the caller names). An empty set means the task needs no effector, or uses roles. |
| `also_requires` | Capabilities the body must have anywhere, such as `locomote` for `fetch`. |
| `roles`, `tool_roles` | For tasks with several effectors: role -> capabilities its effector needs, and tool -> the roles it uses. Each role gets a different effector. `handover` is the example: `pick` occupies the giver's arm, `handover` both arms, `place` the taker's. |
| `tools` | Tool name -> the capability it uses. `None` reads state and claims no part; `reach` and `grasp` claim the effector's chain; anything else claims every part that provides that capability (`go_to: locomote` claims the base, or the legs). |
| `card` | The planner's `TaskCard`: an opening line, the eligibility rule, the goal, and the observation fields the planner sees. |
| `generator` | The generator's `GeneratorCard` (below). `None` means the pack offers no generation. |
| `specs` | `CapabilitySpec`s: the skills the generator may write for this pack. The first is the default. |
| `skill_set` | The hand-authored `uzumaki.skillset/1.0` file. A relative path is relative to the repository; use an absolute path from a plugin. |

`TaskPack.bind(body)` returns a `TaskBinding`: the effector (or one per role) and the parts each tool claims. Conformance checks that binding, and the generator receives it as the robot card (`TaskBinding.robot_card()`).

## The planner's card

```python
STACK_CARD = TaskCard(
    intro="You are the planner of a robot harness for a tabletop stacking task.",
    eligibility_rule=(
        '- The harness lists a skill under "eligible_skills" only after checking its applies_when\n'
        "  conditions against the latest observations; do not re-check them."
    ),
    goal="Put the box on top of the base box and release it.",
    observation_fields=("gripper_state", "target_pose"),
)
```

Everything else in the planner prompt (choose one eligible skill or abstain, the answer format, the data rule) is the same for every task. `observation_fields` are also what a rule selector sees.

## The generator's card

The generator writes a skill as a Python program that calls tools. It knows nothing about the task except what the card says, so the card must describe each tool's arguments and replies exactly, the observation, and the rules the world enforces.

```python
STACK_GENERATOR = GeneratorCard(
    intro="You write robot skill programs for a tabletop stacking harness.",
    tools=MappingProxyType({
        "observe": '{} -> {"status": "ok", "observation": {...}}, or {"status": "unavailable"}.',
        "pick": '{"observation_id", "x_m", "y_m", "yaw_deg", "grasp_height_m"} -> '
                '{"status": "ok", "held": true}, {"status": "error", "held": false, "reason": '
                '"misgrasp"} or {"status": "rejected", "reason": "<reason>"}.',
        "place": '{"observation_id", "x_m", "y_m", "z_m", "yaw_deg", "approach": "vertical"} -> '
                 '{"status": "ok", "released": true} or {"status": "rejected", "reason": "..."}.',
        "abort": '{} -> {"status": "ok", "held": <bool>}; nothing actuates afterwards.',
    }),
    observation=(
        'An observation is {"observation_id", "timestamp_ms", "object_pose_estimate": {...}, '
        '"target_pose": {"x_m", "y_m", "z_m", "yaw_deg"}, "gripper_state"}. target_pose.z_m is '
        "the top of the base box plus half the box height."
    ),
    rules=(
        "pick and place must cite the latest observation_id, at most 200 ms old when admitted. "
        "A rejected call has no effect. Rejection reasons: stale_observation, not_held, ..."
    ),
)
```

The system prompt is the card inside a fixed frame: the program contract (`run(tools, payload)` returning `{"outputs", "failure"}`), the sandbox rules (only `math`, no files or network), the failure diagnostics, the robot paragraph, the data rule and the answer format. `GeneratorCard.system_prompt(tools)` shows you exactly what the model will read; only the tools the capability permits are listed, and a permitted tool the card does not describe is an error. Compare with `PICK_PLACE_GENERATOR`, `HANDOVER_GENERATOR` and `FETCH_GENERATOR` in `uzumaki/generator.py`.

Write the card from the world's code, not from memory: a reply the card gets wrong costs a repair round every time.

## Capabilities the generator may write

```python
STACK_BOX = capability(
    "stack-box",
    "Pick the box and place it on top of the base box.",
    protocol="stack-v1",
    tools=("observe", "pick", "place", "abort"),     # at most four (contract v1)
    applies_when="Box on the table or held, base box observed, poses fresh.",
    steps=12,
    attempts=3,
)
```

`capability()` fills in the usual contract: no inputs, a `released` boolean output, completion decided by the environment evaluator with `goal_reached` expected, retry on `misgrasp` and `placement_failure`, stop on `unreachable_target` and `ambiguous_goal`. Every part can be overridden (`inputs`, `outputs`, `retry_on`, `stop_on`, `required_observations`, `steps`, `attempts`, `wall_ms`). For full control build a `CapabilitySpec` directly; the registry validates the contract when the first program is registered.

The model writes only the program. The skill's ID, contract, permissions, bounds and failure semantics are the spec's and cannot be changed by what it writes.

## World, evaluator and cases

These belong to the robot's adapter, not to the pack, because they depend on the body. For a new protocol, each adapter that supports the pack provides:

- **A world** with a handler per tool. The fixture world (`uzumaki.fixture_env.FixtureWorld`) and the MuJoCo world (`uzumaki.sim.world.SimWorld`) are the templates: `TOOLS`, `ACTUATING`, `AUDITED`, a method per tool that admits or rejects the request and replies through `_reply`, `observe` building the observation (extra fields through `_observation_extra` in the simulator), and `violations`, `completion_holds` and `audit` for the evaluator. ALOHA's world (`uzumaki/sim/aloha.py`) adds `handover`; TidyBot's (`uzumaki/sim/tidybot.py`) adds `go_to` and `within_reach`.
- **An evaluator** that reads only the world's privileged state. `FixtureEvaluator` and `SimEvaluator` work unchanged when the world keeps their contract.
- **Cases**: `FixtureCase` records loaded with `load_cases(path, protocol)`, each with its geometry, injected faults (failed grasps, stale observations, crashes, cancellation, dropped handovers, drives that stop short) and the frozen expected outcome. The built-in sets put the faults first and use 16 cases for development and 12 for confirmation.

## Registering a new protocol

`register_task` registers the pack's protocol with the driver if it is new: the declared tools are the pack's, the observation fields a selector sees are the planner card's, and baseline runs use the rule selector you pass (`rule_selector=(id, factory)`) or one that always abstains. You can also call `uzumaki.baseline.register_protocol` yourself. The built-in protocols cannot be redefined.

A pack on an existing protocol (another name, other cards, other capabilities) needs no protocol registration at all.

## Checklist

- [ ] `pack.generator.system_prompt(spec.tools)` reads correctly for every spec.
- [ ] Every spec's protocol is the pack's protocol, and it permits at most four tools.
- [ ] The skill set's skills list the pack's protocol in `task_protocols`.
- [ ] `python -m uzumaki.conformance --embodiment ROBOT --task PACK` passes on at least one robot.
- [ ] `python -m uzumaki.skillgen --embodiment ROBOT --task PACK` with a scripted or recorded model accepts a known-good program (see `tests/test_skillgen.py`).
