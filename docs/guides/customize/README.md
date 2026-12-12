# Customize Uzumaki for your robot

Uzumaki is built so that a new robot, a new task or a new model is configuration and a small adapter, never an edit to the harness core. This guide is the map. Each step links to a page with the details and a worked example.

## The six things you can change

| You want to... | You write | Where it plugs in | Guide |
| --- | --- | --- | --- |
| Run the harness on your robot | A body description and an `EnvironmentAdapter` | `register_embodiment` (or an `EMBODIMENTS` entry) | [Add your robot](../add-your-robot.md) |
| Give robots a new kind of job | A `TaskPack`: tools, planner card, generator card, capability specs, cases and an evaluator | `register_task` | [Write a task pack](task-packs.md) |
| Hand-write skills | Skill artifacts (`uzumaki.skill/1.0`) in a skill set, and a Python body per skill | the pack's `skill_set`, `BASELINE_SKILL_BODIES` or a library | [Skills](skills.md) |
| Let a model write the missing skills | Nothing new: the generator reads the pack and the body. Optionally `notes` about your robot | `python -m uzumaki.skillgen --embodiment NAME` | [Generate skills](generate-skills.md) |
| Prove it works | Nothing new: conformance, development runs, confirmation runs, the demo | `python -m uzumaki.conformance`, `skillgen`, `uzumaki.sim.demo` | [Conformance and evaluation](conformance-and-evals.md) |
| Choose what the planner remembers | Nothing, or a strategy class | `--memory`, `UZUMAKI_MEMORY`, `TaskPack.memory`, `register_strategy` | [Choose a memory strategy](../choose-a-memory-strategy.md) |

Models are configuration too: `--provider` and `--model` on every command ([model backends](../../features/model-backends.md)). So are their prices and the spending cap ([cost and caching](../cost-and-caching.md)).

All of it can live in your own package. A [plugin](plugins.md) is a module that registers your embodiments and task packs when it is imported; the harness finds it through `UZUMAKI_PLUGINS` or a Python entry point.

## How the pieces fit

```
               ┌─────────────── your package (a plugin) ───────────────┐
               │  Robot description ──► Embodiment ◄── EnvironmentAdapter │
               │                              │        (cases, world,    │
               │  TaskPack (tools, cards,     │         evaluator)       │
               │  capability specs, skills)   │                          │
               └──────────────┬───────────────┴───────────┬──────────────┘
                              │ bind: which effector, which parts          │
                              ▼                                            ▼
   planner (TaskCard) ── driver ── skills / generated programs ── world ── evaluator
                              ▲
   generator (GeneratorCard + robot card + capability card) ── repair from traces
```

- **Body.** `uzumaki.robots` compiles your description to a `BodyModel`: parts, effectors, sensors and the capabilities they provide (`reach`, `grasp`, `locomote`, `stop`, ...). Tasks and skills ask for capabilities, never for joint names.
- **Task pack.** `uzumaki.tasks.TaskPack` says what a task needs from a body (capabilities on one effector, or one effector per role), which tools it uses and which capability each tool uses. `bind` matches it to a body and fixes which parts each tool call occupies.
- **Adapter.** Your `EnvironmentAdapter` gives the case set your robot can reach and a fresh world and evaluator per case. It enforces the robot's limits and safety envelope; skills and generated programs are never trusted with them.
- **Planner.** Chooses among eligible skills, told about the task by the pack's `TaskCard`.
- **Generator.** Writes a missing skill as a sandboxed program, told about the world by the pack's `GeneratorCard`, about the body by the robot card that binding produces, and about the skill's contract by the `CapabilitySpec`. It repairs the program from evaluation traces until the development cases pass.
- **Evaluator.** Decides every outcome from the world's privileged state. Nothing a skill or a model says counts as success.

## The shortest path

For a single arm in MuJoCo, the whole job is about one file:

1. Describe the body as a `SingleArm` and write an `ArmRig` for it ([Add your robot](../add-your-robot.md#2-write-the-adapter)).
2. Register it from a plugin module ([Plugins](plugins.md)).
3. `python -m uzumaki.conformance --embodiment my-arm` until every check passes.
4. `python -m uzumaki.skillgen --embodiment my-arm --provider anthropic` to have a model write `transfer-box` for it, repaired on the development cases and confirmed on the rest.
5. `python -m uzumaki.sim.demo --embodiment my-arm` for the whole loop: the planner lacks a skill, the generator writes it, it is promoted and then used.

A robot with a different shape (two arms, a base, legs, a head that grips) uses the same steps with a different configuration and, if the task is new, a task pack.

## What is fixed, and why

Some things are deliberately not configurable, because the harness's guarantees rest on them:

- The evaluator, not the skill or the model, decides outcomes.
- Generated programs run only in the restricted worker and act only through the tools their capability permits.
- Cases, expectations, budgets, worker limits and the acceptance rule are host values the generator cannot change.
- A skill may use at most four tools (contract v1). The built-in `handover-box` and `fetch-box` leave out `abort` for that reason.
- Held-out evaluation sets are created only by the protocol custodian. Development and confirmation cases you make yourself are not held-out results ([Conformance and evaluation](conformance-and-evals.md#what-the-numbers-mean)).

## Reference

| Module | What to look at |
| --- | --- |
| `uzumaki.robots` | configurations (`SingleArm`, `TwoArms`, `MobileManipulator`, `Humanoid`, `Quadruped`, `QuadrupedWithArm`, `QuadrupedWithJaw`) and components (`Arm`, `Gripper`, `Hand`, `Legs`, `Neck`, `Torso`, `WheeledBase`, `Camera`) |
| `uzumaki.body` | `BodyModel`, `summary()`, `document()` |
| `uzumaki.embodiments` | `Embodiment`, `EnvironmentAdapter`, `register_embodiment`, `embodiment` |
| `uzumaki.tasks` | `TaskPack`, `TaskBinding.robot_card`, `register_task`, `task_pack` |
| `uzumaki.planner` | `TaskCard`, `ModelPlanner` |
| `uzumaki.generator` | `GeneratorCard`, `CapabilitySpec`, `capability()`, `generate_skill`, `evaluate_program` |
| `uzumaki.baseline` | `register_protocol`, `run_case`, `CaseEnvironment`, rule selectors |
| `uzumaki.skillgen` | the generic generation command and `resolve()` |
| `uzumaki.plugins` | `load_plugins`, `UZUMAKI_PLUGINS`, the `uzumaki.plugins` entry point group |
| `uzumaki.conformance` | the conformance command |
