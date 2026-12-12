# Generate skills for any robot

The generator writes a missing skill as a sandboxed program, runs it on development cases, and repairs it from evaluation traces until every development case passes. Then the frozen program runs on confirmation cases it never saw. Nothing in it is specific to a robot or a task: the task pack and the embodiment supply everything.

## One command

```
python -m uzumaki.skillgen --list
python -m uzumaki.skillgen --embodiment go1 --provider anthropic
python -m uzumaki.skillgen --embodiment aloha --task handover --provider openrouter --model qwen/qwen3-coder --out build/gen-aloha
python -m uzumaki.skillgen --embodiment my-arm --plugin my_robot.uzumaki_plugin --provider ollama --model qwen3
```

`python -m uzumaki.sim.generate` is the same command with `--embodiment so101` as the default.

| Option | Default | Meaning |
| --- | --- | --- |
| `--embodiment` | required (`so101` for `uzumaki.sim.generate`) | the robot, built in or registered by a plugin |
| `--task` | the embodiment's first task pack | which pack to generate for |
| `--skill` | the pack's first capability | which capability to write (`transfer-box`, `handover-box`, `fetch-box`, or yours) |
| `--development` | 16 | the first N cases of the robot's set are development cases; the rest are confirmation cases |
| `--rounds` | 4 | most generate-and-repair rounds |
| `--skills` | the pack's skill set | the library the generated skill joins |
| `--plugin` | none | plugin modules to import first (repeatable) |
| `--video` | off | film the accepted program on the first confirmation case, if the adapter can film |
| `--provider`, `--model`, `--base-url`, `--api-key-env` | `UZUMAKI_PROVIDER`, `UZUMAKI_MODEL`, ... | the model backend ([model backends](../../features/model-backends.md)) |
| `--record FILE` / `--replay FILE` | none | keep every exchange, or answer from kept exchanges with no network |

It writes, under `--out` (never over existing evidence): `round-<n>.py` for each program, `round-<n>/<case>.json` evidence bundles, `confirmation/` bundles, `summary.json` (identity, robot card, every round, every case) and `model-provenance.json` (one record per model call). It exits 0 only when a program was accepted and passed every confirmation case.

## What the model is told

Each round is one request with a fixed system prompt and a JSON data block.

**The system prompt** is the pack's `GeneratorCard` inside a frame that is the same for every task: the program contract, the sandbox rules, the failure diagnostics, the robot paragraph, the data rule and the answer format (one fenced `python` block). Print it with:

```python
from uzumaki.tasks import task_pack
pack = task_pack("fetch")
print(pack.generator.system_prompt(pack.spec().tools))
```

**The data block** has, in order:

- `task_protocol`: the capability's protocol.
- `robot`: the robot card from binding the pack to the body. Its name and configuration, the effector of each role, each effector's kind, the part it sits on and its capabilities, the body's capabilities, and the parts each tool moves. For the walking Go1 on `fetch`:

  ```json
  {"name": "go1_walk", "configuration": "quadruped_with_jaw",
   "roles": {"effector": "jaw"},
   "effectors": {"jaw": {"kind": "jaw", "on": "neck", "capabilities": ["grasp", "reach"]}},
   "capabilities": ["grasp", "locomote", "reach"],
   "tool_moves": {"observe": [], "go_to": ["legs_1", "legs_2", "legs_3", "legs_4"],
                  "pick": ["neck"], "place": ["neck"], "abort": ["legs_1", "...", "torso"]}}
  ```

  An embodiment's `notes` (for example "the jaw is on a six-joint neck; grasps are top-down") are added as `notes`. They are information for the model, never a safety limit.
- `capability`: the `CapabilitySpec`'s card: skill ID, goal, when it applies, input and output schemas, permitted tools, `stop_on` failures and the worker's tool-call limit.
- `repair` (from round 2): the previous program, and either its static-check rejections or feedback from up to six failed development cases: expected and observed outcome, the failed stage, the worker's status, and the program's own tool calls with their replies.

The model never sees evaluator code, the world's privileged state, the confirmation cases or any held-out data, and nothing it writes can change cases, budgets, worker limits or the acceptance rule.

## When an answer is malformed

An answer without exactly one fenced program is invalid output. It is retried within the session's retry budget (two retries by default), and the retry tells the model what was wrong: the original request, the invalid answer (first 2,000 characters) as an assistant turn, and a user turn such as

> That answer was rejected before use: it had no fenced \`\`\`python code block; put the complete program in one block that starts with \`\`\`python on its own line and ends with \`\`\`. Answer the original request again, in exactly the form the instructions require, and nothing else.

Each retry corrects the original request, so corrections never pile up, and every try counts against the model-call and retry budgets. The model planner does the same with its own reasons ("it chose a skill that is not eligible; eligible: pick-box@1"). Timeouts and transient provider errors resend the request unchanged. This lives in `BoundedRun.call_model(..., validate, correct)` and `uzumaki.supervisor.corrective_request`, so any new role can use it.

## Acceptance

A program passes a case when the evaluator's primary outcome and the run status match the case's frozen expectation with zero violations, and, where the case expects completion, the evaluator's candidate verdict accepts the program (no motionless or report-only success). A program is accepted when it passes every development case. A program with the same syntax tree as an earlier one ends the session (`repeated_candidate`), as do running out of rounds or budget.

## From Python

```python
from uzumaki.generator import generate_skill, evaluate_program
from uzumaki.skillgen import load_registry, resolve, skill_set_path

setup = resolve("tidybot")                     # embodiment -> pack, spec, binding, adapter
cases = setup.adapter.cases(setup.pack.name)
registry = load_registry(skill_set_path(setup.pack), setup.pack.tool_catalog)
report = generate_skill(
    setup.spec, registry, cases[:16], setup.environment(),
    provider=my_provider, model="my-model",
    card=setup.pack.generator, robot=setup.robot,
)
if report.accepted:
    skill_id, version = report.accepted.skill.split("@")
    confirmation = evaluate_program(
        registry.snapshot(), (skill_id, int(version)), report.accepted.source,
        cases[16:], setup.environment(),
    )
```

Any object with `request(dict) -> dict` is a provider. `tests/generated_programs.py` has scripted providers and a known-good program for each built-in pack (`SOLUTIONS`), which is how the tests run the generator on every robot offline.

## The whole loop: the demo

```
python -m uzumaki.sim.demo --embodiment spot --provider anthropic --video
```

1. **Before.** The planner gets the task with the pack's skill set minus every skill that uses one of the capability's actuating tools, so no remaining skill can do it. It should abstain.
2. **Generate** the pack's capability on the 16 development cases.
3. **Confirm** the frozen program on the withheld cases, which include the task case.
4. **Promote** it to `validated` with its provenance, and save the library.
5. **After.** The same planner, with the library loaded back from disk, should choose the new skill, and the evaluator decides whether the task completed.

## Results on the built-in robots

With the scripted model and each pack's known-good program (`tests/generated_programs.py`), on 2026-12-12:

| Robot | Pack | Capability | Development | Confirmation | Demo |
| --- | --- | --- | --- | --- | --- |
| SO-101 | pick-place | `transfer-box` | 16/16 | 12/12 | completed |
| Franka Panda | pick-place | `transfer-box` | 16/16 | 12/12 | completed |
| ALOHA | handover | `handover-box` | 16/16 | 12/12 | completed |
| TidyBot | fetch | `fetch-box` | 16/16 | 12/12 | completed |
| Spot | pick-place | `transfer-box` | 16/16 | 12/12 | completed |
| Unitree G1 | pick-place | `transfer-box` | 16/16 | 12/12 | completed |
| Unitree Go1 (jaw) | pick-place | `transfer-box` | 16/16 | 12/12 | completed |
| Go1, walking | fetch | `fetch-box` | 16/16 | 12/12 | completed |

These show that the generator, the robot and task configuration, the evaluator and promotion work on every body. The programs are hand-written stand-ins for model output, so they say nothing about how well a given model writes or repairs; a live model run is the test of that. Confirmation cases are development cases withheld from repair, not held-out results.
