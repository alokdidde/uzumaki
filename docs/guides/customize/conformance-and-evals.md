# Conformance and evaluation

Three questions, three kinds of evidence. **Can the harness drive this robot on this task?** Conformance. **Do the skills do the task on the cases we built?** Development runs. **Does a generated skill generalize beyond the cases it was repaired on?** Confirmation runs, and later held-out evaluation by the custodian.

## Conformance

```
python -m uzumaki.conformance --embodiment my-arm [--task pick-place] [--plugin my_robot.uzumaki_plugin]
```

| Check | What it proves |
| --- | --- |
| `body` | the description compiles to a valid body model |
| `model_names` | every joint and site it names exists in the model file (skipped without one) |
| `task_binding` | the body has an effector with what the pack needs, and every tool maps to a capability |
| `skill_catalog` | the pack's skills load against the pack's tools, so no skill calls a tool this robot lacks |
| `stop_preempts` | `stop` claims every part and preempts a call holding the effector |
| `deterministic_reset` | one case run twice from fresh environments gives identical evidence |
| `replay` | recorded-decision replay reproduces that evidence exactly |
| `evaluator_outcome` | the outcome is the independent evaluator's verdict |

Exit status 0 only if nothing failed. A robot that passes is supported on that task: the harness can drive it. It says nothing about how well it performs.

## Development runs

Each robot's case set is frozen: geometries from fixed seeds, injected faults (failed grasps, stale observations, a stale observation right after a pick, retry exhaustion, cancellation, a worker crash, plus dropped handovers for two arms and drives that stop short for mobile bodies) and the outcome each case must have. A case passes when the evaluator's outcome and the run status match its expectation with zero violations; a fault case passes when the harness reacts as specified, which is often not completion.

- Hand-written skills: `python -m uzumaki.sim --robot NAME` for the built-in robots (bundles, `summary.json`, optional videos), or `uzumaki.baseline.run_case` with your adapter's environment.
- With the model planner: add `--planner model --provider ... --model ...`.
- Every bundle is a normal `uzumaki.events/1.0` evidence bundle and replays with `uzumaki.baseline.replay_case`.

Build your own robot's case set the same way: faults first, then reachable geometries, all from seeds, with the expected outcome of each written down before any skill runs.

## Generation and confirmation

`python -m uzumaki.skillgen --embodiment NAME` repairs on the first `--development` cases and then runs the accepted program frozen, with no feedback, on the rest ([Generate skills](generate-skills.md)). The confirmation cases never reach the model. `summary.json` records the robot identity (simulator and model hashes), the body's SHA-256, the generator's model and prompt version, every round and every case; `model-provenance.json` records each model call.

`python -m uzumaki.sim.demo --embodiment NAME` adds the before and after planner runs and promotion, and exits 0 only if the after-run completed.

## Robustness probes

The feature notes for each robot report a probe: 100 to 200 extra random geometries from the same recipe, run with the hand-written skills. A probe is not frozen and not part of acceptance; it finds failure modes worth turning into frozen cases.

## What the numbers mean

| Evidence | What you may claim |
| --- | --- |
| Conformance passes | The harness can drive this body on this task. |
| Development cases pass | The skills meet the frozen expectations on cases that informed their design or repair. |
| Confirmation cases pass | A generated program, frozen, met expectations on cases it never saw from the same development recipe. |
| Probe completions | A rate on extra geometries; not acceptance. |
| Held-out results | Only from held-out sets made and kept by the protocol custodian, never by the people or models who build the skills. |

Development and confirmation cases you create are never held-out results. For the built-in robots there are no held-out sets yet; the custodian must create them. Simulation results do not authorize experiments on a powered robot.

## Tests for your customization

Copy the pattern in `tests/test_skillgen.py`:

- a plugin module registered through `UZUMAKI_PLUGINS`, looked up by name;
- generation with a scripted provider (`tests/generated_programs.py`: `ScriptedGenerator`, `DemoModel`, `SOLUTIONS`) on your robot's first few development cases;
- the generic command end to end on your embodiment, asserting the summary's identity, the accepted skill and the confirmation cases.

Tests that run programs need a platform the restricted worker admits (Linux x86_64 with Landlock and seccomp); simulator tests need the simulator requirements and your assets. Let them skip elsewhere, and make them fail instead of skipping in CI with `UZUMAKI_REQUIRE_CONTAINMENT=1` and `UZUMAKI_REQUIRE_SIM=1`.
