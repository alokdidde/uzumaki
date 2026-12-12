# Skills: hand-written and generated

A skill is a versioned, immutable artifact that says what a behaviour does and what it may touch, plus an implementation the harness runs. The planner chooses among skills; the driver runs the chosen one with bounded, recorded tool calls; the evaluator judges the result. The same artifact format holds hand-written skills and skills the generator writes.

## The artifact (`uzumaki.skill/1.0`)

```json
{
  "format": "uzumaki.skill/1.0",
  "skill_id": "pick-box",
  "skill_version": 1,
  "instructions": "Observe, then pick the box at the observed pose estimate with the given grasp height.",
  "applicability": {
    "summary": "Box not held, pose estimate fresh (at most 200 ms) and inside the tabletop frame.",
    "task_protocols": ["pick-place-v1"],
    "required_observations": ["object_pose_estimate"]
  },
  "inputs":  {"type": "object", "additionalProperties": false, "required": ["grasp_height_m"],
              "properties": {"grasp_height_m": {"type": "number", "minimum": 0, "maximum": 0.2}}},
  "outputs": {"type": "object", "additionalProperties": false, "required": ["held"],
              "properties": {"held": {"type": "boolean"}}},
  "tool_permissions": [{"name": "observe", "version": "1.0"}, {"name": "pick", "version": "1.0"},
                       {"name": "abort", "version": "1.0"}],
  "resource_bounds": {"wall_ms": 30000, "model_calls": 0, "steps": 6, "retries": 1, "attempts": 1,
                      "max_output_bytes": 4096, "max_total_output_bytes": 16384},
  "completion": {"expected_progress": "partial", "success_authority": "environment_evaluator"},
  "failure": {"retry_on": ["misgrasp"], "stop_on": ["unreachable_target", "ambiguous_goal"],
              "otherwise": "return_to_coordinator"},
  "dependencies": []
}
```

| Field | Rules |
| --- | --- |
| `skill_id`, `skill_version` | Lowercase ID; versions are immutable. A change is a new version. |
| `applicability` | `task_protocols` (one to four) say which packs may use the skill; `required_observations` must be fresh for it to be eligible. |
| `inputs`, `outputs` | JSON-schema subsets. The planner's parameters are checked against `inputs` before dispatch. |
| `tool_permissions` | One to four tools of the pack's catalog. The registry refuses unknown tools. |
| `resource_bounds` | The skill's own budget inside the run. |
| `completion` | `expected_progress` (`partial` or `goal_reached`) and who decides success: always `environment_evaluator`. |
| `failure` | Which diagnostics retry (`retry_on`), which stop the run (`stop_on`), and what happens otherwise. |

The registry seals each artifact with its SHA-256, refuses tampering and conflicting IDs, and keeps the states `candidate`, `validated`, `deprecated` and `rejected` apart. Only `validated` skills are offered to the planner. See [skill registry](../../features/skill-registry.md).

## A skill set

A pack's starting skills live in one `uzumaki.skillset/1.0` file:

```json
{"format": "uzumaki.skillset/1.0",
 "skills": [{"artifact": {...}, "state": "validated", "evidence_ref": "hand-authored.review-1"}]}
```

`load_skill_set(path, tools=pack.tool_catalog)` loads it; pass the pack's tool catalog for any pack other than `pick-place`. The declared state is the author's assertion, recorded as such; it is not independent evaluation. The built-in sets are `tests/fixtures/skills_pick_place_v1.json`, `skills_handover_v1.json` and `skills_fetch_v1.json`.

## A hand-written body

A body is a Python function `(ctx, parameters) -> SkillResult`. It acts only through `ctx.call(tool, args)` (bounded and recorded) and `ctx.observe()` (freshness checked), and it reports failures as protocol diagnostics:

```python
from uzumaki.baseline import SkillContext, SkillResult, rejection_outcome

def pick_box(ctx: SkillContext, parameters):
    estimate = ctx.observation["object_pose_estimate"]
    result = ctx.call("pick", {
        "observation_id": ctx.observation["observation_id"],
        "x_m": estimate["x_m"], "y_m": estimate["y_m"], "yaw_deg": estimate["yaw_deg"],
        "grasp_height_m": parameters["grasp_height_m"],
    })
    if result.status == "ok" and result.result.get("held") is True:
        return SkillResult({"held": True})
    if result.status == "rejected":
        return SkillResult({"held": False}, rejection_outcome(result.result.get("reason")))
    return SkillResult({"held": False}, "misgrasp")
```

Bodies are found by label (`skill_id@version`): the built-in ones are in `uzumaki.baseline.BASELINE_SKILL_BODIES`, and `run_case(..., bodies={"my-skill@1": my_body})` adds your own. A body never decides success: it returns outputs, which the evaluator treats as a claim.

Hand-written bodies run in the host process. Only write them for code you trust; generated code never runs this way.

## A generated skill

When no skill can do the task, the generator writes one as a program (see [Generate skills](generate-skills.md)):

```python
def run(tools, payload):
    obs = payload["observation"]
    ...
    return {"outputs": {"released": True}, "failure": None}
```

The program runs in the restricted worker, calls only the tools its capability permits, and becomes a `candidate` version whose instructions carry the program's SHA-256, so the registry digest covers the code. Accepted on the development cases and confirmed on the rest, it can be promoted to `validated` (`uzumaki.promotion.promote`) and saved with its program in a library (`save_library`). `load_library(path, tools=pack.tool_catalog)` loads it back with a sandboxed body for every promoted program, and `rollback` deprecates one.

## Skills and bodies

Skills name tools and capabilities, never joints. The pick-place skills above run unchanged on the SO-101, the Panda, Spot's arm, the G1's left hand and the Go1's jaw, because each binding maps `pick` and `place` to that body's effector. A skill that only some bodies can run says so through its tools: a skill that uses `go_to` is only eligible on a pack whose binding found a part that locomotes.
