# Choose a memory strategy

A planner without memory decides from what the robot observes right now. Memory tells it what already happened in this episode. Different problems need different memory, and the same robot needs different memory for different tasks, so it is a setting:

```
python -m uzumaki.sim --robot panda --planner model --memory ledger+guard
UZUMAKI_MEMORY=guard python -m uzumaki.sim --robot so101
```

In code it is `memory="ledger+guard"` on `run_case`. Each task pack declares a default for its model planner (`TaskPack.memory`), which the option and the environment variable override. How it works is in [planner memory](../features/planner-memory.md).

## Start from the problem, not the robot

Ask these about the task:

1. **Does a failure change what the robot observes?** If a failed step always shows in the next observation, the planner already has what it needs. If a failure can leave the scene looking the same (a missed grasp, a refused place), it needs memory.
2. **Can anything be varied on a retry?** A parameter with several values, or a second skill that does the same job. If so, the planner needs to know what it already tried.
3. **What does a failed attempt cost?** In simulation, nothing. On hardware, wear, time and risk.
4. **Are failures mostly random or mostly systematic?** Random failures reward trying the same thing again. Systematic ones reward changing something or stopping.
5. **How strong is the model?** A weaker or local model may ignore history in its prompt. A rule in the harness does not depend on it.

## What to choose

| Strategy | Choose it when | What it costs |
| --- | --- | --- |
| `none` | Every outcome shows in the observation and nothing can be varied. Also the baseline for any comparison, and the setting for a decision model that writes no text (such as Mushin): it cannot read the ledger. | Nothing. Repeats a choice that cannot work until the budget is gone. |
| `ledger` | Failures can leave the scene unchanged and there is something to vary. The default of the built-in packs. | A few hundred tokens per decision. Helps only as far as the decision source reads it. |
| `guard` | A repeated failure is expensive (hardware), failures are mostly systematic, or the model is weak. Works with the rule selector too. | No tokens. Gives up a third identical try, which is the one that succeeds after two random failures in a row. |
| `ledger+guard` | Both of the above: the planner is told, and the harness enforces. | Both costs. |
| `ledger-blind` | Never in production. A control arm that shows whether a gain comes from the ledger's content. | The ledger's tokens with none of its information. |

## What the measurements say

From the memory grid on the eight simulated bodies with the offline decision sources (see [planner memory](../features/planner-memory.md#the-memory-grid) for the table):

- On a failure that only a different parameter gets past, no memory completed 0 of 8 bodies and the ledger with a reader completed 8 of 8. The guard alone completed 0 of 8: it stops the repetition but does not find the alternative.
- On a problem nothing can solve, the guard and the ledger reader stopped one actuation earlier (2.25 against 3.25 on average).
- On two random failures in a row, no memory completed 8 of 8 on its third identical try. The guard and the reader, which stop after two identical failures, completed 0 of 8.
- On a single random failure every strategy completed 8 of 8.

So the guard is a trade, not a free improvement. Use it where a third identical attempt is worth less than what it costs.

A live run with two open models pointed the same way ([live runs](../features/planner-memory.md#live-runs)): without memory the larger model never got past the persistent failure, with the ledger it did, and the ledger also stopped it looping on a task it otherwise could not finish. It also showed two costs: about 60% more tokens per case, and one case where the model changed a working choice after a single random failure. Models differ, so run the grid for yours before relying on the defaults:

```
python -m uzumaki.memgrid --planner model --provider <backend> --model <id> --out build/memgrid-live
```

## Measure it on your robot

`python -m uzumaki.memgrid --robot <name>` runs the four problem types under every strategy on one simulated body and prints the table. Add `--out DIR` to keep `grid.json` and `grid.md`. For a robot added through a plugin, build the body with `uzumaki.memgrid.Body` and call `run_grid`.

## Add your own strategy

A strategy is a small class with a name and two pure functions of the episode:

```python
from uzumaki.memory import Episode, register_strategy

class LastFailureOnly:
    name = "last-failure"

    def context(self, episode: Episode):
        failed = [e for e in episode.ledger if e["outcome"] not in ("ok", "open")]
        return {"last_failure": dict(failed[-1])} if failed else {}

    def blocked(self, episode: Episode):
        return []

register_strategy("last-failure", LastFailureOnly)
```

Put the registration in a [plugin](customize/plugins.md) module and select it with `--memory last-failure`, alone or stacked (`last-failure+guard`). Keep both functions deterministic: replay calls them again and compares the result.

## Not built yet

These need their own strategies and task content, and are planned next:

- **Phase progress** for long tasks with ordered subgoals (roadmap 20).
- **Object and place memory** for mobile bodies, where things leave the camera's view.
- **Lessons across runs**, validated before reuse and frozen during held-out evaluation (roadmap 19).
