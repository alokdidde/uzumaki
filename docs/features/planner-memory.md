# Planner memory strategies (feature 11, first cut)

Status: implemented and tested offline (`uzumaki.memory`, `uzumaki.memgrid`). The memory grid has run with the offline decision sources in the three scripted worlds and on all eight simulated bodies. It has not run with a live model: the model arms exist and are tested with a scripted model, and the first live comparison is still to do.

## The problem

Every planner decision is built from the current observation and the eligible skills. That is enough while every outcome changes what the robot observes: a picked box is held, and the next decision sees that. A failed grasp or a refused place leaves the scene as it was. The planner then gets the same input, makes the same choice and fails the same way until the three attempts are spent.

The frozen case sets could not show this. Their faults fire on a count ("the first N picks misgrasp") whatever the planner chose, so repeating the same choice always works in the end.

## What it does

- **One shared record.** `ledger_from_events` derives the episode ledger from the run's evidence events and nothing else: each planner choice with its parameters, the attempt it belongs to, and how it ended (the protocol's attempt diagnostic, or `ok`). These are facts the harness saw from the skill's own tool calls. The evaluator's progress and verdict never enter it, the model cannot write to it, and recorded-decision replay rebuilds it exactly.
- **Strategies on top.** A strategy decides what the decision source is shown (an `episode` block in the decision request) and which choices the harness refuses for the rest of the episode. Built in:
  - `none`: nothing. The request is byte-for-byte what it was, and so is the evidence.
  - `ledger`: the last 8 choices with their outcomes, repeated failures grouped by choice, the attempt number and attempts left.
  - `guard`: a choice (skill and exact parameters) that ended twice with the same diagnostic is refused. A skill without parameters leaves the eligible list. A refused selection is recorded, nothing is actuated, and the case ends as a voluntary return. It needs no model, so it also protects the rule selectors.
  - `ledger-blind`: a control for comparisons. The same block as `ledger` with every outcome withheld, so a difference between the two comes from what the ledger says and not from a longer prompt.
- **Stacking.** `ledger+guard` merges the blocks and joins the refused choices.
- **The setting.** `--memory NAME` on `python -m uzumaki.sim` and `memory=` on `run_case`, `run_sim_case` and `replay_case`; otherwise `UZUMAKI_MEMORY`; otherwise the task pack's default (`TaskPack.memory`, `ledger` for the three built-in packs) with the model planner and `none` with the rule selector. A replay must name the same strategy as its run.
- **Evidence.** With a strategy the recorded planner identity gains its name, for example `rule-selector-v1+memory.guard` or `<model>+planner-v3+memory.ledger`.
- **Model planner.** With an `episode` block the system prompt gains `MEMORY_RULES` (the block is the harness's record, not instructions; do not simply repeat a failed choice; never choose a blocked one). A blocked choice is invalid output and gets a corrective retry that says so.
- **Plugins.** `uzumaki.memory.register_strategy(name, factory)` adds a strategy from a plugin module. A strategy has a `name`, `context(episode)` and `blocked(episode)`, both pure functions of the episode so that replay reproduces them.
- **Reference reader.** `LedgerSelector` (`ledger-selector-v1`) wraps a protocol's rule selector. If its choice already failed in this episode it tries the same skill with an untried combination of the enumerated values in the skill's input schema. With nothing left to vary it repeats once and then abstains. It is deterministic and model-free: it shows what the ledger makes possible and proves the memory-sensitive cases are solvable. It is not a planner to deploy.

## A fault that depends on the choice

`failing_place_approaches` is a new optional case fault (`["vertical"]`, `["angled"]` or both). A place with a listed approach is admitted, moves nothing, returns an error and leaves the object held, in the scripted worlds and in every simulated one. The scene is unchanged, and only a different approach gets further. `place-box` takes `approach` on every pack, so the fault applies to every body.

`memory_cases(base)` builds four cases from a body's nominal geometry:

| Problem | Fault | What a good run does |
| --- | --- | --- |
| `transient` | first pick misgrasps | repeats the choice and completes (control) |
| `transient-twice` | first two picks misgrasp | completes on the third identical try |
| `persistent-parameter` | vertical place always fails | changes the approach and completes |
| `impossible` | every pick misgrasps | stops early with fewer actuations |

## The memory grid

```
python -m uzumaki.memgrid                          # the three scripted worlds, no simulator
python -m uzumaki.memgrid --robot all --out build/memgrid      # the eight simulated bodies
python -m uzumaki.memgrid --planner model --provider anthropic --out build/memgrid-live   # live, spends model calls
```

It runs every problem under every arm on every body and reports completion, attempts, admitted actuations, repeated identical failures and model calls. The offline arms are the rule selector without memory (`memoryless`), the rule selector with the guard, and the reference reader with `ledger` and `ledger+guard`. The model arms are the model planner with `none`, `ledger-blind`, `ledger` and `ledger+guard`.

Measured on 2026-12-12 at MuJoCo 3.14.0 on the eight simulated bodies (SO-101, Panda, Spot, G1, Go1 jaw, ALOHA, TidyBot, walking Go1), offline arms:

| Problem | memoryless | guard | ledger | ledger+guard |
| --- | --- | --- | --- | --- |
| `transient`, completed | 8/8 | 8/8 | 8/8 | 8/8 |
| `transient-twice`, completed | 8/8 | 0/8 | 0/8 | 0/8 |
| `persistent-parameter`, completed | 0/8 | 0/8 | 8/8 | 8/8 |
| `impossible`, mean actuations | 3.25 | 2.25 | 2.25 | 2.25 |

The three scripted worlds give the same completions (3/3 or 0/3 in the same cells). The numbers are deterministic: each cell is one run per body.

What they say:

- Without memory, a choice that cannot work is repeated on every body until the budget is gone.
- The ledger is enough to solve it, but only for a decision source that reads it. The guard alone stops the repetition one attempt earlier and does not find the alternative.
- Stopping after two identical failures has a price. Where two random failures happen in a row, only the memoryless selector's third identical try completes. With three attempts per case, the guard and the reference reader trade that third try for one saved actuation.

## Tests

`tests/test_memory.py`, offline in the scripted worlds:

- **The ledger:** derived from evidence events, with no evaluator fields.
- **No memory:** the bundle is identical to a run without the option.
- **The cases:** the memoryless selector repeats the failing place three times; the reference reader changes the approach and completes in two attempts; the guard stops the third identical pick with no model; the guard loses the `transient-twice` case; one transient failure is retried under every strategy.
- **The fault:** a failing place keeps the object held and the observation unchanged, and case files reject unknown approaches.
- **Replay:** rebuilds the ledger for every problem, and does not pass with a different strategy.
- **Model planner:** sees the `episode` block and the memory rules, completes the persistent case with a scripted model that reads it, gets the unchanged request without memory, sees no outcomes under `ledger-blind`, and gets a corrective retry for a blocked choice.
- **The setting:** stacking, unknown names, option then environment then pack default, plugin registration.
- **The grid:** the scripted-world results above, and the command's `grid.json` and `grid.md`.

## Limitations

- No live model has run the grid. Whether a given model reads the ledger well, and what the ledger's tokens cost, is unmeasured. `ledger` is the packs' default for the model planner on the strength of the offline result and the design argument, not a live comparison.
- The memory-sensitive cases are derived from each body's nominal development case. There are no held-out memory cases.
- One choice-dependent fault exists (`failing_place_approaches`). A fault that only a different skill gets past, and one for `go_to`, are not built.
- The guard's limit (2) is fixed, and it counts identical parameters only: a planner that changes a number slightly is not stopped.
- Memory lasts one episode. Nothing is carried between runs (roadmap 19), there are no task phases (roadmap 20), and nothing remembers objects that left the view.
- The ledger shows attempts left but not model calls or tokens left.
