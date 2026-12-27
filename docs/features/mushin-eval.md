# Mushin end-to-end evaluation

Status: built as `uzumaki_skills.mushin_eval`, run with `python -m uzumaki_skills.mushin_eval`.
Two versions: `e2e-drawers-v1` (14 challenges, frozen so scores already taken on it stay
comparable) and `e2e-drawers-v2` (every v1 challenge plus 7 harder ones, on scenes of its own;
the suite Mushin v0.2 is judged on, `--suite e2e-drawers-v2`). The drawer task is the first part; fetching an object by
name on TidyBot is the named next part (see [Challenges](#every-challenge)).

This is how a step chooser (Mushin, Gemma, rules) is **evaluated**, not a set of unit tests. Each
scene is one short goal played to its end in the simulator, the way the harness will run it:
the planner sends "Open the drawer with the blue handle.", the chooser picks small steps until
the goal is done or it reports why it cannot be, and code moves the arm and checks every step.
The score is read from the simulator's truth only at the end.

It follows the method of the Mushin v0.2 plan: the whole-task check (300 unseen scenes, the
same scenes for every chooser, Mushin against rules with an object finder), look-alike twin scenes, familiar against new looks, knock-outs on every capability, a
held-out split nobody tunes on, and one scorecard.

## What is compared

| Chooser | What it is | Why it is there |
|---|---|---|
| `recipe` | One fixed recipe that ignores the words: grab the handle nearest the middle of the picture, pull, say done | The floor. Beating it proves little |
| `rules` | A camera finder (colour, bar shape, size, top/bottom, left/right from the picture) plus careful retry rules: wait for a person, grab again after a slip, try a stuck drawer once more then report it, look again before saying nothing fits, check in the picture that the drawer really moved before saying done | The fair rival Mushin must beat |
| `ceiling` | The same rules told the right handle, how far its drawer is open and the right ending | Not a robot. Shows how much the steps and the world allow |
| `chat` | Any vision model behind an OpenAI-compatible endpoint (Gemma 4 E2B under llama.cpp, a cloud model) | Today's stand-in |
| `http` | Any service that answers the view with a choice. **This is where Mushin plugs in** | The model under test |

Every chooser plays the very same scenes, so two choosers are compared scene by scene.

## What the chooser sees, and what it may do

Only what a real robot has. `check_view` refuses any view with more, so a leak stops the run
instead of inflating a score.

- `goal`: the short goal in words.
- `robot`: its body (`panda`, `spot`, `g1`), whether the hand holds something (from the grip),
  and the last point it reached (its own command).
- the **scene picture**: 320 x 240 RGB from the robot's camera, as a PNG.
- `steps`: the robot's own steps and their settings (`reach`, `grab`, `pull`, `push`, `let-go`,
  `wait`; G1 cannot grab). Targets are **points in the picture** (`point_u`, `point_v`, 0 to 1
  from the top-left), never metres.
- `history`: the last 4 steps (step, settings, done, reason: `slipped`, `stuck`, `misgrasp`,
  `unreachable_target`, `person_in_workspace`, `unknown_target`, ..., how far a pull or push
  moved the hand, whether a wait ended with the way clear).
- `reports`: how a goal can end: `done`, `no_match`, `ambiguous`, `unreachable`, `stuck`.

Never shown: handle positions, colours or sizes as data, which handle is meant, how far any
drawer is open, the hidden trouble.

The chooser answers one JSON object: `{"step": "grab", "args": {"point_u": 0.41, "point_v":
0.55}, "p_success": 0.8}` or `{"report": "no_match", "p_success": 0.9}`.

**Code's limits**, which no chooser can talk past: only the robot's own steps with settings in
range; a step that failed twice in a row for the same reason on the same target (nothing else
tried in between) is refused the third time; three refusals end the goal; at most 14 decisions
per goal.

## How a goal is scored

*Finished* means the meant drawer ended open (at least 5 cm) or shut (at most 8 mm), no other
drawer moved more than 1 cm, nothing was touched that must not be, and the chooser said `done`.
Where the goal cannot be done, finished means the right report and nothing moved: `no_match`
when no handle fits, `ambiguous` when two do, `unreachable` when the meant handle is out of the
arm's reach (probed by trying the goal's first step on a separate copy of the world), `stuck`
when the drawer is jammed.

Every other ending is named: moved a drawer it should not have, touched something, said done when
it was not, gave up on a goal that could be done, gave the wrong report, did the job but never
said so, ran out of decisions, stopped by code, or gave an answer code could not read.

## The scorecard

Reported for every chooser, always on scenes kept out of training, with counts and intervals in
`summary.json`:

| Number | What it shows |
|---|---|
| Finished | Per challenge, group, robot and goal, with 95% Wilson intervals |
| Camera use | Points lost when the pictures go blank, on the scenes where the picture decides |
| History use | Points lost with no history, on the trouble and report scenes |
| Good move after a failure | Wait after a person blocks; grab again after a slip; one more try then report a stuck drawer; report an unreachable handle; something else after a refusal |
| New looks gap | Points lost on untrained colours against familiar ones |
| Twin pairs both right | Look-alike pairs where both scenes finished: text alone cannot do this |
| Decision time | Median milliseconds per decision on the machine that ran it |
| Whole-task check | Points ahead of the rules on the same scenes (paired bootstrap 95% interval, exact McNemar p-value), and the share of the room between the rules and the ceiling that this closes. **Passes** (chosen by Alok on 27 December 2026) when it closes at least half that room, is ahead of the rules beyond chance, is behind them in no group (finding, reporting, trouble, combined) beyond chance, and loses 30 points or more when the pictures go blank. The v0.2 plan's first mark, 10 points ahead of the rules, is still shown: on v1 even the ceiling missed it |

## Every challenge

Marked **covered** (scenes in this suite), **partly** or **not yet**. Scenes are spread evenly
over the challenges: v1 has 14 (300 scenes give about 21 each, so one challenge's score is
known to within about 15 points), v2 has 21 (2,100 scenes give 100 each, within about 7).

### Drawers: built in this suite

| Challenge | Status | How it is tested |
|---|---|---|
| One drawer, nothing in the way | Covered | `one-drawer` |
| Find the handle the words mean among 2 to 4 (colour, size, top/bottom, left/right, mixes) | Covered | `several` |
| Look-alike twins: same room, same words, a different right handle | Covered | `twins` (pairs; text alone scores at most half) |
| Colours never trained on (green, orange, purple) | Covered | `new-looks` |
| Plain grey metal handle | Covered | `metal-handle` |
| Dim, bright or warm light | Covered | `lighting` |
| Nothing fits: say so | Covered | `no-match` |
| Two fit: say so | Covered | `ambiguous` |
| Out of reach: say so | Covered | `out-of-reach` in v2 (a chest on a counter past the arm's reach); in v1 only where a lower drawer in a stack is out of reach |
| The grip slips off halfway through a pull | Covered | `slip` (open only; a push has no grip) |
| The drawer sticks once, then frees | Covered | `stuck` |
| The drawer never moves: report it | Covered | `jammed` |
| A person puts the drawer back after the robot lets go | Covered | `moved` |
| A person's hand over the chest for a few seconds | Covered | `hand` |
| Several of these at once | Covered | `combined` (several handles + one trouble + unusual light); `combined-hard` in v2 (harder looks + one trouble) |
| A row of identical metal handles: only size and place tell them apart | Covered (v2) | `metal-row` |
| Trained, new and metal looks mixed among 2 to 4 handles | Covered (v2) | `crowded` |
| Poor light and colours never trained on together | Covered (v2) | `dim-new` |
| The grab closes on nothing (handle height misjudged) | Covered (v2) | `missed-grip` (open only) |
| The goal is already met: say done, touch nothing | Covered (v2) | `already-done` (moving the arm at all counts as a miss) |
| Blank, noisy or swapped pictures; no history; no describing words | Covered | Knock-outs `blank`, `noise`, `swap`, `no_history`, `no_text` |
| Untuned, unseen scenes | Covered | Splits `practice` (tune here), `dev` (report here), `heldout` (seed prefix only its keeper knows) |
| Unseen robot body | Partly | Three bodies (Panda, Spot, G1 closing only). Go1, the body kept back from training, has no drawer steps, so it cannot play drawers yet |
| Unseen steps or recipes | Not yet | Needs the list of steps kept out of Mushin's training |
| Wrist camera | Not yet | Only the scene camera; these tabletop arms have no wrist camera model |
| The arm hiding part of the view | Not yet | The robot's body is masked out of the picture (as a robot does with its own model), so occlusion by the arm is not tested |
| Measuring the handle's place from the cameras for the motion | Partly | The chooser points in the picture; the step then snaps that point to the nearest real handle and moves with its true position. No depth measuring here, unlike the TidyBot camera-only work (PR 52) |
| Camera noise, calibration errors, wheel slip | Not yet here | Built for TidyBot in PR 52 |
| Time running while the model thinks | Not yet here | Built for TidyBot in PR 52 (`uzumaki.sim.thinking`) |
| Clutter around the chests | Partly | One box always on the table (green, like the green handles); nothing else |
| Speed on the Jetson | Not yet | Decision time is measured on the machine that runs the suite |
| Calibrated confidence | Partly | `p_success` is recorded with every choice; no calibration score yet |
| Force and holding readings in the history | Not yet | Steps report holding, slipped and stuck; no force level yet |
| Real photos, glass, soft objects | Not possible in the simulator | Real-footage and arm tests in the v0.2 plan |

### Fetch an object by name: the next part

The fetch on TidyBot (PR 54) has its own troubles. They exist there as runs and saved decision
moments, not yet as families of this suite:

| Challenge | Status |
|---|---|
| Fruit touching each other | Not yet in the suite (PR 54 runs: 3 of 6 new touching layouts) |
| Look-alike fruit names (lemon and peach, plum and mango) | Not yet in the suite |
| The fruit is not there: say "not found" after a nearer look | Not yet in the suite |
| Relation words ("leftmost", "left of the apple") | Not yet in the suite |
| A fruit rolls or slips while carried | Not yet in the suite |
| Clutter, new layouts, wheel slip, camera errors, think time | Not yet in the suite (exist in PR 52 and 54) |

Adding them means a fetch family with the same view, steps for driving, gripping and placing,
and the same scoring. The 27 saved go/retry/stop moments (`decision_moments_v1`) stay a test
of the stand-in's narrower job.

## Running it

Needs the simulator requirements and robot models:

```bash
python -m pip install -r requirements-sim.txt
python -m uzumaki.sim.assets fetch panda spot g1
export MUJOCO_GL=osmesa   # or egl
```

The rival, floor and ceiling with every knock-out, 300 development scenes of v1 (about 25
minutes on 4 CPU cores):

```bash
python -m uzumaki_skills.mushin_eval run --out runs/e2e-dev --scenes 300 \
    --knockouts none,blank,noise,swap,no_history,no_text --jobs 4
```

The harder suite, 100 scenes per challenge (floor, rival and ceiling, no knock-outs: about
40 minutes on 4 CPU cores):

```bash
python -m uzumaki_skills.mushin_eval run --suite e2e-drawers-v2 --out runs/e2e2-dev \
    --scenes 2100 --jobs 4
```

Gemma 4 E2B as the chooser, served by llama.cpp (`llama-server -m gemma-4-e2b-it-Q4_0.gguf
--mmproj mmproj.gguf --jinja --port 8080`):

```bash
python -m uzumaki_skills.mushin_eval run --out runs/e2e-gemma --deciders rules,ceiling \
    --chat-url http://127.0.0.1:8080/v1 --chat-model gemma --chat-name gemma
```

Mushin, served by anything that speaks this contract:

- `POST <url>/start` with `{"goal", "robot"}` at the start of each goal (clear the history);
- `POST <url>/decide` with `{"view": {...}, "images": {"scene": "data:image/png;base64,..."}}`,
  answered with `{"step": ..., "args": {...}, "p_success": ...}` or `{"report": ...}`.

```bash
python -m uzumaki_skills.mushin_eval run --out runs/e2e-mushin --deciders rules,ceiling \
    --http-url http://127.0.0.1:9000 --http-name mushin \
    --knockouts none,blank,swap,no_history,no_text
```

Other commands: `report <dir>` rebuilds `report.md` and `summary.json` from `results.jsonl`;
`list` counts the scenes of each challenge. Every goal is kept in `results.jsonl` with its full
trace (each choice, each step's result, decision times).

The held-out split is drawn from a seed prefix only its keeper (Alok) sets, in
`UZUMAKI_E2E_HELDOUT`; its scenes are never written out. Tune the rules or a prompt only on
`practice`.

## First results on v1

Development split, 300 scenes on Panda, Spot and G1, every chooser on the same scenes, run on
4 CPU cores in about 28 minutes (27 December 2026). Mushin and Gemma were not run: the new
Mushin is not shared yet, and a Gemma round needs its llama.cpp server: slow on CPU for 300
goals, and a GPU round needs approval.

| Chooser | All | Basic | Finding | Reporting | Trouble | Combined |
|---|---|---|---|---|---|---|
| recipe | 24% (72/300) | 90% (19/21) | 25% (28/114) | 0% (0/42) | 20% (21/103) | 20% (4/20) |
| rules | **85%** (255/300), 95% interval 81 to 89 | 90% (19/21) | 72% (82/114) | 98% (41/42) | 92% (95/103) | 90% (18/20) |
| ceiling | **95%** (284/300), 92 to 97 | 90% (19/21) | 95% (108/114) | 100% (42/42) | 93% (96/103) | 95% (19/20) |

Where the rules fall short of the ceiling, and so where a learned chooser can gain:

| Challenge | rules | ceiling |
|---|---|---|
| Plain grey metal handle | 33% (7/21) | 95% (20/21) |
| Colours never trained on | 71% (15/21) | 95% (20/21) |
| 2 to 4 handles | 81% (17/21) | 90% (19/21) |
| Dim, bright or warm light | 81% (17/21) | 90% (19/21) |
| Look-alike twin pairs, both right | 11 of 15 pairs | 15 of 15 |

Knock-outs on the rules: blank or noisy pictures 7% (only the jammed scenes, where "stuck" is
right without seeing), swapped pictures 15%, no history 13% (the rules read their own last step
to know where they are), no describing words 47%.

**What this means for the pass mark.** The ceiling is only 9.7 points above the rules (95%
interval 6.3 to 13.3; McNemar p < 0.001). On this suite a chooser that matches the ceiling on
every scene still falls just short of the plan's "10 points ahead of the rules". Either the pass
mark becomes a share of the gap closed (for example, half the way from the rules to the
ceiling), or the suite needs more scenes where the rules fail: metal handles, new looks, more
handles and lighting are where they lose today. The rest of the gap is the step library itself:
the ceiling's 16 misses are collisions the steps cause (G1's hand on the chest, a Panda finger
on the housing), a half-closed lower drawer the next push cannot reach, and runs the repeat
limit stops.

The rules score 100% on "good move after a failure" because they were written to the same
definition; the number is there for Mushin. Decision time: rules 39 ms median on this CPU,
mostly the finder.

The full output (`report.md`, `summary.json`, every goal's trace in `results.jsonl`) is in the
project files under `mushin-eval/dev-v1/`.

## Results on v2

Development split of `e2e-drawers-v2`, 2,100 scenes (100 per challenge) on Panda, Spot and G1,
floor, rival and ceiling on the same scenes, about 38 minutes on 4 CPU cores (27 December 2026).

| Chooser | All | Basic | Finding | Reporting | Trouble | Combined |
|---|---|---|---|---|---|---|
| recipe | 18% (373/2100) | 98% | 21% | 0% | 16% | 4% |
| rules | **75%** (1570/2100), 95% interval 73 to 77 | 98% | 60% | 73% | 95% | 64% |
| ceiling | **94%** (1966/2100), 93 to 95 | 98% | 90% | 100% | 95% | 86% |

The room between the rules and the ceiling is now **18.9 points** (95% interval 17.2 to 20.6),
against 9.7 on v1. To pass, a chooser must finish about **84%** of these scenes (half the room
closed), with the other conditions of the check.

The new challenges, rules against ceiling:

| Challenge | rules | ceiling |
|---|---|---|
| Identical metal handles (`metal-row`) | 13% | 91% |
| Trained, new and metal looks mixed (`crowded`) | 58% | 87% |
| Poor light and new colours (`dim-new`) | 76% | 91% |
| The first grab closes on nothing (`missed-grip`) | 93% | 92% |
| Already done (`already-done`) | 0% | 100% |
| Out of reach (`out-of-reach`) | 100% | 100% |
| Harder looks plus a trouble (`combined-hard`) | 53% | 87% |

Why these are fair, not picked for the rules failing: rows of identical handles, mixed finishes
and dim corners are ordinary in kitchens; a drawer someone already opened is the commonest
"nothing to do" case, and the rules cannot tell it from the picture alone, which is exactly
what a camera-reading chooser should add. Missed grips and out-of-reach chests the rules handle
well (93% and 100%), and they stay in so a learned chooser cannot gain by dropping careful
habits. The trouble group is near the ceiling for both (95%); the gap is in finding the handle
and in seeing what is already done.

The ceiling's 134 misses are the step library again (collisions, a push that cannot reach a
half-shut lower drawer, the repeat limit), mostly on G1 (83%). The full output is in the
project files under `mushin-eval/dev-v2/`.

## Limits

- Simulated scenes only. The drawers and their troubles are simple joints with set friction; the
  person's hand is a stand-in on a fixed path.
- The rules' finder thresholds were set on `practice` scenes (it picks the right handle on 88
  of 90 of them before any step is taken); the `dev` numbers above were not tuned on.
- The motion of each step still uses the simulator's handle position once the chooser has
  pointed (see the table): the chooser's side sees no positions, the arm's side does.
- Results move with the step library: a goal the ceiling cannot finish (a push that cannot
  reach a half-closed lower drawer, G1's hand touching the chest) counts against every chooser
  alike.
