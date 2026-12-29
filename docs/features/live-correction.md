# Live correction for simulated pick and place

Status: implemented in `uzumaki.sim.live`. It is on by default for every body that uses `SimWorld`'s own `pick` and `place`: the SO-101, Panda, Spot, G1 and the standing Go1. ALOHA's handover has its own two-arm pick and still plays a fixed plan. It is tested by `tests/test_live.py` and by every simulator test.

## Why

Before this change, `pick` and `place` planned once and played the motion to the end. If the box slid or slipped, or the goal moved after the plan was made, the skill went on regardless. The planner found out only from the result, after the motion had finished.

A simulated comparison (`experiments/realtime/`, 40 scenes per scene type) gave these results for the five disturbed scene types. Those are nudge, drift, slip, goal moved, and a hand in the way for 2 s.

| How the arm moves | Disturbed scenes finished | Hits on the hand |
|---|---|---|
| Plan once, planner retries after a miss | 150 of 200 | 40 of 40 |
| Live correction, built in | 199 of 200 | 0 |

With live correction, the arm finished in about half the time.

## What the tools do now

- **Re-read and re-plan at 20 Hz.**
  - `pick` re-reads the box every 50 ms through `Perception`, which is late and noisy by setting. It smooths the readings with a short least-squares fit that leads a moving box. It re-plans the grasp with the same `plan_grasp` geometry when the box has moved more than 4 mm or 3°.
  - `place` re-plans when the goal moves, but only when the place was asked for at the goal.
  - While the hand touches the box, the plan is frozen. The box then moves because of the hand, not on its own.
- **A servo, not a fixed curve.** The joints move in a straight line together, within speed and acceleration limits, and slow down so they don't overshoot. When chasing a moving box, they also follow the box's velocity.
- **Stop early, with a reason.** The tool stops mid-motion, brakes, and returns `status: "error"` with a `reason`. The observation's `tool_result` carries the same word. The reasons are the same words as the drawer steps':
  - `misgrasp`: closed on nothing.
  - `slipped`: the box was lost while lifting or carrying. The gripper opens, and the box is no longer held.
  - `unreachable`: the box moved out of reach and stayed there, or the arm could not get there in time.
  - `blocked`: something stayed in the carry path for 4 s. The arm pauses while the path is blocked and keeps holding the box. A world says what blocks it through `SimWorld._path_blocked`. A world with `workspace_clear()` (a person in the workspace) counts that as blocked.
- **No change to the protocol.** Result words, outcomes and the log schema are unchanged. The rule planner maps `slipped` to the outcome `misgrasp`, so it picks again.

## Drawer steps

`reach`, `grab` and `pull` (`uzumaki_skills.steps`) keep their planned motions but are watched 20 times a second through `SimWorld._watch`. Set `live_motion = False` and they play to the end as before.

- **`reach` and `grab`.** These pause while `workspace_clear()` is false, and stop as `blocked` after 4 s. If the handle moves more than 4 mm, they plan again and come in again, up to 3 times. After that, or if no new plan exists, they stop as `unreachable`. While closing on the bar, they are not watched.
- **`pull`.** After each piece of the line, the pull checks two things:
  - Is the handle still held? If not, two checks in a row, it stops as `slipped`.
  - Has the drawer moved? If the pull has gone 2 cm and the drawer has moved less than 5 mm, it stops as `stuck`.

  On a stop, the arm is commanded to where it is, so it stops pulling. On a jammed drawer, it stops in 0.9 s rather than 1.5 s. Played to the end, the hand pulls off the handle and reports `slipped`, so the reason was wrong as well as late.

## Opting out

`SimWorld.live_motion = False` restores the plan-once motion. TidyBot and the walking Go1 opt out for now. With live correction on, 3 frozen fetch cases changed outcome: the box turned in the grip, or a wheel knocked it. Check them again before generating fetch data with it on.

## Limits

- Simulation only. A real robot needs a camera tracker that gives the box's pose about 10 to 20 times a second.
- Boxes that move faster than about 4 cm/s outrun the arm.
- A blocker that never leaves ends as `blocked`. Something above the skill has to choose differently.
