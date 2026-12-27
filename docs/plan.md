# The Uzumaki plan

Last updated: 27 December 2026.

This is the whole plan on one page: what we are building, what each part must do, where each part stands, and what comes next. It sits above the [roadmap](roadmap.md), which lists the original harness features in order. Where the two differ, this page is newer.

Each item is marked as one of:

- **Settled:** decided by the project owner.
- **Proposed:** suggested, not yet agreed. It can change.
- **Open:** a question nobody has answered yet.

## 1. The goal

A robot in a real home that you can ask for things ("Could you bring me the orange, please?") and that gets them done, safely, using only what it can sense itself.

- **Real homes** are the target, not a lab or a simulator. (Settled)
- The robot works **only from its own cameras and its own body sensors** (joint angles, wheel turns, finger positions). The simulator never tells the robot where anything is. True positions are used only to score a run afterwards. (Settled)
- No outside cameras, no list of what is in the room, no given positions for tables, objects or drop-off spots. Sizes are measured, never given. (Settled)
- Everything runs **on the robot**, on a **Jetson Orin Nano 8 GB**. (Settled as the target board; not measured yet)
- The harness works for **any robot body** and **any model**. A new robot is described by its parts; a model is a setting. (Settled)
- **Two levels.** A higher loop breaks the person's request into short goals ("open the drawer with the blue handle") and does not depend on Mushin. Our own model, **Mushin**, gets one short goal at a time and works out the small steps itself (reach, grab, pull, let go). (Settled, 25 December)
- Until the new Mushin is ready, the fetch uses a stand-in: Gemma writes the steps and Gemma decides go, retry or stop before each one. (Stand-in, to be replaced)

## 2. The parts at a glance

```text
 Person speaks or types
        |
 [1] Speech in  ............................ (Proposed)
        |
 [2] Higher loop (Gemma 4 E2B)              breaks the request into short goals
        |
        v      for each short goal:
 [5] Mushin                                 picks the next small step, again and again,
        |                                   until the goal is done or can't be done
        v      for each step:
 [3] Object finder (open: see part 3)       which thing in the picture is "the orange"
 [4] Measuring code (stereo depth)          where it is, how wide, where the robot is
 [6] Skills and world tools                 reach, grab, pull, place: code moves and checks
 [7] Movement style model ................. (Proposed)
        |
 [8] Harness core: plan state, limits, checks, evidence log, memory, safety
 [9] Simulator and scorer: the world, plus truth for scoring only
[10] Jetson Orin Nano 8 GB: where it all has to fit
        |
 [1] Speech out: "Here is your orange."
```

The split of work:

- **Higher loop (Gemma):** what to do, as short goals. (Settled)
- **Mushin:** how to do one short goal, one small step at a time, picked from the skills the robot has. (Settled)
- **Code:** moves the robot, measures, and checks every step. (Settled)

A model never says where something is in centimetres, and a model's claim of success never counts as success.

**Today's stand-in (in [PR 54](https://github.com/alokdidde/uzumaki/pull/54)):** there is no Mushin in the fetch yet. Gemma writes the fixed list of steps itself, and Gemma decides go, retry or stop before each step. When a retry won't help, it can only stop. This is a placeholder until the new Mushin is ready.

## 3. What each part must do

### [1] Speech in and out (Proposed)

- **Job:** turn the person's voice into text, and speak short answers back ("I can't find a mango.").
- **Expected:** works offline on the board; small; can be interrupted by the person.
- **Now:** tried once inside the mission loop test ([PR 50](https://github.com/alokdidde/uzumaki/pull/50)): Gemma transcribed speech well, Kokoro spoke (about 1.1 GB of GPU memory). Not part of the main work yet.

### [2] Higher loop: Gemma 4 E2B (Settled)

- **Job:** read the request and break it into short goals: "pick up the orange", "bring it to the red mark", "open the drawer with the blue handle". It does not depend on Mushin. (Settled)
- **Input:** the request and the head camera picture.
- **Output:** short goals in a form that code checks (known kinds of goal, one object, one destination).
- **Must:** say "not found" or ask when the thing is not there, instead of guessing. Plan again when a goal comes back as stuck or not possible.
- **Must not:** give positions, sizes or say a goal was done.
- **Now:** in today's stand-in it writes the small steps too (11 of 11 plans right in the replay test). Once Mushin is in, it writes only short goals. Qwen3.5 0.8B, 2B and 4B were tried for this role and did worse, so Gemma stays.
- **Later (Proposed):** longer requests ("tidy the room") through the mission loop test in [PR 50](https://github.com/alokdidde/uzumaki/pull/50).

### [3] Object finder (Open: separate finder or Mushin)

- **Job:** find the requested object in the camera picture.
- **Open:** whether Mushin finds the object itself, or a separate finder such as YOLOE-26 does it and hands Mushin the result. Not decided yet. The fetch work chose YOLOE-26 + Gemma for today's stand-in, and that is what is built.
- **How today:** YOLOE-26 cuts out every object from a fixed list of household words; Gemma names the cut-outs; code solves phrases like "leftmost" or "left of the apple".
- **Expected:** the right object nearly every time; "not found" when it isn't there; name once, then follow the object by its 3D position instead of asking again.
- **Now:** right fruit 45 to 50 of 50 from the head camera in the naming tests; phrases 14 of 40 by Gemma alone, now solved by code. YOLOE-26 is AGPL-3.0, so it stays an optional add-on.
- **Weak spots:** similar fruit swapped (lemon and peach, plum called mango); the wrist camera often gets no outline.

### [4] Measuring code (Settled)

- **Job:** every number the robot uses: depth from the stereo cameras, object position and width, table tops, where the robot itself is, where to put the object down.
- **Expected:** errors of a few millimetres up close and 1 to 3 cm from the head camera; corrects for wheel slip and slightly misplaced cameras; no learned model needed.
- **Now:** in [PR 52](https://github.com/alokdidde/uzumaki/pull/52): head estimate about 1 to 3 cm off, wrist about 2.5 mm, width about 2 mm; robot position about 1 cm after correction.
- **Still given by the simulator:** the floor height. Removing it is on the list.

### [5] Mushin: one short goal, step by step (Settled role)

See section 4 for what the harness needs from it.

- **Job:** take one short goal and pick the next small step from the skills the robot has (reach, grab, pull, push, let go), again and again, until the goal is done. When a step fails it can pick a different step, not only repeat the same one. (Settled: the higher loop sends short goals)
- **Reports back:** done, stuck, or not possible, so the higher loop knows whether to move on or plan again. (Proposed in the Mushin project)
- **Code's part:** code moves the arm for each step and checks whether the step worked. Mushin never moves a joint itself.
- **Now:** not in the fetch yet. The stand-in is Gemma deciding go, retry or stop before each fixed step: 15 of 27 saved decision moments right, and it tends to say "retry" when "stop" is right.

### [6] Skills and world tools (Settled)

- **Job:** the actual moves: drive to, reach, grip, lift, carry, place, look again.
- **Expected:** each move corrects itself while it runs (follows a moving object, brakes when blocked) and reports a plain reason when it fails: missed grip, slipped, out of reach, blocked.
- **Steps for Mushin:** small steps that can be called alone and in any order, refused with a reason when they don't fit the moment (drawer steps in PR 53).
- **Now:** the camera-only grip in PR 52; live correction in [PR 51](https://github.com/alokdidde/uzumaki/pull/51); ten tabletop skills and small drawer steps in [PR 49](https://github.com/alokdidde/uzumaki/pull/49) and [PR 53](https://github.com/alokdidde/uzumaki/pull/53).
- **Weak spots:** fingers bump a fruit's neighbour when fruits touch; round fruit can roll or slip while driving.

### [7] Movement style model (Proposed)

- **Idea:** Mushin picks *which* step, a second model shapes *how* the motion looks (calm, quick, careful), trained with flow matching.
- **Status:** not agreed and not started. Free arm moves first, walking last.

### [8] Harness core (Settled, mostly built)

- **Job:** hold the plan in code, enforce limits (time, retries, model calls, spending), check each step's result by code, keep a full evidence log of every decision, and keep generated code in a locked-down worker.
- **Memory:** a setting with several strategies (none, outcome ledger, repeat guard). With Mushin v0.1, no history is sent, by the decision of 12 December. The new Mushin is planned to see what it just tried and what happened, so this changes when it arrives.
- **Must:** stay robot-agnostic and model-agnostic; never accept a model's word as proof.
- **Now:** on main (features 01 to 18 of the roadmap, plus memory, cost limits and the skill generator).

### [9] Simulator and scorer (Settled)

- **Job:** MuJoCo worlds that feel like the real thing: noisy stereo cameras, wheel slip, small calibration errors, time that keeps running while models think.
- **Must:** give the robot side nothing but sensor readings. Robot code that reads a true position fails on purpose.
- **Now:** TidyBot with a head and a wrist stereo camera does the fetch work; eight robot bodies exist for other tasks.
- **To add:** uneven floors, motor delay, floor height from the cameras.

### [10] Jetson Orin Nano 8 GB (Settled target, not measured)

Everything resident at once, nothing swapped in and out. A starting memory budget (Proposed):

| Part | Memory (measured elsewhere) |
| --- | --- |
| Gemma 4 E2B, 4-bit, with picture input | about 2.6 to 2.8 GB |
| YOLOE-26 | not measured on the board |
| Mushin | open; target small and 8-bit |
| Speech out (Kokoro) | about 1.1 GB on a desktop GPU |
| Room left for the system and cameras | the rest of 8 GB |

- **Speed:** Gemma is reported at 21 to 43 tokens (word pieces) per second on this board. YOLOE through TensorRT should be about 3 times faster, but the search words are fixed when it is built.
- **Now:** the board exists and is not set up yet.

## 4. What the harness needs from Mushin

Mushin is open ended: its inside is up to its designer. This section says only what the harness needs from the outside, and how we will measure it.

### Its job in the harness (Settled)

The higher loop sends Mushin **one short goal**, such as "open the drawer with the blue handle" or "pick up the orange". Mushin picks the small steps itself, one at a time, from the skills the robot has, and keeps going until the goal is done or cannot be done. When something goes wrong (a slip, a missed grip) it can switch to a different step instead of only retrying the same one. Code moves the robot and checks each step.

This was chosen over the simpler option, where Gemma writes the steps and Mushin only says go, retry or stop. That simpler option is what today's stand-in does with Gemma, and it stays only until Mushin is ready.

### What the harness can give it

- The camera pictures: head and wrist, colour and depth.
- The short goal.
- The skill cards: which small steps this robot has and what each one needs.
- What it just tried and what happened (worked, missed grip, slipped, out of reach, blocked, refused with a reason).
- The robot's own readings: gripper open or closed, finger width, joint angles, whether the object and the target are within reach.
- Measured facts from code (object position and width), if Mushin does not find the object itself (see the open question).

### What it must give back

- The next small step and its settings, from the robot's skill cards. Code checks it and refuses a step that doesn't fit the moment.
- When it stops: done, stuck, or not possible, so the higher loop knows what to do next. (Proposed in the Mushin project)
- A confidence that means something: when it says 90 %, it should be right about 9 times in 10. (Proposed)

### What it must do well

1. **Really use the camera.** v0.1 gave the same answers with a black or scrambled picture. The new one must change its answer when the picture changes.
2. **Read what just happened.** v0.1 never saw results, so it repeated failed choices. The new one must react to a failed step, often by picking a different one.
3. **Know when to give up.** Report stuck or not possible when the object is gone, out of reach or the goal can't be done, instead of trying forever.
4. **Be fast and small.** Fast enough on the Jetson that the world has not changed by the time it answers, and small enough to sit beside Gemma and the finder in 8 GB.
5. **Work on bodies, skills and rooms it has not seen.**

### What the Mushin project has planned for v0.2 (Proposed, can change)

- Base model Qwen3.5-0.8B, which may change before the big training run.
- Inputs: camera pictures, the goal, the robot's state and the skill cards. Planned to see what it just tried and what happened.
- New skills for it in [PR 49](https://github.com/alokdidde/uzumaki/pull/49) (SO-101, Panda, Spot and G1; Go1 kept out as the unseen body) and small drawer steps in [PR 53](https://github.com/alokdidde/uzumaki/pull/53).
- Latest camera test: right 72 % of the time on unseen scenes with real pictures, 29 % with blank ones. In that test the simulator still gave object positions.

### How we will measure it

- **A step-choice test (to build):** saved moments where the right next step is known, including moments after a failure where a different step is right. This is the main test for Mushin's job.
- **The 27 saved decision moments** (`decision_moments_v1`, `python -m uzumaki.sim.decision_bench`, in PR 54). These test only go, retry or stop, the stand-in's job, so they cover just one part of Mushin's. Gemma gets 15 of 27; the much bigger Qwen3.5 9B gets 21 of 27. They stay a test only and never go into training.
- **The camera check:** the same scenes with the pictures recoloured, blacked out or noisy. The answer should change when it should, and only then.
- **Full runs** on new, unseen layouts, side by side with today's Gemma stand-in: goals done, wrong object, time per goal. Positions must come from the robot's own cameras here, not the simulator.
- **The hard scenes** from the v0.1 test (clutter, odd box sizes, stacking, dropped objects, moved goal).

### Training data the harness can record (Proposed)

The harness can record many simulated runs with every step choice: the pictures, the goal, the step, what happened next, and the right answer known from the simulator. Failures can be injected on purpose so there are plenty of examples where a different step is right, or where giving up is right.

### Open questions for Mushin

- Does Mushin find the object itself, or does a separate finder such as YOLOE-26 do it? (Skipped so far, still open.)
- Does it output positions (for example where the box is), or only steps? (The harness rule is that code measures; a position from Mushin would be a hint to check, not a fact.)
- Which base model and size for the big training run?
- Should the harness record the training data, and in what format?

## 5. Where things stand

**On main:** the harness core, eight simulated robots, the model planner and skill generator, memory strategies, cost limits, the README and branding.

**In open pull requests (not on main yet):**

| PR | What |
| --- | --- |
| [48](https://github.com/alokdidde/uzumaki/pull/48) | Full HD simulator video |
| [49](https://github.com/alokdidde/uzumaki/pull/49) | Ten tabletop skills planned for Mushin v0.2 |
| [50](https://github.com/alokdidde/uzumaki/pull/50) | Mission loop: two levels and spoken requests (test) |
| [51](https://github.com/alokdidde/uzumaki/pull/51) | Live correction in pick and place |
| [52](https://github.com/alokdidde/uzumaki/pull/52) | Camera-only find and grip on TidyBot |
| [53](https://github.com/alokdidde/uzumaki/pull/53) | Drawer skills split into small steps (after 49) |
| [54](https://github.com/alokdidde/uzumaki/pull/54) | Fetch a fruit by name (after 52) |

**Latest fetch numbers (simulation, CPU only):** 6 of 7 delivered on the first set; 16 of 20 right on new layouts, and 6 of 10 on fresh ones. A delivery takes about 3 minutes on 4 CPU cores, most of it model time.

## 6. The order of work (Proposed)

One step at a time. Each step ends with numbers and a short video.

1. **Merge the base.** Review and merge PR 52, then PR 54.
2. **Finish the fetch.** Fix fingers bumping neighbours, wrong names, rolling fruit; make "not found" reliable; bring a delivery well under 3 minutes.
3. **Record training data for Mushin.** Many simulated runs with every step choice, including injected failures. Build the step-choice test at the same time. Start once the open questions in section 4 are answered.
4. **Put the new Mushin in.** Gemma then writes short goals only, and Mushin picks the steps. Compare it with the Gemma stand-in on the step-choice test, the camera check and full runs.
5. **More realism.** Floor height from the cameras, uneven floors, motor delay.
6. **On the Jetson.** Set up the board, measure memory and speed of every part together, then speed up with TensorRT.
7. **More tasks.** Ideas so far: sorting, stacking, clearing a table, a shelf, a drawer, a mug held by the handle without spilling.
8. **Later:** speech in and out, the top level for long requests, the movement style model, and a real robot.

## 7. How we will know it works (Proposed)

- **Fetch:** the right object delivered on new layouts, at least 9 times in 10, with no wrong objects.
- **Honesty:** "not found" every time the object is not there.
- **Mushin:** picks the right step more often than the Gemma stand-in, recovers from failures by switching steps, beats it on full runs, and passes the camera check.
- **Board:** every part fits in 8 GB together, and a delivery takes about a minute.
- **Safety:** never a collision the robot did not report; stops rather than guesses.

## 8. Not doing now

- Polished demo videos of Mushin (on hold until the owner says go).
- New paid GPU time without approval.
- Real hardware runs.
- Retraining Mushin on outcomes for v0.1.

## 9. Still unknown

- A real robot: which one, and when.
- How the stereo cameras behave in real light and on shiny or dark objects.
- Uneven floors and real wheel slip.
- Real speed on the Jetson.
