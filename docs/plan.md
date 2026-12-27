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
- Our own decision model, **Mushin**, takes the decision role once it is ready. Until then Gemma fills that role. (Settled)

## 2. The parts at a glance

```text
 Person speaks or types
        |
 [1] Speech in  ............................ (Proposed)
        |
 [2] Top planner (Gemma 4 E2B)              turns the request into a plan of steps
        |
        v      for each step:
 [3] Object finder (YOLOE-26 + Gemma)       which thing in the picture is "the orange"
 [4] Measuring code (stereo depth)          where it is, how wide, where the robot is
 [5] Decision model (Gemma now, Mushin)     go, retry or stop
 [6] Skills and world tools                 drive, reach, grip, place, with live correction
 [7] Movement style model ................. (Proposed)
        |
 [8] Harness core: plan state, limits, checks, evidence log, memory, safety
 [9] Simulator and scorer: the world, plus truth for scoring only
[10] Jetson Orin Nano 8 GB: where it all has to fit
        |
 [1] Speech out: "Here is your orange."
```

The split of work is fixed: **models name and decide, code measures and checks.** A model never says where something is in centimetres, and a model's claim of success never counts as success.

## 3. What each part must do

### [1] Speech in and out (Proposed)

- **Job:** turn the person's voice into text, and speak short answers back ("I can't find a mango.").
- **Expected:** works offline on the board; small; can be interrupted by the person.
- **Now:** tried once inside the mission loop test ([PR 50](https://github.com/alokdidde/uzumaki/pull/50)): Gemma transcribed speech well, Kokoro spoke (about 1.1 GB of GPU memory). Not part of the main work yet.

### [2] Top planner: Gemma 4 E2B (Settled)

- **Job:** read the request and write the plan: which object, which steps, where to bring it.
- **Input:** the request and the head camera picture.
- **Output:** a plan form that code checks (only known steps, one object, one destination).
- **Must:** say "not found" or ask when the thing is not there, instead of guessing. Plan again after a failed step when asked.
- **Must not:** give positions, sizes or say a step worked.
- **Now:** plans 11 of 11 in the replay test. Qwen3.5 0.8B, 2B and 4B were tried and did worse, so Gemma stays.
- **Later (Proposed):** a top level above this for long requests ("tidy the room"), from the mission loop test.

### [3] Object finder: YOLOE-26 + Gemma naming (Settled)

- **Job:** find the requested object in the camera picture.
- **How:** YOLOE-26 cuts out every object from a fixed list of household words; Gemma names the cut-outs; code solves phrases like "leftmost" or "left of the apple".
- **Expected:** the right object nearly every time; "not found" when it isn't there; name once, then follow the object by its 3D position instead of asking again.
- **Now:** right fruit 45 to 50 of 50 from the head camera in the naming tests; phrases 14 of 40 by Gemma alone, now solved by code. YOLOE-26 is AGPL-3.0, so it stays an optional add-on.
- **Weak spots:** similar fruit swapped (lemon and peach, plum called mango); the wrist camera often gets no outline.

### [4] Measuring code (Settled)

- **Job:** every number the robot uses: depth from the stereo cameras, object position and width, table tops, where the robot itself is, where to put the object down.
- **Expected:** errors of a few millimetres up close and 1 to 3 cm from the head camera; corrects for wheel slip and slightly misplaced cameras; no learned model needed.
- **Now:** in [PR 52](https://github.com/alokdidde/uzumaki/pull/52): head estimate about 1 to 3 cm off, wrist about 2.5 mm, width about 2 mm; robot position about 1 cm after correction.
- **Still given by the simulator:** the floor height. Removing it is on the list.

### [5] Decision model: go, retry or stop (Gemma now, Mushin later)

This is the part Mushin will fill. See section 4 for what the harness needs from it.

- **Job:** before each step and after each result, decide: go on, try the step again, or stop and tell the person.
- **Now:** Gemma 4 E2B fills the role. It gets 15 of the 27 saved decision moments right and tends to say "retry" when "stop" is right.

### [6] Skills and world tools (Settled)

- **Job:** the actual moves: drive to, reach, grip, lift, carry, place, look again.
- **Expected:** each move corrects itself while it runs (follows a moving object, brakes when blocked) and reports a plain reason when it fails: missed grip, slipped, out of reach, blocked.
- **Now:** the camera-only grip in PR 52; live correction in [PR 51](https://github.com/alokdidde/uzumaki/pull/51); ten tabletop skills and small drawer steps in [PR 49](https://github.com/alokdidde/uzumaki/pull/49) and [PR 53](https://github.com/alokdidde/uzumaki/pull/53).
- **Weak spots:** fingers bump a fruit's neighbour when fruits touch; round fruit can roll or slip while driving.

### [7] Movement style model (Proposed)

- **Idea:** Mushin decides *what* to do, a second model shapes *how* the motion looks (calm, quick, careful), trained with flow matching.
- **Status:** not agreed and not started. Free arm moves first, walking last.

### [8] Harness core (Settled, mostly built)

- **Job:** hold the plan in code, enforce limits (time, retries, model calls, spending), check each step's result by code, keep a full evidence log of every decision, and keep generated code in a locked-down worker.
- **Memory:** a setting with several strategies (none, outcome ledger, repeat guard). With Mushin, no history is sent.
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

### Its job in the harness

Right now the slot is the **go, retry or stop decision** (part 5). Mushin v0.1 was built for a different slot: picking the next skill and its settings. Both are possible; which one the new Mushin fills is open (see below).

### What the harness can give it

- The camera pictures: head and wrist, colour and depth.
- The request and the plan, the next step, the last step and its result (worked, missed grip, slipped, out of reach, blocked).
- The robot's own readings: gripper open or closed, finger width, whether the object and the target are within reach.
- A short history, if Mushin wants one (off by default).

### What it must give back

- One decision from a fixed list, for example go, retry or stop. Code checks it.
- A confidence that means something: when it says 90 %, it should be right about 9 times in 10.

### What it must do well

1. **Really use the camera.** v0.1 gave the same answers with a black or scrambled picture. The new one must change its answer when the picture changes.
2. **Read what just happened.** v0.1 never saw results, so it repeated failed choices. The new one must react to a failed step.
3. **Know when to stop.** Stop when the object is gone, out of reach or the task is impossible, instead of retrying forever.
4. **Be fast and small.** Fast enough on the Jetson that the world has not changed by the time it answers, and small enough to sit beside Gemma and YOLOE in 8 GB.
5. **Work on bodies and rooms it has not seen.**

### How we will measure it

- **The 27 saved decision moments** (`decision_moments_v1`, `python -m uzumaki.sim.decision_bench`, in PR 54). Gemma gets 15 of 27; the much bigger Qwen3.5 9B gets 21 of 27. These 27 stay a test only and never go into training.
- **The camera check:** the same scenes with the pictures recoloured, blacked out or noisy. The answer should change when it should, and only then.
- **Full fetch runs** on new, unseen room layouts, side by side with Gemma in the same slot: delivered, wrong object, time per delivery.
- **The hard scenes** from the v0.1 test (clutter, odd box sizes, stacking, dropped objects, moved goal).

### Training data the harness can record (Proposed)

The harness can record many simulated runs with every decision moment: the pictures, the step, what happened next, and the right answer known from the simulator. Failures can be injected on purpose so there are plenty of "retry" and "stop" examples.

### Open questions for Mushin

- Which slot: go/retry/stop, picking the next step, or both?
- Does it learn from camera pictures, and does it see what happened after each action?
- Does it output positions (for example where the box is), or only decisions? (The harness rule is that code measures; a position from Mushin would be a hint to check, not a fact.)
- Which base model and size? Is it still Qwen3.5 0.8B?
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
3. **Record training data for Mushin.** Many simulated runs with all decision moments, including injected failures. Start once the open questions in section 4 are answered.
4. **Put the new Mushin in.** Compare it with Gemma on the 27 moments, the camera check and full fetch runs.
5. **More realism.** Floor height from the cameras, uneven floors, motor delay.
6. **On the Jetson.** Set up the board, measure memory and speed of every part together, then speed up with TensorRT.
7. **More tasks.** Ideas so far: sorting, stacking, clearing a table, a shelf, a drawer, a mug held by the handle without spilling.
8. **Later:** speech in and out, the top level for long requests, the movement style model, and a real robot.

## 7. How we will know it works (Proposed)

- **Fetch:** the right object delivered on new layouts, at least 9 times in 10, with no wrong objects.
- **Honesty:** "not found" every time the object is not there.
- **Mushin:** beats Gemma on the 27 moments and on full runs, and passes the camera check.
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
