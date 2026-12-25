# Tabletop skill library

Status: implemented as the optional package `uzumaki_skills` (task pack `tabletop`, protocol `tabletop-v1`), tested by `tests/test_tabletop.py`. It adds ten skills for Mushin v0.2: seven that move things, in a library the harness loads as a plugin, and three that do not depend on the robot's arm, in the harness core.

## The ten skills

| Skill | What it does | Robots it is checked on | Where it lives |
|---|---|---|---|
| `push-to` | Slides the object along the table to a spot without lifting it | SO-101, Panda, Spot, G1 | library |
| `sweep-aside` (unseen) | Pushes the object sideways out of a marked keep-clear circle | SO-101, Panda, Spot, G1 | library |
| `stack-on` | Picks the object and sets it down, centred, on a grey block | SO-101, Panda, Spot, G1 | library |
| `press-button` (unseen) | Presses a spring-loaded button until it clicks | SO-101, Panda, Spot | library |
| `open-drawer` | Hooks the handle and pulls the drawer open | Panda, Spot | library |
| `close-drawer` | Pushes an open drawer shut by its handle | Panda, Spot, G1 | library |
| `test-weight` | Lifts the object a little to feel whether it is too heavy to carry, then sets it down | SO-101, Panda, Spot, G1 | library |
| `look-again` | Moves the camera closer over the object for a better position estimate | SO-101, Panda, Spot, G1 | core |
| `ask` | Asks the person what they meant when the request fits more than one target | SO-101, Panda, Spot, G1 | core |
| `wait` | Holds still while a person's hand is in the workspace, up to 5 s | SO-101, Panda, Spot, G1 | core |

"Unseen" skills are kept out of Mushin's training (`uzumaki_skills.pack.UNSEEN_SKILLS`) so the skills pilot can test whether it uses a skill from its description alone. `sweep-aside` is close to `push-to`; `press-button` and `wait` are unlike any trained skill, so the pilot reports the two kinds separately.

Go1 is left out of every skill: it is the robot kept back for testing. `look-again`, `ask` and `wait` use no arm-specific motion apart from moving the camera, so they should work on the other bodies too, but they were only run on the four above.

Not built, and why:

- `press-button` on G1: the thumb hits the button's base before the cap clicks.
- `open-drawer` on G1: no hook pose behind the handle that the hand can reach without touching the housing.
- Drawers on SO-101: the arm is too short to reach behind the handle and stroke 7 cm.

## How it fits the harness

- **Core** (`uzumaki`): `look`, `ask` and `wait` are world tools in `uzumaki.sim.interaction.InteractionTools`, and their skill bodies are in `uzumaki.baseline` (`look-again@1`, `ask@1`, `wait@1`). Core also gained three small extension points the library uses: `uzumaki.baseline.register_skill_body`, `uzumaki.sim.run.register_sim_protocol` (a protocol name mapped to a world factory) and an `extras` hook on `uzumaki.sim.scene.build_model` that adds props to a scene.
- **Library** (`uzumaki_skills`): the props (button, drawer, block, a person's hand, a decoy target, a keep-clear marker), the world tools that move them (`push`, `press`, `pull_drawer`, `push_drawer`, `lift_test`, plus a `pick` with a carry-load limit and a `place` that clears the block), the seven skill bodies, a case generator, the rule selector `tabletop-rule-selector-v1` and the task pack. It registers through the `uzumaki.plugins` entry point, so installing the package makes it available; `uzumaki_skills.register()` does the same by hand.
- **Skill generation**: the pack carries a generator card describing all twelve tools and one capability a model may be asked to write, `slide-box` (observe, push, abort), with `push-to` as the scripted reference. It has not been run against a model yet.
- **The world refuses arm motion while a person's hand is in the workspace**: every arm-moving tool (`pick`, `place`, `push`, `press`, `pull_drawer`, `push_drawer`, `lift_test`, `look`) is rejected with `person_in_workspace` until the hand has left, whatever the skill or planner chose. Rerunning all place cases with this guard gave the same results as the table below.
- **Without the simulator** the plugin still loads (task pack, skills, selector); the `tabletop-v1` simulator protocol is registered only when MuJoCo is installed.
- **Skill set**: `src/uzumaki_skills/data/skills_tabletop_v1.json` holds the ten skills plus `observe-scene`, `pick-box`, `place-box` and `pick-and-place` for the new protocol.
- **One place for each movement**: every motion is planned and run inside one world tool (`push`, `press`, `pull_drawer`, `push_drawer`, `lift_test`), so a learned or live-corrected controller can replace a tool without touching skills or the planner.

The observation adds `goal` (kind and the person's request), `candidate_targets`, `keep_clear`, `stack_block`, `button`, `drawer`, `estimate_quality`, `person_in_workspace`, `weight`, `object_size_m` and `robot_base`. The privileged evaluator checks each goal from the true state (the drawer joint, the button's click, the box on the block, the box outside the circle) and ends a case as `collision` if the arm touches a prop it should not, the box touches anything but the hand, or anything touches the person's hand.

## Cases

`uzumaki_skills.cases.generate_case(rig, seed, goal, ...)` draws geometry from the robot's own development positions. Goals: `place`, `move`, `clear`, `stack`, `press`, `open_drawer`, `close_drawer`. Situations on top of a goal: a coarse first position estimate (`look-again`), an unclear request with two candidate targets (`ask`), a person's hand in the workspace that leaves after a while (`wait`), a box that looks heavy (metal finish), and one that is heavy (0.9 kg, over the 0.5 kg carry limit, so it must be pushed). `uzumaki_skills.pack.dev_cases(rig, per)` builds the development set used below. No held-out case set exists for `tabletop-v1` yet; whoever keeps one should draw it from seeds not used here.

## Results on this branch

Every development case of every goal, eight per goal and situation per robot (352 runs, the rule selector planning, `uzumaki_skills.pack.dev_cases(rig, 8)`): **341 completed**. Failures are listed under the table.

| Goal (skills used) | SO-101 | Panda | Spot | G1 |
|---|---|---|---|---|
| Move a heavy box (`test-weight`, then `push-to`) | 5/8 | 7/8 | 8/8 | 7/8 |
| Move a box that only looks heavy (`test-weight`, then carry) | 8/8 | 8/8 | 8/8 | 8/8 |
| Clear the circle (`sweep-aside`) | 8/8 | 8/8 | 8/8 | 8/8 |
| Stack (`stack-on`) | 6/8 | 8/8 | 8/8 | 8/8 |
| Press the button (`press-button`) | 7/8 | 8/8 | 8/8 | not built |
| Open the drawer (`open-drawer`) | not built | 7/8 | 8/8 | not built |
| Close the drawer (`close-drawer`) | not built | 8/8 | 8/8 | 8/8 |
| Rough first estimate (`look-again`, then pick and place) | 8/8 | 8/8 | 8/8 | 8/8 |
| Unclear request (`ask`, then pick and place) | 6/6 | 8/8 | 8/8 | 8/8 |
| Hand in the way (`wait`, then pick and place) | 8/8 | 8/8 | 8/8 | 7/8 |
| Existing pick and place and carry, for reference | 18/18 | 16/16 | 16/16 | 15/16 |

The 11 failures: 7 times the robot reported the target out of reach and stopped without touching anything (SO-101 pushing a heavy box 3, SO-101 stacking 2, Panda pushing 1, and one ordinary G1 pick and place), which is a refusal rather than a mistake; 1 G1 push ran out of attempts; 3 ended in a contact the evaluator forbids (SO-101's shoulder brushed its camera stand while pressing, a Panda finger touched the drawer housing while opening, G1's thumb touched the person's hand while waiting).

A first pass found three weak spots that are fixed here: the drawer's tray rubbed its housing and sprang back open (Panda closed 4/8), `sweep-aside` chose its direction from the table centre instead of the robot (now from `robot_base`), and pushing counted any finger link touching the box as a collision on G1 (any part of the hand may now push; the arm still may not).

A 100 s clip of all ten skills was recorded with `uzumaki.sim.video.VideoRecorder` on these cases; it is not checked in.

## Limitations

- Simulated development results only, run with the rule selector, not a learned planner. No physical-robot claim.
- The person's hand is a mocap stand-in that moves on a fixed path; it is not a model of a person.
- Weight is felt from the grip after lifting, not from a force sensor model.
- The drawer and button are simple joints; friction and spring values were set so the physics behaves, not measured from real furniture.
