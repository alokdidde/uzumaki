# Camera-only find and grip (TidyBot)

Status: implemented for TidyBot in `uzumaki.sim` (`--sensing camera`), tested by `tests/test_perception.py` and `tests/test_camera_mode.py` (part of `make sim`; the CI simulator job renders with `MUJOCO_GL=osmesa`).

Until now the simulator handed the robot the box's position (the true pose plus a fixed 2 mm offset), its size (as the target height the rule planner used for the grasp), and judged the grip from one joint threshold, closing on a timer. In camera mode the simulator gives the robot no object information at all: the robot finds the box with its own stereo cameras, measures it, and grips by touch.

## Where the cameras are

Both cameras are part of the robot and move with it; the robot reads nothing else (the camera that films the videos is for people only).

- **Head camera**: a stereo depth camera of the D435 class (two infrared cameras 5 cm apart and a dot projector), 1.45 m above the base, looking forward and 48° down. It sits on a 30 mm aluminium post bolted to the rear of the base's top plate, which could be built on a real TidyBot++. The post, its bracket and the camera body are in the robot's model: drawn, solid, and planned around by the arm.
- **Wrist camera**: the Kinova Gen3's own vision module on the arm's last link, which looks past the gripper.

## How each step works, and what does it

| Step | How | What does it |
|---|---|---|
| See | Each stereo camera's two infrared images are rendered from the scene: ambient light (so object colour and lighting matter), a projected dot pattern with projector shadows and 1/d² fall-off, and sensor noise. | The simulated sensor (`uzumaki.sim.sensing.StereoSensor`), the only part that touches the true scene. |
| Depth | Matching the left and right images. Fails where a real one does: shadows, edges, too close, worse with distance (about 1.2 cm noise at 1 m from the head, about 1 mm from the wrist). | OpenCV semi-global block matching (`uzumaki.perception.stereo`). No learned model. |
| 3D points | Depth to points with the camera pose from the robot's own kinematics (joint readings, base pose). The robot's own body is removed by rendering its model at its joint readings (a self filter). | Geometry (`uzumaki.perception.geometry`, `uzumaki.sim.sensing.CameraEye`). |
| Position, width, height | Find flat horizontal surfaces as dense layers of point heights (a surface must be large, so a box top is not one; the floor is skipped), make a height map over each, group raised cells into objects, fit a rotated rectangle to the top of each. Nothing about colour, size or where the tables are. | Geometry (`uzumaki.perception.objects`), swappable through the `ObjectFinder` interface. No learned model. |
| Tables | The same surfaces, outlined from above and measured as rotated rectangles from the trimmed extents of their points (about 2 cm too wide, well under 1 cm off-centre). The robot keeps a map of them: the station `go_to` drives to (out from the nearest free edge, checked for a clear straight drive), "within reach", and the arm's collision checks (placeholder obstacles sized to the found tables, top down to the floor) all use this map. The room's true table layout is never read on the robot side, which a test checks. | Geometry, plus the robot's own map (`CameraSensing.tables`). |
| Target | A flat patch on a table whose colour differs from the table around it (by chromaticity, so shadows do not count), square-ish, away from the table's edge and from objects. It is then measured again in the colour image, cast onto the table's plane (about 1 mm per pixel from the head camera, far finer than the depth). Only if no mark has been seen does the robot fall back on the instruction's numbers, and reports say so. | Geometry on the colour image (`find_marks`, `refine_marks`). No learned model. |
| Where the base is | The robot keeps its own believed base pose. Its map's frame is fixed where it switched on (it calls that pose the start pose); after that only its wheels and cameras move the belief. Each drive is carried out by the wheels relative to where the base truly is, with slip the encoders do not see (2 % of the distance, 1 cm sideways and 1.5° of heading per metre, 1° per radian turned, seeded per case), so odometry alone drifts by 1 to 4 cm per drive. On each head look the robot lines up the table tops and floor it sees with its own top-down map of them (correlative scan matching near the table edges, where top meets floor; floor seen under a table is left out), and weighs the result against the odometry per axis by their uncertainties (a Kalman update; the match's uncertainty is the spread of equally good poses, so an edge it cannot see adds nothing). Measurements in that look move with the correction, then the look is added to the map. The self filter and the arm's planning use the believed pose too, so their errors are real. | Scan matching (`uzumaki.perception.localize`), odometry, the robot's own map. |
| Calibration errors | Each camera truly sits a little off where the robot's model has it (head: about 5 mm and 0.5° per axis, as if bolted on uncalibrated; wrist: about 1 mm and 0.2°, what a hand-eye calibration leaves), and each arm joint encoder reads about 0.1° off; all seeded per case and unknown to the robot. The head camera levels itself from the floor it sees (a plane fit gives its tilt and height error; its turn about the vertical cannot be seen this way and is left to the localization). The wrist camera covers the rest: the same arm both looks and grips, so its errors largely cancel. Grip and place heights are taken from the table the wrist camera sees, not from z = 0. | Floor plane fit (`level_from_floor`), the wrist camera. |
| Place look | Holding the object, the arm moves slowly (so it does not swing in the fingers, on a path checked against the tables) until the wrist camera is over the mark, finds the mark again in the colour image (growing from its colour at the expected spot, leaving out the robot and whatever stands off the table plane), and plans the descent onto it. | Colour image geometry, the wrist camera. |
| Closer look | Before the grip, the arm moves the wrist camera over the head camera's estimate and measures again; the grasp is planned again from that. The grasp height is half the measured height. | Arm inverse kinematics, then the same perception. |
| Open | To the measured width plus 2 cm, using the gripper's own calibration of command to finger width (measured once by closing the empty gripper). | `GripperCalibration` |
| Close | The close command ramps until the finger joint stalls while the command keeps going (it touched something), then squeezes. No timer decides. | Finger encoder, stall detection. |
| Check | Fully closed is a miss; much narrower than measured is an edge grip; closing further during the lift is a slip; after the lift the head camera looks again and an object still at the spot, as tall as before, was left behind. | Rules on finger width and a second look. |
| Decide | Which tool next (go to, pick, place). | The rule planner, standing in for Gemma or Mushin. |

## What the simulator still gives the robot

- The target position, only as a fallback when no mark on a table has been seen (none of the 28 cases needs it except where the mark is hidden on purpose).
- The floor height (the robot stands on it).
- The start pose, which only names the map's frame: the robot has no other reference to say where "home" is.

## Honest scoring

The true state is read only by the evaluator. `CameraSensing.robot_side()` wraps all robot-side code: inside it any read of the true box state raises `PrivilegedRead` and the case's object geometry is hidden (the target stays: it is the instruction). The perception package imports neither MuJoCo nor `uzumaki.sim`, which a test checks.

One scoring change in camera mode: a square box turned a quarter turn looks the same to any camera, so its final yaw is scored modulo 90°. Given sensing is told the true yaw and is scored as before.

## Reproduce

```
make sim-assets          # or: python -m uzumaki.sim.assets fetch tidybot
pip install -r requirements-sim.txt   # adds opencv-python-headless
MUJOCO_GL=osmesa python -m uzumaki.sim --robot tidybot --sensing camera --out build/camera
MUJOCO_GL=osmesa python -m uzumaki.sim.camera_compare --looks 2      # given vs camera, varied rooms
MUJOCO_GL=osmesa python -m uzumaki.sim.camera_video --case nominal   # the explained video
```

`camera_compare` runs every case given, camera in the plain room, and camera in seeded random rooms (any box colour, a quarter of them close to the table's colour; dim to bright light from varied directions; `tidybot.appearance_for`), and scores every measurement against the truth. Each camera case takes about 5 s of CPU.

## Results on this branch

`python -m uzumaki.sim.camera_compare --looks 2`: all 28 cases, rule planner, each run given, camera in the plain room and camera in two seeded random rooms. Errors are against the true state (scoring only). "Completed" excludes the fault cases whose expected outcome is not completion. In camera mode the tables, the target and the robot's own position come from its cameras and wheels; the wheels slip, and the cameras' mountings and the arm's joint encoders carry seeded calibration errors the robot does not know. Camera errors are in the room's frame, so they include the robot's error about where it is.

| sensing | room | cases met | completed | median final error | head error (median / worst) | wrist error (median / worst) | width error (median / worst) | target mark error (median / worst) | tables (worst centre error) | base error after drives, wheels only (worst) | base error after camera corrections (median / worst) |
|---|---|---|---|---|---|---|---|---|---|---|---|
| given | default | 28/28 | 24 | 0.9 mm | - / - | - / - | - / - | - / - | - | - | - / - |
| camera | default | 28/28 | 24 | 2.6 mm | 11.3 mm / 25.6 mm | 6.7 mm / 17.4 mm | 1.7 mm / 2.7 mm | 16.2 mm / 34.5 mm | 33.9 mm | 57.2 mm | 12.3 mm / 27.8 mm |
| camera | varied | 54/56 | 46 | 2.3 mm | 11.8 mm / 25.3 mm | 8.7 mm / 18.6 mm | 1.5 mm / 6.3 mm | 15.9 mm / 29.2 mm | 33.0 mm | 54.6 mm | 9.5 mm / 51.7 mm |

- 28 of 28 in the plain room and 54 of 56 in varied rooms, with the wheels slipping up to 5 cm per drive and the calibration errors on. The misses (room look-1): `tidybot-dev-010` ran out of attempts and `tidybot-dev-021` knocked the box against a table side.
- The head camera's estimates are now about 1 to 3 cm off (its mounting error), and the tables a few centimetres; the wrist camera's closer looks bring the grip and the placement back: the box lands a median 2.6 mm from the target.
- After the camera corrections the robot knows where it is to about 1 cm (median), against up to 5 cm from the wheels alone. The robot measures the mark again from where it stands, so most of its own error cancels.
- `unreachable-goal` hides its mark on purpose (between the tables); only there does the robot use the instruction's numbers, and reports say so.
- About 6 s of CPU per camera case, against about 1 s given.

Earlier steps on this branch: with the robot's position given and the tables and target from the cameras, 28/28 and 55/56 with a median final error of 2.7 mm; with tables and target given too, 28/28 and 56/56 with 1.0 mm.

## Time runs while the planner thinks

A planner on a robot takes time to decide (a small language model on an Orin Nano takes about one to a few seconds), and the world does not wait. `uzumaki.sim.thinking` runs the physics for as long as each decision takes: a set time per decision, or the wall time it really took. It can also have a person slide the box 6 cm across its table, starting 0.3 s into the decision that chooses the pick.

The world only accepts an action based on an observation less than 0.2 s old. Before this change, every run failed once decisions took longer than that, because every action was refused. Now, when an action is refused as too old, the harness looks again:

- If the scene is the same (poses within 1.5 cm and 15°), it carries out the same decision on the fresh observation.
- If the scene changed, it decides again within the attempt, up to twice, and these re-decisions do not count against the attempt's decisions.

Replays stay exact, because only recorded tool results drive this.

`python -m uzumaki.sim.thinking --case nominal --case tidybot-dev-012 --case tidybot-dev-020`: 47 of 48 runs, with thinking times of 0, 0.5, 2 and 5 s, with and without the slide, sensing given and camera-only.

- **Camera-only:** all 24 runs complete. When the box is slid, the wrist camera's look before the grip finds it in its new place.
- **Sensing given:** all runs complete except `nominal` with no thinking time and the slide. There the box moves while the arm is already reaching for it, and with no camera to look again, the hand hits it.
- Thinking time adds about 2.5 s per second of thinking per run (four decisions, plus each fresh look).

## Other robots

Nothing in the perception or the grip is TidyBot-specific. A robot describes its cameras as `StereoMount`s (body, position, direction, resolution, field of view, baseline, range, role `scene` or `wrist`); the gripper is calibrated from its rig's actuator, finger joint and pad bodies. A fixed arm such as the SO-101 would mount its scene camera on the room (`body="world"`). Mixing `CameraSensing` into another `SimWorld` subclass gives it the same hooks.

## Limitations

- Simulated cameras only; the dot pattern, noise and lighting model are simple. No physical-camera claim.
- Only boxes so far, and one object at a time: the estimate follows the largest object and then the one nearest to the last estimate. Telling objects apart by name (an apple from a mango) is the next step: crop the colour image around each 3D cluster and ask a vision model.
- With the calibration errors on, the head camera's estimates in the room are off by up to 2 to 4 cm (its turn about the vertical cannot be levelled from the floor), so tables are mapped a few centimetres off and the head's target guess too. The grip and the place rely on the wrist camera, which corrects this; a target out of the wrist camera's reach would be placed by the head's guess.
- From the head camera, small boxes far away are near the depth noise: a 3 cm box at 1 m stands only about 2.5 noise deviations above the table.
