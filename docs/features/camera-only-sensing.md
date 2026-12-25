# Camera-only find and grip (TidyBot)

Status: implemented for TidyBot in `uzumaki.sim` (`--sensing camera`), tested by `tests/test_perception.py` and `tests/test_camera_mode.py` (part of `make sim`; the CI simulator job renders with `MUJOCO_GL=osmesa`).

Until now the simulator handed the robot the box's position (the true pose plus a fixed 2 mm offset), its size (as the target height the rule planner used for the grasp), and judged the grip from one joint threshold, closing on a timer. In camera mode the simulator gives the robot no object information at all: the robot finds the box with its own stereo cameras, measures it, and grips by touch.

## How each step works, and what does it

| Step | How | What does it |
|---|---|---|
| See | Each stereo camera's two infrared images are rendered from the scene: ambient light (so object colour and lighting matter), a projected dot pattern with projector shadows and 1/d² fall-off, and sensor noise. | The simulated sensor (`uzumaki.sim.sensing.StereoSensor`), the only part that touches the true scene. |
| Depth | Matching the left and right images. Fails where a real one does: shadows, edges, too close, worse with distance (about 1.2 cm noise at 1 m from the head, about 1 mm from the wrist). | OpenCV semi-global block matching (`uzumaki.perception.stereo`). No learned model. |
| 3D points | Depth to points with the camera pose from the robot's own kinematics (joint readings, base pose). The robot's own body is removed by rendering its model at its joint readings (a self filter). | Geometry (`uzumaki.perception.geometry`, `uzumaki.sim.sensing.CameraEye`). |
| Position, width, height | Find flat horizontal surfaces as dense layers of point heights (a surface must be large, so a box top is not one; the floor is skipped), make a height map over each, group raised cells into objects, fit a rotated rectangle to the top of each. Nothing about colour, size or where the tables are. | Geometry (`uzumaki.perception.objects`), swappable through the `ObjectFinder` interface. No learned model. |
| Closer look | Before the grip, the arm moves the wrist camera over the head camera's estimate and measures again; the grasp is planned again from that. The grasp height is half the measured height. | Arm inverse kinematics, then the same perception. |
| Open | To the measured width plus 2 cm, using the gripper's own calibration of command to finger width (measured once by closing the empty gripper). | `GripperCalibration` |
| Close | The close command ramps until the finger joint stalls while the command keeps going (it touched something), then squeezes. No timer decides. | Finger encoder, stall detection. |
| Check | Fully closed is a miss; much narrower than measured is an edge grip; closing further during the lift is a slip; after the lift the head camera looks again and an object still at the spot, as tall as before, was left behind. | Rules on finger width and a second look. |
| Decide | Which tool next (go to, pick, place). | The rule planner, standing in for Gemma or Mushin. |

## What the simulator still gives the robot

- Its base pose, and with it where its cameras are in the room. Next: visual odometry or SLAM from the head camera, with wheel readings between looks.
- The table layout: the work station `go_to` drives to, "within reach", and the arm's collision checks use the known tables. The finder already finds the tables as surfaces; next is to use those instead.
- The target position, as numbers (the instruction). Next: find the target mark with the cameras.
- The floor height (the robot stands on it).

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

`python -m uzumaki.sim.camera_compare --looks 2`: all 28 cases, rule planner, each run given, camera in the plain room and camera in two seeded random rooms. Errors are against the true state (scoring only). "Completed" excludes the fault cases whose expected outcome is not completion.

| sensing | room | cases met | completed | median final error | head error (median / worst) | wrist error (median / worst) | width error (median / worst) |
|---|---|---|---|---|---|---|---|
| given | default | 28/28 | 24 | 0.9 mm | - / - | - / - | - / - |
| camera | default | 28/28 | 24 | 1.0 mm | 4.6 mm / 13.1 mm | 2.5 mm / 4.4 mm | 1.7 mm / 2.9 mm |
| camera | varied | 56/56 | 48 | 1.2 mm | 4.4 mm / 11.4 mm | 2.4 mm / 4.6 mm | 1.7 mm / 4.9 mm |

- Every case met its frozen expectations in camera mode, in the plain room and in all 56 varied rooms, including the injected missed grip (felt by the fingers closing fully, then retried) and the stopped-short drive.
- The head camera finds the box from the start pose about 1 m away to within 4.6 mm (median); the wrist camera then measures it to within 2.5 mm, and its width to within 1.7 mm. The fingers stop at the box's width (the 2F-85's pads compress it by 2 to 4 mm).
- About 5 s of CPU per camera case (rendering and matching two stereo pairs per look), against about 1 s given.

## Other robots

Nothing in the perception or the grip is TidyBot-specific. A robot describes its cameras as `StereoMount`s (body, position, direction, resolution, field of view, baseline, range, role `scene` or `wrist`); the gripper is calibrated from its rig's actuator, finger joint and pad bodies. A fixed arm such as the SO-101 would mount its scene camera on the room (`body="world"`). Mixing `CameraSensing` into another `SimWorld` subclass gives it the same hooks.

## Limitations

- Simulated cameras only; the dot pattern, noise and lighting model are simple. No physical-camera claim.
- Only boxes so far, and one object at a time: the estimate follows the largest object and then the one nearest to the last estimate. Telling objects apart by name (an apple from a mango) is the next step: crop the colour image around each 3D cluster and ask a vision model.
- From the head camera, small boxes far away are near the depth noise: a 3 cm box at 1 m stands only about 2.5 noise deviations above the table.
