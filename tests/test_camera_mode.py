"""Camera-only sensing on TidyBot (``uzumaki.sim.camera_mode``): the robot finds and grips the box
with its own cameras and gripper.

Needs the simulator requirements, the pinned TidyBot assets and an offscreen OpenGL backend
(``MUJOCO_GL=osmesa`` or ``egl``); without them these tests skip, and with
``UZUMAKI_REQUIRE_SIM=1`` (``make sim``) a missing simulator fails instead.
"""

import math
import os

import pytest

from uzumaki.fixture_env import FixtureClock
from uzumaki.sim import SimUnavailable


def _problem() -> str | None:
    try:
        import cv2  # noqa: F401
        import mujoco
    except ImportError:
        return "simulator requirements are not installed (requirements-sim.txt)"
    from uzumaki.sim.assets import TIDYBOT_MODEL

    try:
        TIDYBOT_MODEL.verify()
    except SimUnavailable as error:
        return str(error)
    try:
        model = mujoco.MjModel.from_xml_string("<mujoco><worldbody/></mujoco>")
        mujoco.Renderer(model, 8, 8).close()
    except Exception as error:  # noqa: BLE001 - any GL failure means no offscreen rendering
        return f"no offscreen OpenGL (set MUJOCO_GL=osmesa or egl): {type(error).__name__}"
    return None


PROBLEM = _problem()


@pytest.fixture
def sim() -> None:
    if PROBLEM is None:
        return
    if os.environ.get("UZUMAKI_REQUIRE_SIM") == "1":
        pytest.fail(f"simulation requested but unavailable: {PROBLEM}")
    pytest.skip(PROBLEM)


def _world(case_id: str = "nominal"):  # type: ignore[no-untyped-def]
    from uzumaki.sim import tidybot
    from uzumaki.sim.assets import TIDYBOT_MODEL

    case = next(c for c in tidybot.load_tidybot_cases() if c.case_id == case_id)
    world = tidybot.new_tidybot_world(
        case, FixtureClock(), TIDYBOT_MODEL.verify(), sensing="camera"
    )
    world.goal_active = True
    return case, world


def test_robot_side_cannot_read_the_true_object(sim: None) -> None:
    from uzumaki.sim.camera_mode import PrivilegedRead

    case, world = _world()
    with world.robot_side():
        with pytest.raises(PrivilegedRead):
            world.box_xy()
        with pytest.raises(PrivilegedRead):
            world.box_pose()
        assert math.isnan(world.case.box_size_m)
        assert all(math.isnan(v) for v in world.case.initial_xy_m)
        assert world.case.target_xy_m == case.target_xy_m  # the instruction stays
    assert world.case.box_size_m == case.box_size_m


def test_observation_comes_from_the_head_camera(sim: None) -> None:
    case, world = _world()
    reply = world.observe({})
    estimate = reply["object_pose_estimate"]
    x, y = world.box_xy()  # scoring only
    assert math.hypot(estimate["x_m"] - x, estimate["y_m"] - y) < 0.03
    # The grasp height the rule planner uses is half the measured height, not the case's.
    assert abs(2 * reply["target_pose"]["z_m"] - case.box_size_m) < 0.015
    assert world.looks and world.looks[0].camera == "head"


def test_camera_only_case_completes_with_a_touch_checked_grip(
    sim: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from uzumaki.baseline import correctness_failures, run_case
    from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
    from uzumaki.fixture_env import FETCH_PROTOCOL, PROTOCOL_TOOLS
    from uzumaki.sim import tidybot
    from uzumaki.sim.assets import TIDYBOT_MODEL
    from uzumaki.sim.run import FETCH_SKILLS, load_snapshot
    from uzumaki.sim.tidybot import tidybot_environment

    case = next(c for c in tidybot.load_tidybot_cases() if c.case_id == "nominal")
    snapshot = load_snapshot(
        FETCH_SKILLS, {tool: PICK_PLACE_V1_TOOL_VERSION for tool in PROTOCOL_TOOLS[FETCH_PROTOCOL]}
    )
    worlds = []
    factory = tidybot_environment(TIDYBOT_MODEL.verify(), sensing="camera")

    # The robot plans against the tables its cameras found: the room's layout is never asked.
    def layout(*_args: object) -> None:
        raise AssertionError("robot-side code read the room's table layout")

    monkeypatch.setattr(tidybot, "station", layout)
    monkeypatch.setattr(tidybot, "table_under", layout)

    def build(case):  # type: ignore[no-untyped-def]
        env = factory(case)
        worlds.append(env.world)
        return env

    run = run_case(case, snapshot, build, protocol=FETCH_PROTOCOL)
    assert correctness_failures(case, run, model_calls=0) == [], (
        run.verdict,
        worlds[0].final_state(),
    )
    world = worlds[0]
    grip = world.grips[0]
    assert grip.wrist_estimate is not None
    assert abs(grip.measured_width_m - case.box_size_m) < 0.005
    assert grip.contact_width_m is not None  # stopped by touch, not by a timer
    assert abs(grip.squeezed_width_m - case.box_size_m) < 0.01
    assert grip.verdict.startswith("holding")
    # The target came from the mark the head camera saw, and the tables from its 3D points.
    assert world.target_source == "camera"
    assert (
        math.hypot(
            world.target_mark.x_m - case.target_xy_m[0], world.target_mark.y_m - case.target_xy_m[1]
        )
        < 0.03  # the head camera's mounting error; the wrist camera corrects it, see below
    )
    assert not {world._table, world._table_b} & world.kin.obstacles
    # The base pose came from the wheels (which slip) and the cameras, never from the physics:
    # the observation reports the belief, and the belief stays close to the truth.
    drives = [e for e in world.localization if e["event"].startswith("drive")]
    assert drives and world.localization[-1]["error_m"] < 0.025
    assert any(e["error_m"] > 0.0005 for e in drives)  # the wheels did slip
    found = sorted((t.x_m, t.y_m) for t in world.tables)
    for (x, y), (tx, ty) in zip(found, sorted(tidybot.TABLES.values()), strict=True):
        # The head camera's mounting error moves what it sees by a few centimetres at the far
        # edge of a table; the wrist camera's closer looks are what the grip and place use.
        assert math.hypot(x - tx, y - ty) < 0.04
    import numpy as np

    # The head camera is part of the robot: its body and mast ride on the base, and the arm
    # plans around them.
    for part in ("head_camera_body", "head_camera_mast"):
        assert world.model.geom(part).id in world.kin._colliding

    # The cameras sit a little off where the robot's model has them and the joint encoders
    # read a little off: the floor levels the head camera, and the wrist camera finds the mark
    # again before placing, so the box still lands on it.
    assert np.abs(world.joint_bias).max() > 0.0
    assert all(np.abs(sensor.mount_error[1]).max() > 0.0 for sensor in world.sensors.values())
    assert world.eye.levelling  # the head camera was levelled by the floor
    place_looks = [look for look in world.looks if look.notes.get("place_target")]
    assert place_looks
    box = world.final_state()["box_xy_m"]
    assert math.hypot(box[0] - case.target_xy_m[0], box[1] - case.target_xy_m[1]) < 0.01


def test_a_miss_is_felt_by_the_fingers(sim: None) -> None:
    _, world = _world("failed-grasp")  # the first pick closes at the hover height
    reply = world.observe({})
    estimate = reply["object_pose_estimate"]
    world.go_to(
        {"observation_id": reply["observation_id"], **{k: estimate[k] for k in ("x_m", "y_m")}}
    )
    reply = world.observe({})
    estimate = reply["object_pose_estimate"]
    result = world.pick(
        {
            "observation_id": reply["observation_id"],
            "x_m": estimate["x_m"],
            "y_m": estimate["y_m"],
            "yaw_deg": estimate["yaw_deg"],
            "grasp_height_m": reply["target_pose"]["z_m"],
        }
    )
    assert result["reason"] == "misgrasp"
    assert world.grips[-1].verdict.startswith("missed")
