"""Robot-side perception (``uzumaki.perception``) on synthetic points and images: no simulator.

Needs NumPy and OpenCV (requirements-sim.txt); without them these tests skip, and with
``UZUMAKI_REQUIRE_SIM=1`` (``make sim``) the missing stack fails instead.
"""

import ast
import math
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

try:
    import cv2  # noqa: F401
    import numpy as np

    PROBLEM = None
except ImportError:  # pragma: no cover - the offline check environment
    PROBLEM = "perception requirements are not installed (requirements-sim.txt)"


@pytest.fixture
def stack() -> None:
    if PROBLEM is None:
        return
    if os.environ.get("UZUMAKI_REQUIRE_SIM") == "1":
        pytest.fail(PROBLEM)
    pytest.skip(PROBLEM)


def test_perception_never_imports_a_simulator() -> None:
    # The robot side must not be able to reach simulator state: no mujoco, no uzumaki.sim.
    for path in (REPO / "src/uzumaki/perception").glob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom):
                names = [node.module or ""]
            for name in names:
                assert not name.startswith("mujoco"), path.name
                assert not name.startswith("uzumaki.sim"), path.name


def _scene(rng, box=(0.1, -0.05, 0.05, 0.04, 20.0), noise=0.001, floor=True):  # type: ignore[no-untyped-def]
    """Points of a 0.5 m table top at z = 0, the floor 0.45 m below and a box on the table."""
    x, y, size, height, yaw = box
    table = np.column_stack(
        [rng.uniform(-0.25, 0.25, 40000), rng.uniform(-0.25, 0.25, 40000), np.zeros(40000)]
    )
    local = rng.uniform(-size / 2, size / 2, (3000, 2))
    c, s = math.cos(math.radians(yaw)), math.sin(math.radians(yaw))
    top = np.column_stack(
        [x + c * local[:, 0] - s * local[:, 1], y + s * local[:, 0] + c * local[:, 1]]
    )
    top = np.column_stack([top, np.full(len(top), height)])
    inside = (np.abs(table[:, 0] - x) < size) & (np.abs(table[:, 1] - y) < size)
    parts = [table[~inside], top]
    if floor:
        parts.append(
            np.column_stack(
                [rng.uniform(-1, 1, 60000), rng.uniform(-1, 1, 60000), np.full(60000, -0.45)]
            )
        )
    points = np.vstack(parts)
    return points + rng.normal(0.0, noise, points.shape)


def test_finds_a_box_on_a_table_from_points_alone(stack: None) -> None:
    from uzumaki.perception import find_objects

    rng = np.random.default_rng(1)
    found = find_objects(_scene(rng), floor_z_m=-0.45)
    assert len(found) == 1
    box = found[0]
    assert math.hypot(box.x_m - 0.1, box.y_m + 0.05) < 0.003
    assert abs(box.width_m - 0.05) < 0.004
    assert abs(box.height_m - 0.04) < 0.003
    assert abs(box.yaw_deg - 20.0) < 3.0


def test_any_colour_and_size_no_object_model(stack: None) -> None:
    # Nothing about the object is known in advance: a different size and turn is found as well.
    from uzumaki.perception import find_objects

    rng = np.random.default_rng(2)
    box = find_objects(_scene(rng, box=(-0.1, 0.1, 0.03, 0.06, -35.0)), floor_z_m=-0.45)[0]
    assert abs(box.width_m - 0.03) < 0.004
    assert abs(box.height_m - 0.06) < 0.003
    assert abs(box.yaw_deg + 35.0) < 3.0


def test_nothing_on_an_empty_table_even_with_noise(stack: None) -> None:
    from uzumaki.perception import find_objects

    rng = np.random.default_rng(3)
    points = _scene(rng, noise=0.006)
    keep = np.hypot(points[:, 0] - 0.1, points[:, 1] + 0.05) > 0.06
    assert find_objects(points[keep], floor_z_m=-0.45) == []


def test_the_top_of_an_object_is_not_a_surface(stack: None) -> None:
    # A close look from above sees mostly the box: its top must not count as a table.
    from uzumaki.perception import find_objects

    rng = np.random.default_rng(4)
    points = _scene(rng, floor=False)
    near = np.hypot(points[:, 0] - 0.1, points[:, 1] + 0.05) < 0.12
    found = find_objects(points[near])
    assert len(found) == 1 and abs(found[0].height_m - 0.04) < 0.003


def test_depth_comes_from_matching_the_pair(stack: None) -> None:
    from uzumaki.perception import Intrinsics, StereoMount, depth_from_pair

    mount = StereoMount(
        "test", "world", (0, 0, 0), (1, 0, 0, 0), Intrinsics(320, 240, 60.0), 0.05, 0.3, 3.0
    )
    rng = np.random.default_rng(5)
    texture = (rng.random((240, 400)) * 255).astype(np.uint8)
    texture = cv2.GaussianBlur(texture, (0, 0), 1.0)
    disparity = 12
    left = texture[:, :320]
    right = texture[:, disparity : disparity + 320]
    depth = depth_from_pair(left, right, mount)
    expected = mount.intrinsics.focal_px * mount.baseline_m / disparity
    valid = np.isfinite(depth)
    assert valid.mean() > 0.6
    assert abs(float(np.median(depth[valid])) - expected) < 0.01 * expected


def test_table_sides_are_measured_not_padded(stack: None) -> None:
    from uzumaki.perception.objects import find_scene

    rng = np.random.default_rng(3)
    scene = find_scene(_scene(rng, noise=0.002), floor_z_m=-0.45)
    (table,) = scene.surfaces
    assert abs(table.width_m - 0.5) < 0.01 and abs(table.length_m - 0.5) < 0.01


def test_a_mark_is_measured_again_in_the_colour_image(stack: None) -> None:
    import cv2

    from uzumaki.perception.geometry import CameraPose, Intrinsics, project
    from uzumaki.perception.objects import Detection, plane_points, refine_marks

    intrinsics = Intrinsics(640, 480, 60.0)
    pose = CameraPose(np.array([0.0, 0.0, 1.0]), np.eye(3))  # straight down from 1 m
    # Rays cast onto the plane land where the projection put them.
    spots = np.array([[0.05, -0.1, 0.0], [-0.2, 0.15, 0.0]])
    cols, rows, _ = project(spots, intrinsics, pose)
    back = plane_points(np.column_stack([rows, cols]), 0.0, intrinsics, pose)
    assert np.allclose(back, spots, atol=1e-6)
    # A 4 cm mark turned 20 degrees on a grey table; the depth-based fit had it at 0 degrees,
    # 1 cm off and too long.
    image = np.full((480, 640, 3), 120, np.uint8)
    yaw = math.radians(20.0)
    corners = np.array(
        [
            [
                0.1 + 0.02 * (u * math.cos(yaw) - v * math.sin(yaw)),
                0.05 + 0.02 * (u * math.sin(yaw) + v * math.cos(yaw)),
                0.0,
            ]
            for u, v in ((-1, -1), (1, -1), (1, 1), (-1, 1))
        ]
    )
    cols, rows, _ = project(corners, intrinsics, pose)
    cv2.fillPoly(image, [np.column_stack([cols, rows]).round().astype(np.int32)], (40, 80, 220))
    coarse = Detection(0.11, 0.05, 0.0, 0.04, 0.055, 0.0, 0.0, 0.0, 200, 0.0)
    (mark,) = refine_marks([coarse], image, intrinsics, pose)
    assert math.hypot(mark.x_m - 0.1, mark.y_m - 0.05) < 0.002
    assert abs(mark.yaw_deg - 20.0) < 2.0
    assert abs(mark.width_m - 0.04) < 0.003 and abs(mark.length_m - 0.04) < 0.003


def test_a_look_is_lined_up_with_the_map_of_table_tops_and_floor(stack: None) -> None:
    from uzumaki.perception.localize import LevelMap, classify
    from uzumaki.perception.objects import Surface

    rng = np.random.default_rng(5)
    table = Surface(0.0, 0.001, 0.0, 0.0, 0.0, 0.5, 0.5, 0.25)

    def room(count: int) -> np.ndarray:
        """A 0.5 m table top at z 0 and the floor around it at -0.45, seen from the -y side."""
        xy = rng.uniform([-0.6, -0.6], [0.6, 0.4], (count, 2))
        on = (np.abs(xy[:, 0]) <= 0.25) & (np.abs(xy[:, 1]) <= 0.25)
        z = np.where(on, 0.0, -0.45) + rng.normal(0.0, 0.002, count)
        return np.column_stack([xy, z])

    levels, floor_z = [0.0], -0.45
    level_map = LevelMap()
    level_map.add(*classify(room(60000), levels, floor_z, [table]))
    # The robot, at (0, -0.55), believes it is 2 cm left and 1 degree turned from where it is:
    # what it sees lands shifted and turned the other way.
    pivot = np.array([0.0, -0.55])
    angle = math.radians(-1.0)
    rotation = np.array([[math.cos(angle), -math.sin(angle)], [math.sin(angle), math.cos(angle)]])
    seen = room(40000)
    seen[:, :2] = (seen[:, :2] - pivot) @ rotation.T + pivot + (-0.02, 0.0)
    found = level_map.match(*classify(seen, levels, floor_z), (float(pivot[0]), float(pivot[1])))
    assert found is not None
    assert abs(found.yaw_deg - 1.0) < 0.3
    # The table's corner seen at (0.25, -0.25) is back where the map has it.
    corner = np.array([0.25, -0.25])
    turned = (corner - pivot) @ rotation.T + pivot + (-0.02, 0.0)
    back = (
        (turned - pivot)
        @ np.array(
            [
                [math.cos(math.radians(found.yaw_deg)), math.sin(math.radians(found.yaw_deg))],
                [-math.sin(math.radians(found.yaw_deg)), math.cos(math.radians(found.yaw_deg))],
            ]
        )
        + pivot
        + (found.x_m, found.y_m)
    )
    assert np.linalg.norm(back - corner) < 0.006


def test_a_tilted_camera_is_levelled_by_the_floor(stack: None) -> None:
    import numpy as np

    from uzumaki.perception.geometry import level_from_floor

    rng = np.random.default_rng(3)
    floor = np.column_stack(
        [rng.uniform(0.5, 2.0, 6000), rng.uniform(-1.0, 1.0, 6000), np.zeros(6000)]
    )
    camera = np.array([0.0, 0.0, 1.45])
    # The camera is truly tilted 0.6 degrees and 4 mm lower than its model says: what it sees
    # lands tilted and shifted.
    angle = math.radians(0.6)
    tilt = np.array(
        [[math.cos(angle), 0, math.sin(angle)], [0, 1, 0], [-math.sin(angle), 0, math.cos(angle)]]
    )
    seen = (floor - camera) @ tilt.T + camera + np.array([0.0, 0.0, 0.004])
    seen[:, 2] += rng.normal(0.0, 0.002, len(seen))
    found = level_from_floor(seen, 0.0, camera)
    assert found is not None
    rotation, lift = found
    levelled = (seen - camera) @ rotation.T + camera + np.array([0.0, 0.0, lift])
    assert abs(float(np.median(levelled[:, 2]))) < 0.001
    slope = np.polyfit(levelled[:, 0], levelled[:, 2], 1)[0]
    assert abs(math.degrees(math.atan(slope))) < 0.05
