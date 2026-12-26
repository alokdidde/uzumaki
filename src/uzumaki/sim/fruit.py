"""Fruit on the TidyBot table, fetched by name with the robot's own cameras.

The room is the TidyBot room of ``uzumaki.sim.tidybot`` (two tables, the robot at its start pose)
with several real scanned fruits on table ``a`` instead of one box. The fruits are YCB objects
(Calli et al., *The YCB object and model set*, CC BY 4.0), fetched once from the YCB benchmark
bucket, SHA-256 verified and cached under ``~/.cache/uzumaki/ycb`` (never committed).

Which fruit is wanted is only a word. The robot side (``FruitWorld``) gets the word and its
cameras' images; a text-prompted segmentation model (``uzumaki.perception.grounding``) marks the
pixels of each fruit it recognises and the depth camera measures them. The simulator's knowledge
of which body is which fruit is used only by the evaluator: the wanted fruit's body is named
``box`` so the unchanged ``fetch-v1`` evaluator scores it, and the robot side cannot read it
(``CameraSensing.robot_side``).

Still given by the simulator, as in camera mode: the robot's base pose and the floor height.
The tables and the target mark the robot finds with its cameras (``CameraSensing``).
"""

from __future__ import annotations

import dataclasses
import hashlib
import io
import math
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from uzumaki.fetch_env import TABLES
from uzumaki.fixture_env import (
    FETCH_PROTOCOL,
    SETTLE_WINDOW_MS,
    TABLE_BOUND_M,
    WALL_MS,
    XY_TOLERANCE_M,
    FixtureCase,
    FixtureClock,
)
from uzumaki.perception.geometry import project
from uzumaki.perception.grounding import (
    ChatNamer,
    Grounder,
    NamedDetection,
    Region,
    box_mask,
    locate,
    pixel_box,
    point_image,
    surfaces,
)
from uzumaki.perception.objects import Detection, ObjectFinder
from uzumaki.perception.relations import choose
from uzumaki.perception.stereo import StereoMount
from uzumaki.sim import arm
from uzumaki.sim.scene import TIMESTEP_S, _mount, _yaw_quat
from uzumaki.sim.sensing import CameraEye, Look, StereoFrame, add_stereo_cameras
from uzumaki.sim.tidybot import (
    CAMERAS,
    FLOOR_Z_M,
    GRIPPER_LINKS,
    MAPPED_SURFACES,
    RIG,
    TABLE_HEIGHT_M,
    TidybotCameraWorld,
    load_tidybot_cases,
)
from uzumaki.sim.world import FrameHook

YCB_URL = "https://ycb-benchmarks.s3.amazonaws.com/data/google/{key}_google_16k.tgz"


@dataclass(frozen=True)
class FruitAsset:
    key: str
    sha256: str


#: Scanned fruits (YCB ``google_16k`` meshes with texture).
FRUITS: dict[str, FruitAsset] = {
    "banana": FruitAsset(
        "011_banana", "bad03e98066dec02ea1536ff2fa58f068efa97e9dbc89fceb4418f1ec633c881"
    ),
    "apple": FruitAsset(
        "013_apple", "46249b76379bae26a6f78861b5568ceed25cf1e397530a313430b1d94d57320c"
    ),
    "lemon": FruitAsset(
        "014_lemon", "5b18a5c7b097893cbd1a5c12ef8ee03aa0b62d300a9610377f1b131575da5a45"
    ),
    "peach": FruitAsset(
        "015_peach", "f0079b7f6ca8b8413cf38e6859a059453c2d12c76e5089c0c2dff6c68f9718bd"
    ),
    "pear": FruitAsset(
        "016_pear", "9847a4a7f21b821538ffb4881edc0569d546bbf8360b1583f04c1f1c617639c6"
    ),
    "orange": FruitAsset(
        "017_orange", "74d70a3d338d03f9c6afd4a8e1d3f8ec7a6f0e52fd0771c33c497e05920b4631"
    ),
    "plum": FruitAsset(
        "018_plum", "f9cf1e4c6b7a1106d1635d8ec9fd6e21fe453e6e71ea7f4ef5b794ab0cb93d34"
    ),
}

#: Words the robot's eyes are prompted with besides the wanted one: a fixed kitchen vocabulary,
#: not a list of what is in this scene (a word for something absent finds nothing).
VOCABULARY = (
    "apple",
    "orange",
    "lemon",
    "peach",
    "pear",
    "plum",
    "banana",
    "mango",
    "cup",
    "bowl",
    "box",
)

#: Fruit density (kg/m^3): a little lighter than water.
FRUIT_DENSITY = 850.0
#: Sliding, torsional and rolling friction: real fruit does not roll away on a table (its skin
#: and slightly flat underside stop it); a convex hull of a round scan would.
FRUIT_FRICTION = (1.0, 0.02, 0.05)
#: Each fruit is dropped from this high (m) above the table and settles before a case starts.
DROP_M = 0.003
SETTLE_S = 1.5


def cache_dir() -> Path:
    return Path.home() / ".cache" / "uzumaki" / "ycb"


def fetch_fruits(names: list[str] | tuple[str, ...], root: Path | None = None) -> Path:
    """Download (once) and verify the meshes and textures of ``names``; returns the cache."""
    root = root or cache_dir()
    for name in names:
        asset = FRUITS[name]
        folder = root / asset.key
        if (folder / "textured.obj").exists() and (folder / "texture_map.png").exists():
            continue
        with urllib.request.urlopen(YCB_URL.format(key=asset.key), timeout=120) as response:
            blob = response.read()
        digest = hashlib.sha256(blob).hexdigest()
        if digest != asset.sha256:
            raise RuntimeError(f"{asset.key}: SHA-256 {digest} does not match {asset.sha256}")
        folder.mkdir(parents=True, exist_ok=True)
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as archive:
            for member in archive.getmembers():
                base = Path(member.name).name
                if base in ("textured.obj", "texture_map.png") and member.isfile():
                    source = archive.extractfile(member)
                    assert source is not None
                    (folder / base).write_bytes(source.read())
    return root


@dataclass(frozen=True)
class FruitScene:
    """Fruits on table ``a`` (name, x, y, yaw degrees), the wanted one, and where it goes."""

    scene_id: str
    fruits: tuple[tuple[str, float, float, float], ...]
    wanted: str
    target_xy_m: tuple[float, float] = (0.75, -0.08)

    def position(self, name: str) -> tuple[float, float, float]:
        for fruit, x, y, yaw in self.fruits:
            if fruit == name:
                return x, y, yaw
        raise KeyError(name)


#: Layouts on table ``a`` within the arm's reach from its station (0.05 to 0.37 m in from the
#: -y edge). ``apart``: a hand's width between fruits. ``touching``: two rows, about 2 mm
#: between neighbours.
LAYOUTS: dict[str, tuple[tuple[str, float, float, float], ...]] = {
    "apart": (
        ("apple", -0.13, -0.08, 0.0),
        ("orange", 0.0, -0.10, 30.0),
        ("lemon", 0.13, -0.07, 70.0),
        ("peach", -0.05, 0.04, 10.0),
        ("plum", 0.09, 0.05, 0.0),
    ),
    "touching": (
        ("apple", -0.08, -0.08, 0.0),
        ("orange", 0.0, -0.08, 30.0),
        ("lemon", 0.066, -0.08, 70.0),
        ("peach", -0.04, -0.018, 10.0),
        ("plum", 0.035, -0.018, 0.0),
    ),
}


#: How far (m) each fruit of an ``apart`` layout and the whole of any layout may move in a new
#: layout (``new_layout``).
NEW_LAYOUT_JITTER_M = 0.015
NEW_LAYOUT_SHIFT_M = 0.03


def new_layout(kind: str, seed: str) -> tuple[tuple[str, float, float, float], ...]:
    """A layout of ``kind`` not used while tuning: the fruits swapped around and turned, each
    moved a little when apart (touching fruits keep touching), and the whole group shifted."""
    rng = np.random.default_rng(
        int.from_bytes(hashlib.sha256(f"new:{kind}:{seed}".encode()).digest()[:8], "little")
    )
    base = LAYOUTS[kind]
    names = [f[0] for f in base]
    order = rng.permutation(len(names))
    shift = rng.uniform(-NEW_LAYOUT_SHIFT_M, NEW_LAYOUT_SHIFT_M, 2)
    jitter = NEW_LAYOUT_JITTER_M if kind == "apart" else 0.0
    return tuple(
        (
            names[int(i)],
            round(float(x + shift[0] + rng.uniform(-jitter, jitter)), 4),
            round(float(y + shift[1] + rng.uniform(-jitter, jitter)), 4),
            round(float(rng.uniform(0, 360)), 1),
        )
        for i, (_, x, y, _) in zip(order, base, strict=True)
    )


def scene_for(layout: str, wanted: str) -> FruitScene:
    return FruitScene(f"{layout}-{wanted}", LAYOUTS[layout], wanted)


def _fruit_body(name: str, wanted: str) -> str:
    return "box" if name == wanted else f"fruit_{name}"


def _room(
    scene: FruitScene,
    assets: Path,
    fruit_dir: Path,
    cameras: tuple[StereoMount, ...],
    lift: dict[str, float],
    centres: dict[str, Any],
    rest: dict[str, Any] | None = None,
) -> Any:
    """The TidyBot room (as ``tidybot.build_model`` builds it) with the fruits for the box."""
    spec = mujoco.MjSpec.from_file(str(assets / RIG.assets.entry))
    spec.option.timestep = TIMESTEP_S
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 960
    spec.visual.headlight.ambient = [0.3] * 3
    spec.visual.headlight.diffuse = [0.55, 0.55, 0.55]
    for key in list(spec.keys):
        spec.delete(key)
    _mount(spec, RIG)
    for side in ("left", "right"):
        links = ["base", *(f"{side}_{link}" for link in GRIPPER_LINKS)]
        for i, first in enumerate(links):
            for second in links[i + 1 :]:
                exclude = spec.add_exclude()
                exclude.bodyname1 = first
                exclude.bodyname2 = second
    world = spec.worldbody
    floor = world.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [3.0, 3.0, 0.05]
    floor.pos = [0.4, 0.0, FLOOR_Z_M]
    floor.rgba = [0.18, 0.2, 0.24, 1.0]
    for name, (cx, cy) in TABLES.items():
        table = world.add_geom()
        table.name = "table" if name == "a" else f"table_{name}"
        table.type = mujoco.mjtGeom.mjGEOM_BOX
        table.size = [TABLE_BOUND_M, TABLE_BOUND_M, TABLE_HEIGHT_M / 2]
        table.pos = [cx, cy, -TABLE_HEIGHT_M / 2]
        table.group = 3
        table.rgba = [0.62, 0.52, 0.42, 0.0]
        top = world.add_geom()
        top.type = mujoco.mjtGeom.mjGEOM_BOX
        top.size = [TABLE_BOUND_M, TABLE_BOUND_M, 0.015]
        top.pos = [cx, cy, -0.015]
        top.rgba = [0.62, 0.52, 0.42, 1.0]
        top.contype = top.conaffinity = 0
        for sx in (-1, 1):
            for sy in (-1, 1):
                leg = world.add_geom()
                leg.type = mujoco.mjtGeom.mjGEOM_BOX
                leg.size = [0.02, 0.02, (TABLE_HEIGHT_M - 0.03) / 2]
                leg.pos = [cx + sx * 0.22, cy + sy * 0.22, -(TABLE_HEIGHT_M + 0.03) / 2]
                leg.rgba = [0.45, 0.37, 0.3, 1.0]
                leg.contype = leg.conaffinity = 0
    # The target spot: a plain mark on table b (the instruction; given as numbers too).
    target = world.add_geom()
    target.name = "target_marker"
    target.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    target.size = [0.045, 0.0005, 0]
    target.pos = [scene.target_xy_m[0], scene.target_xy_m[1], 0.0005]
    target.rgba = [0.85, 0.15, 0.12, 1.0]
    target.contype = target.conaffinity = 0
    target.group = 1
    for name, x, y, yaw in scene.fruits:
        asset = FRUITS[name]
        texture = spec.add_texture()
        texture.name = f"tex_{name}"
        texture.type = mujoco.mjtTexture.mjTEXTURE_2D
        texture.file = str(fruit_dir / asset.key / "texture_map.png")
        material = spec.add_material()
        material.name = f"mat_{name}"
        material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = texture.name
        mesh = spec.add_mesh()
        mesh.name = f"mesh_{name}"
        mesh.file = str(fruit_dir / asset.key / "textured.obj")
        body = world.add_body()
        body.name = _fruit_body(name, scene.wanted)
        body.pos = [x, y, lift.get(name, 0.05) + DROP_M]
        body.quat = _yaw_quat(math.radians(yaw))
        if rest and name in rest:
            # Its own resting orientation, turned by the layout's yaw.
            quat, height = rest[name]
            turned = np.zeros(4)
            mujoco.mju_mulQuat(turned, np.asarray(_yaw_quat(math.radians(yaw))), quat)
            body.quat = list(turned)
            body.pos = [x, y, height + DROP_M]
        body.add_freejoint()
        geom = body.add_geom()
        geom.name = body.name
        geom.type = mujoco.mjtGeom.mjGEOM_MESH
        geom.meshname = mesh.name
        if name in centres:
            # The compiler moves a mesh to its centre of mass: undo that offset so the body's
            # origin is the fruit's centre.
            geom.pos = list(-np.asarray(centres[name]))
        geom.material = material.name
        geom.density = FRUIT_DENSITY
        geom.condim = 6
        geom.friction = list(FRUIT_FRICTION)
    light = world.add_light()
    light.pos = [0.4, -0.3, 2.0]
    light.dir = [-0.15, 0.2, -1.0]
    light.diffuse = [0.6] * 3
    add_stereo_cameras(spec, cameras)
    if cameras:
        # Placeholders for the tables the robot finds with its cameras, as in
        # ``tidybot.build_model``: no contact, never drawn; the robot sizes them from its map.
        for i in range(MAPPED_SURFACES):
            placeholder = world.add_geom()
            placeholder.name = f"mapped_surface_{i}"
            placeholder.type = mujoco.mjtGeom.mjGEOM_BOX
            placeholder.size = [0.01, 0.01, 0.01]
            placeholder.pos = [0.0, 0.0, FLOOR_Z_M - 0.1]
            placeholder.contype = placeholder.conaffinity = 0
            placeholder.group = 5
            placeholder.rgba = [0.0, 0.0, 0.0, 0.0]
    return spec.compile()


_RESTING: dict[str, tuple[Any, float]] = {}


def _resting_pose(name: str, fruit_dir: Path, centre: Any) -> tuple[Any, float]:
    """How fruit ``name`` comes to rest alone on a flat table: its orientation (quaternion)
    and centre height (m). A scan's upright is not always a stable pose; set down so, it would
    roll into its neighbours."""
    known = _RESTING.get(name)
    if known is not None:
        return known
    spec = mujoco.MjSpec()
    spec.option.timestep = TIMESTEP_S
    plane = spec.worldbody.add_geom()
    plane.type = mujoco.mjtGeom.mjGEOM_PLANE
    plane.size = [1.0, 1.0, 0.05]
    mesh = spec.add_mesh()
    mesh.name = "m"
    mesh.file = str(fruit_dir / FRUITS[name].key / "textured.obj")
    body = spec.worldbody.add_body()
    body.pos = [0.0, 0.0, 0.1]
    body.add_freejoint()
    geom = body.add_geom()
    geom.type = mujoco.mjtGeom.mjGEOM_MESH
    geom.meshname = "m"
    geom.pos = list(-np.asarray(centre))
    geom.density = FRUIT_DENSITY
    geom.condim = 6
    geom.friction = list(FRUIT_FRICTION)
    model = spec.compile()
    data = mujoco.MjData(model)
    for _ in range(round(3.0 / model.opt.timestep)):
        mujoco.mj_step(model, data)
    pose = (data.qpos[3:7].copy(), float(data.qpos[2]))
    _RESTING[name] = pose
    return pose


#: Fruits closer than this (m) are pushed apart before the scene settles (overlapping meshes
#: would fly apart).
GAP_M = 0.002


def _pack(model: Any, scene: FruitScene) -> tuple[tuple[str, float, float, float], ...]:
    """Shift each fruit (in order) away from the ones before it until their meshes are at least
    ``GAP_M`` apart; a touching layout stays touching."""
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    fruits: list[list[Any]] = [list(item) for item in scene.fruits]
    geoms = [model.geom(_fruit_body(name, scene.wanted)).id for name, *_ in scene.fruits]
    adrs = [
        model.jnt_qposadr[model.body(_fruit_body(name, scene.wanted)).jntadr[0]]
        for name, *_ in scene.fruits
    ]
    for _ in range(20):
        moved = False
        for i in range(len(fruits)):
            for j in range(i):
                distance = mujoco.mj_geomDistance(model, data, geoms[i], geoms[j], 0.05, None)
                if distance >= GAP_M:
                    continue
                away = np.array(fruits[i][1:3]) - np.array(fruits[j][1:3])
                away = away / max(float(np.linalg.norm(away)), 1e-6)
                fruits[i][1] += float(away[0]) * (GAP_M - distance + 0.0005)
                fruits[i][2] += float(away[1]) * (GAP_M - distance + 0.0005)
                data.qpos[adrs[i] : adrs[i] + 2] = fruits[i][1:3]
                mujoco.mj_forward(model, data)
                moved = True
        if not moved:
            break
    return tuple(
        (str(f[0]), round(float(f[1]), 4), round(float(f[2]), 4), float(f[3])) for f in fruits
    )


def build_fruit_model(
    scene: FruitScene,
    assets: Path,
    fruit_dir: Path | None = None,
    cameras: tuple[StereoMount, ...] = CAMERAS,
) -> tuple[Any, float, FruitScene]:
    """Compile the room; returns the model, the wanted fruit's resting centre height (m) on
    the table (truth, for the evaluator only) and the scene as packed."""
    fruit_dir = fetch_fruits([name for name, *_ in scene.fruits], fruit_dir)
    first = _room(scene, assets, fruit_dir, cameras, {}, {})
    lift: dict[str, float] = {}
    centres: dict[str, Any] = {}
    for name, *_ in scene.fruits:
        geom = first.geom(_fruit_body(name, scene.wanted))
        mesh = int(geom.dataid[0])
        start = int(first.mesh_vertadr[mesh])
        count = int(first.mesh_vertnum[mesh])
        lift[name] = -float(first.mesh_vert[start : start + count, 2].min())
        centres[name] = np.array(geom.pos, float)
    rest = {name: _resting_pose(name, fruit_dir, centres[name]) for name, *_ in scene.fruits}
    model = _room(scene, assets, fruit_dir, cameras, lift, centres, rest)
    packed = _pack(model, scene)
    if packed != scene.fruits:
        scene = dataclasses.replace(scene, fruits=packed)
        model = _room(scene, assets, fruit_dir, cameras, lift, centres, rest)
    data = mujoco.MjData(model)
    for _ in range(round(SETTLE_S / model.opt.timestep)):
        mujoco.mj_step(model, data)
    joint = model.body("box").jntadr[0]
    rest_z = float(data.qpos[model.jnt_qposadr[joint] + 2])
    # Spawn where it settles, so the world's own settle finds it resting.
    for name, *_ in scene.fruits:
        body = model.body(_fruit_body(name, scene.wanted))
        adr = model.jnt_qposadr[body.jntadr[0]]
        model.qpos0[adr : adr + 7] = data.qpos[adr : adr + 7]
    return model, rest_z, scene


def fruit_case(scene: FruitScene, rest_z: float) -> FixtureCase:
    """A ``fetch-v1`` case for the evaluator: the nominal TidyBot case with the wanted fruit as
    the object (``box_size_m`` is twice its resting centre height, so the unchanged resting
    check holds) and the scene's target."""
    nominal = next(case for case in load_tidybot_cases() if case.case_id == "nominal")
    x, y, yaw = scene.position(scene.wanted)
    return dataclasses.replace(
        nominal,
        case_id=f"fruit-{scene.scene_id}",
        box_size_m=2 * rest_z,
        initial_xy_m=(x, y),
        initial_yaw_deg=yaw,
        target_xy_m=scene.target_xy_m,
    )


class NamedEye(CameraEye):
    """``CameraEye`` that finds objects by name.

    Candidates come from two places: the grounding model's regions (their masks pick 3D points
    from the depth image, pixel-aligned with the colour image) and the geometric finder's 3D
    clusters that no region covers (the grounding model sometimes misses an object, mostly close
    up). With a ``namer`` (a vision chat model such as Gemma 4 E2B) every candidate is cut out as
    a numbered close-up and named by it, the grounding model's own label is then only a hint;
    without one the grounding model's labels stand. Its detections are those named the wanted
    word, best first; every named candidate is kept in ``look.notes["named"]``."""

    def __init__(
        self,
        self_model: Any,
        robot_geoms: set[int],
        mounts: tuple[StereoMount, ...],
        grounder: Grounder,
        wanted: str,
        vocabulary: tuple[str, ...] = VOCABULARY,
        finder: ObjectFinder | None = None,
        floor_z_m: float | None = None,
        namer: ChatNamer | None = None,
        track: bool = True,
    ) -> None:
        super().__init__(self_model, robot_geoms, mounts, finder, floor_z_m)
        self.grounder = grounder
        self.wanted = wanted
        self.vocabulary = vocabulary
        self.floor_z_m = floor_z_m
        self.namer = namer
        #: Follow named objects by position instead of naming them again at every look.
        self.track = track
        self.known: list[tuple[float, float, str]] = []
        self.head_looks = 0
        #: (which, relative_to) when the request names the object by a relation.
        self.relation: tuple[str, str] | None = None

    def prompt(self) -> list[str]:
        return [self.wanted, *(word for word in self.vocabulary if word != self.wanted)]

    def see(
        self, name: str, frame: StereoFrame, self_data: Any, at_ms: int, scene: bool = False
    ) -> Look:
        look = super().see(name, frame, self_data, at_ms, scene)
        mount = self.mounts[name]
        clean = np.where(look.self_mask, np.nan, look.depth)
        points = point_image(clean, mount.intrinsics, look.pose)
        layers = surfaces(look.points, self.floor_z_m)
        if getattr(self.grounder, "boxes_only", False) and look.surfaces:
            regions, grounding_s = self._ground_per_table(frame.colour, look, mount)
        else:
            regions = self.grounder.ground(frame.colour, self.prompt())
            grounding_s = getattr(self.grounder, "last_seconds", 0.0)
        candidates: list[NamedDetection] = []
        covered = np.zeros(look.self_mask.shape, bool)
        for region in regions:
            if getattr(self.grounder, "boxes_only", False):
                # A box: cut the object out with depth first (the robot's own body has no
                # points here, so a box over the fingers still keeps the object).
                cut = box_mask(region, points, layers)
                if cut is None:
                    continue
                region = cut
            if np.count_nonzero(region.mask & look.self_mask) > 0.5 * np.count_nonzero(region.mask):
                continue  # the robot's own body
            detection = locate(region, points, layers)
            if detection is None:
                continue
            if any(
                math.hypot(detection.x_m - c.x_m, detection.y_m - c.y_m) < SAME_OBJECT_M
                for c in candidates
            ):
                continue  # the same object under another label, already kept (best first)
            candidates.append(detection)
            covered |= region.mask
        from_clusters = 0
        if self.namer is not None:
            for cluster in look.detections:
                if cluster.width_m < MIN_CLUSTER_WIDTH_M:
                    continue  # a sliver of depth noise or an edge, not a thing to name
                box = pixel_box(cluster, mount.intrinsics, look.pose)
                if box is None:
                    continue
                x0, y0, x1, y1 = box
                inside = covered[y0 : y1 + 1, x0 : x1 + 1]
                if inside.size and inside.mean() > CLUSTER_COVERED_SHARE:
                    continue
                if any(
                    x0 <= (c.pixel_box[0] + c.pixel_box[2]) / 2 <= x1
                    and y0 <= (c.pixel_box[1] + c.pixel_box[3]) / 2 <= y1
                    for c in candidates
                    if c.pixel_box is not None
                ):
                    continue  # it holds an object already found: touching things merged
                if any(
                    math.hypot(cluster.x_m - c.x_m, cluster.y_m - c.y_m) < SAME_OBJECT_M
                    for c in candidates
                ):
                    continue
                candidates.append(
                    NamedDetection(
                        **{f.name: getattr(cluster, f.name) for f in dataclasses.fields(cluster)},
                        name="",
                        score=0.0,
                        pixel_box=box,
                    )
                )
                from_clusters += 1
        naming_s = 0.0
        remembered = 0
        if self.namer is not None and candidates:
            # Named once, then followed by position: an object found where a named one was
            # keeps its name; only new or moved objects are shown to the naming model.
            # One fresh naming from the second head look, nearer the table (the robot has
            # driven up to it): names seen from across the room are checked once from closer,
            # and the closer view wins. After that, names are followed by position.
            head = "wrist" not in name
            if head:
                self.head_looks += 1
            confirm = head and self.head_looks == CONFIRM_AT_HEAD_LOOK
            known = [self._remembered(c) for c in candidates] if self.track and not confirm else []
            fresh = [i for i, c in enumerate(candidates) if not known or known[i] is None]
            skipped: list[int] = []
            if known and known.count(self.wanted) == 1 and self.relation is None:
                # The wanted object is followed already: the others need no names now (and
                # do not keep the grounding model's label, which is often wrong at range).
                skipped, fresh = fresh, []
            names: list[str | None] = [None] * len(candidates)
            for i, k in enumerate(known):
                names[i] = k
            if fresh:
                asked = self.namer.name(
                    frame.colour, [candidates[i].pixel_box for i in fresh], list(self.vocabulary)
                )
                naming_s = self.namer.last_seconds
                for i, n in zip(fresh, asked, strict=True):
                    names[i] = n
            remembered = len(candidates) - len(fresh)
            candidates = [
                dataclasses.replace(c, name="" if i in skipped else (n or c.name))
                for i, (c, n) in enumerate(zip(candidates, names, strict=True))
            ]
            if confirm:
                candidates = self._settle_disagreement(frame.colour, candidates, look)
                self.known = []
                if "kept_first" in look.notes:
                    kx, ky = look.notes["kept_first"]
                    self.known.append((kx, ky, self.wanted))
            if self.track:
                self._remember(candidates)
        look.notes["geometric"] = [d.as_dict() for d in look.detections]
        look.notes["named"] = [d.as_dict() for d in candidates]
        look.notes["named_detections"] = list(candidates)
        look.notes["from_clusters"] = from_clusters
        look.notes["grounding_s"] = round(grounding_s, 3)
        look.notes["naming_s"] = round(naming_s, 3)
        look.notes["names_remembered"] = remembered
        look.notes["prompt"] = self.prompt()
        look.notes["regions"] = [(r.name, round(r.score, 3), r.box) for r in regions]
        if self.relation is not None and candidates:
            # "The leftmost fruit", "the fruit left of the orange": code picks it from the
            # measured positions, once; after that it is followed like a named object.
            which, relative_to = self.relation
            viewer = (float(look.pose.position[0]), float(look.pose.position[1]))
            picked = choose(candidates, self.wanted, which, relative_to, viewer)
            look.notes["relation"] = {
                "word": self.wanted,
                "which": which,
                "relative_to": relative_to,
                "picked": None if picked is None else picked.as_dict(),
            }
            if picked is not None:
                self.wanted = picked.name
                self.relation = None
        wanted = [d for d in candidates if d.name == self.wanted]
        if "wrist" in name:
            # Close up, a 3D cluster no mask covered is often two touching fruits merged:
            # gripping its middle lands between them. Keep such a cluster only when it is
            # round (one fruit); otherwise the robot keeps its head-camera measurement.
            wanted = [d for d in wanted if d.score > 0.0 or d.length_m <= ROUND_RATIO * d.width_m]
        look.detections = list(wanted)
        return look

    def _settle_disagreement(
        self, rgb: Any, candidates: list[NamedDetection], look: Look
    ) -> list[NamedDetection]:
        """The nearer look named the objects afresh. If it puts the wanted name on another
        object than the first look did, the model is asked once more, with the two side by
        side ("which is the peach?"), and that answer stands."""
        before = [(x, y) for x, y, n in self.known if n == self.wanted]
        after = [c for c in candidates if c.name == self.wanted]
        if not before or self.namer is None:
            return candidates
        bx, by = before[0]
        if not after:
            # The nearer look gives the wanted name to nothing (it called the lemon a bowl):
            # the first naming stands, on what is now seen where it was.
            near = [c for c in candidates if math.hypot(c.x_m - bx, c.y_m - by) < CONFIRM_SAME_M]
            if not near:
                look.notes["kept_first"] = (bx, by)
                return candidates
            first = min(near, key=lambda c: math.hypot(c.x_m - bx, c.y_m - by))
            return [
                dataclasses.replace(c, name=self.wanted) if c is first else c for c in candidates
            ]
        if any(math.hypot(c.x_m - bx, c.y_m - by) < CONFIRM_SAME_M for c in after):
            return candidates  # both looks agree
        old = [c for c in candidates if math.hypot(c.x_m - bx, c.y_m - by) < CONFIRM_SAME_M]
        if not old:
            # The object the first look named is not in sight from here (hidden or not
            # masked): nothing to compare, so the first naming stands.
            look.notes["kept_first"] = (bx, by)
            return [
                dataclasses.replace(c, name="") if c.name == self.wanted else c for c in candidates
            ]
        first, second = min(old, key=lambda c: math.hypot(c.x_m - bx, c.y_m - by)), after[0]
        boxes = [first.pixel_box, second.pixel_box]
        if any(b is None for b in boxes):
            return candidates
        choice = self.namer.pick(rgb, boxes, self.wanted)
        look.notes["name_check"] = {
            "first": first.as_dict(),
            "second": second.as_dict(),
            "picked": choice,
        }
        if choice == 0:
            # The first look was right: the wanted name goes back to that object.
            return [
                dataclasses.replace(c, name=self.wanted)
                if c is first
                else (dataclasses.replace(c, name="") if c.name == self.wanted else c)
                for c in candidates
            ]
        look.notes["confirm_moved"] = True
        return candidates

    def _remembered(self, candidate: NamedDetection) -> str | None:
        """The name of the one named object remembered within ``TRACK_M`` of ``candidate``
        (``None``: none, or more than one, so it is named again)."""
        near = [
            name
            for x, y, name in self.known
            if math.hypot(candidate.x_m - x, candidate.y_m - y) < TRACK_M
        ]
        return near[0] if len(near) == 1 and near[0] else None

    def _remember(self, named: list[NamedDetection]) -> None:
        """Keep each named object's latest position; one seen again replaces the old entry."""
        kept = [
            (x, y, name)
            for x, y, name in self.known
            if all(math.hypot(d.x_m - x, d.y_m - y) >= TRACK_M for d in named)
        ]
        self.known = kept + [(d.x_m, d.y_m, d.name) for d in named if d.name]

    def _ground_per_table(self, rgb: Any, look: Look, mount: Any) -> tuple[list[Region], float]:
        """A box grounding model (Jag) boxes a whole table when it sees the room: ask it about
        a close-up of each table the cameras found instead (the table top and the space just
        above it, with a margin), and move its boxes back into the full picture."""
        height, width = np.asarray(rgb).shape[:2]
        regions: list[Region] = []
        seconds = 0.0
        for surface in look.surfaces:
            corners = surface.corners()
            points = np.array(
                [(x, y, surface.height_m + dz) for x, y in corners for dz in (0.0, TABLE_CROP_UP_M)]
            )
            cols, rows, depth = project(points, mount.intrinsics, look.pose)
            if not np.all(depth > 0):
                continue
            x0 = int(max(0, np.nanmin(cols) - TABLE_CROP_MARGIN_PX))
            x1 = int(min(width - 1, np.nanmax(cols) + TABLE_CROP_MARGIN_PX))
            y0 = int(max(0, np.nanmin(rows) - TABLE_CROP_MARGIN_PX))
            y1 = int(min(height - 1, np.nanmax(rows) + TABLE_CROP_MARGIN_PX))
            if x1 - x0 < 16 or y1 - y0 < 16:
                continue
            crop = np.ascontiguousarray(np.asarray(rgb)[y0 : y1 + 1, x0 : x1 + 1])
            for region in self.grounder.ground(crop, self.prompt()):
                bx0, by0, bx1, by1 = region.box
                box = (bx0 + x0, by0 + y0, bx1 + x0, by1 + y0)
                mask = np.zeros((height, width), bool)
                mask[box[1] : box[3] + 1, box[0] : box[2] + 1] = True
                regions.append(dataclasses.replace(region, box=box, mask=mask))
            seconds += getattr(self.grounder, "last_seconds", 0.0)
        return regions, seconds


#: Close-ups of a table for a box grounding model: up to this far above its top (m), and this
#: many pixels of margin.
TABLE_CROP_UP_M = 0.15
TABLE_CROP_MARGIN_PX = 20
#: Candidates closer than this (m) are one object; a 3D cluster whose image box is mostly
#: (this share) inside grounding masks is already a candidate.
SAME_OBJECT_M = 0.025
CLUSTER_COVERED_SHARE = 0.5
#: A footprint this close to square has no long side to grip across: choose the jaw axis
#: from the neighbours instead.
ROUND_RATIO = 1.35
#: A footprint this much longer than wide is gripped across its width, turned at most this far.
ELONGATED_RATIO = 1.15
ELONGATED_TURN_DEG = 30.0
#: Other objects whose centres are this close count as neighbours of the one to grip.
NEIGHBOUR_M = 0.15
#: The gripper opens this much wider than the measured width; a finger is about this thick.
OPEN_MARGIN_M = 0.01
#: A grasp whose fingers keep this far (m) from every neighbour is left as it is.
ENOUGH_ROOM_M = 0.03
#: Two outlines whose centres are closer than this share of their radii added are one object.
OVERLAP_SHARE = 0.7
FINGER_M = 0.01
#: Depth points this high (m) above the table count as something a finger could hit; the
#: fruit's own points reach this far (m) past its measured outline.
RAISED_M = 0.01
OWN_MARGIN_M = 0.008
#: The head's sighting of the wanted object is trusted to be it this close (m) to the wrist's.
HEAD_SHIFT_MAX_M = 0.06
#: A head sighting this close (m) to a wrist sighting is the same object.
HEAD_SAME_M = 0.04


#: The head look whose naming replaces what was remembered (the first from beside the table).
CONFIRM_AT_HEAD_LOOK = 2
#: A wanted object named again this close (m) to where it was remembered is the same one (the
#: head's estimates move a few centimetres as the robot drives).
CONFIRM_SAME_M = 0.06
#: 3D clusters narrower than this (m) are not shown to the naming model.
MIN_CLUSTER_WIDTH_M = 0.02

#: How near (m) an object must be to where a named one was seen to keep its name without
#: asking the naming model again (head estimates move 1-2 cm as the robot drives).
TRACK_M = 0.03

#: How far a set-down fruit's centre may sit from its starting resting height and still count
#: as resting on the table (scoring only): about the difference between a fruit's half sizes.
FRUIT_RESTING_TOLERANCE_M = 0.01


class FruitWorld(TidybotCameraWorld):
    """TidyBot fetching one fruit by name with its cameras (``NamedEye``)."""

    def __init__(
        self,
        case: FixtureCase,
        clock: FixtureClock,
        model: Any,
        grounder: Grounder,
        wanted: str,
        frame_hook: FrameHook | None = None,
        seed: int = 0,
        namer: ChatNamer | None = None,
    ) -> None:
        super().__init__(case, clock, model, frame_hook, seed)
        self.wanted = wanted
        self.eye = NamedEye(
            self.model,
            self.kin.robot_geoms,
            CAMERAS,
            grounder,
            wanted,
            floor_z_m=FLOOR_Z_M,
            namer=namer,
        )

    def _look(self, role: str, scene: bool = False) -> Look:
        look = super()._look(role, scene)
        if look.notes.get("confirm_moved") and not self.held and look.detections:
            # The closer view names another object as the wanted one: follow that instead.
            with self.robot_side():
                self.estimate = look.detections[0]
        return look

    def _yaw_error(self, yaw: float) -> float:
        """A fruit has no front: its yaw is not scored."""
        return 0.0

    def _forbidden(self, a: int, b: int) -> bool:
        """The tables' rule (rest on a top, never hit a side), with a fruit's resting height
        loosened as in ``completion_holds``: one set down on another side sits lower."""
        pair = {a, b}
        if self._box in pair and pair & {self._table, self._table_b}:
            return self.box_z() < self.case.box_size_m / 2 - FRUIT_RESTING_TOLERANCE_M
        return bool(super()._forbidden(a, b))

    def completion_holds(self, now: int) -> bool:
        """The box check, with the resting height loosened for a fruit: a round fruit set down
        rolled onto another side rests a few millimetres higher or lower than it started
        (scoring only; the robot never sees it)."""
        if self.held or self.released_ms is None or not self.goal_active:
            return False
        if self.settled_since_ms is None or now - self.settled_since_ms < SETTLE_WINDOW_MS:
            return False
        if abs(self.box_z() - self.case.box_size_m / 2) > FRUIT_RESTING_TOLERANCE_M:
            return False
        x, y, _ = self.box_pose()
        target_x, target_y = self.case.target_xy_m
        return (
            math.hypot(x - target_x, y - target_y) <= XY_TOLERANCE_M
            and now < self.started_ms + WALL_MS
        )

    def _refine_grasp(self, grasp: Any, args: dict[str, Any]) -> Any:
        """After the wrist look, a round fruit is gripped with the jaws closing along the line
        that leaves the most room to the fruits around it, so a finger does not land on one."""
        refined = super()._refine_grasp(grasp, args)
        chosen = self.estimate
        if chosen is None or chosen.length_m > ROUND_RATIO * max(chosen.width_m, 1e-3):
            return refined
        own = max(chosen.width_m, chosen.length_m) / 2
        neighbours = [
            (nx, ny, radius)
            for nx, ny, radius in self._neighbours(chosen.x_m, chosen.y_m)
            # Overlapping outlines are the same fruit seen again (perhaps named otherwise).
            if math.hypot(nx - chosen.x_m, ny - chosen.y_m) > OVERLAP_SHARE * (own + radius)
        ]
        # What stands up around the fruit in the wrist camera's depth, outlines or not: a
        # neighbour at the edge of the close-up is placed a few centimetres off by its mask.
        neighbours += self._raised_points(chosen, own)
        if not neighbours:
            return refined
        reach = chosen.width_m / 2 + OPEN_MARGIN_M + FINGER_M
        current = _clearance(chosen.x_m, chosen.y_m, refined.jaw_yaw, reach, neighbours)
        if current >= ENOUGH_ROOM_M:
            return refined  # the usual grasp already keeps clear
        yaws = [math.radians(a) for a in range(0, 180, 15)]
        if chosen.length_m > ELONGATED_RATIO * chosen.width_m:
            # A long fruit (a lemon) held by its tips tilts and slips: keep the jaws close to
            # across its width, turning only a little for room.
            yaws = [
                yaw
                for yaw in yaws
                if abs((yaw - refined.jaw_yaw + math.pi / 2) % math.pi - math.pi / 2)
                <= math.radians(ELONGATED_TURN_DEG)
            ]
        ranked = sorted(
            yaws,
            key=lambda yaw: -_clearance(chosen.x_m, chosen.y_m, yaw, reach, neighbours),
        )
        note: dict[str, Any] = {
            "neighbours": len(neighbours),
            "clearance_before_m": round(current, 4),
            "jaw_yaw_deg": None,
        }
        for yaw in ranked:
            room = _clearance(chosen.x_m, chosen.y_m, yaw, reach, neighbours)
            if room <= current + 0.002:
                break
            plan = arm.plan_grasp(
                self.kin,
                chosen.x_m,
                chosen.y_m,
                math.degrees(yaw),
                chosen.support_z_m + chosen.height_m / 2,
                self._goal(),
                quarters=(0, 2),
                box_size=chosen.height_m,
            )
            if plan is not None:
                refined = plan
                note["jaw_yaw_deg"] = round(math.degrees(plan.jaw_yaw), 1)
                note["clearance_after_m"] = round(room, 4)
                break
        if self.grips:
            self.grips[-1].notes["jaw_from_neighbours"] = note
        return refined

    def _localize(self, look: Look) -> None:
        """Move every named object with the robot's pose correction, not only the wanted one,
        so neighbours stay where the wanted fruit is."""
        others: list[Detection] = look.notes.pop("named_detections", None) or []
        count = len(look.detections)
        look.detections = [*look.detections, *others]
        super()._localize(look)
        moved = look.detections
        look.detections = moved[:count]
        if others:
            look.notes["named"] = [d.as_dict() for d in moved[count:]]

    def _raised_points(self, chosen: Any, own: float) -> list[tuple[float, float, float]]:
        """Points of the last wrist look standing above the table around ``chosen``, outside
        its own outline (as zero-radius neighbours, thinned)."""
        clouds = []
        for look in self.looks[-2:]:
            if look.points is None:
                continue
            cloud = np.asarray(look.points, float).reshape(-1, 3)
            cloud = cloud[np.all(np.isfinite(cloud), axis=1)]
            if "wrist" not in look.camera:
                # The head sees the near sides the wrist camera cannot (beside the fingers);
                # its points are shifted by how far its sighting of this object was off.
                mine = [
                    i
                    for i in look.notes.get("named") or []
                    if i.get("score") and i.get("name") == self.eye.wanted
                ]
                if not mine:
                    continue
                ref = min(
                    mine, key=lambda i: math.hypot(i["x_m"] - chosen.x_m, i["y_m"] - chosen.y_m)
                )
                if math.hypot(ref["x_m"] - chosen.x_m, ref["y_m"] - chosen.y_m) > HEAD_SHIFT_MAX_M:
                    continue
                cloud = cloud + np.array([chosen.x_m - ref["x_m"], chosen.y_m - ref["y_m"], 0.0])
            clouds.append(cloud)
        if not clouds:
            return []
        points = np.concatenate(clouds)
        d = np.hypot(points[:, 0] - chosen.x_m, points[:, 1] - chosen.y_m)
        keep = (
            (points[:, 2] > chosen.support_z_m + RAISED_M)
            & (d > own + OWN_MARGIN_M)
            & (d < NEIGHBOUR_M)
        )
        raised = points[keep][:: max(1, int(np.count_nonzero(keep) // 3000))]
        return [(float(px), float(py), 0.0) for px, py, _ in raised]

    def _neighbours(self, x: float, y: float) -> list[tuple[float, float, float]]:
        """Other objects (centre and radius) the last head and wrist looks masked nearby."""
        found: list[tuple[float, float, float]] = []
        # The wrist look first: close up it places things within about a centimetre. A head
        # sighting (a few centimetres off) adds only what the wrist did not see near it,
        # such as a fruit beside the edge of the close-up.
        for look in reversed(self.looks[-2:]):
            items = [i for i in look.notes.get("named") or [] if i.get("score")]
            # The head camera places the whole group a few centimetres off, but the gaps
            # between things are right: shift its sightings so its own sighting of this
            # object lands where the closer look put it. (The wrist camera cannot see right
            # beside the fingers, so near neighbours come from the head.)
            dx = dy = 0.0
            if "wrist" not in look.camera:
                own = [i for i in items if i.get("name") == self.eye.wanted]
                if own:
                    ref = min(own, key=lambda i: math.hypot(i["x_m"] - x, i["y_m"] - y))
                    if math.hypot(ref["x_m"] - x, ref["y_m"] - y) < HEAD_SHIFT_MAX_M:
                        dx, dy = x - ref["x_m"], y - ref["y_m"]
            for raw in items:
                item = {**raw, "x_m": raw["x_m"] + dx, "y_m": raw["y_m"] + dy}
                d = math.hypot(item["x_m"] - x, item["y_m"] - y)
                if not SAME_OBJECT_M < d < NEIGHBOUR_M:
                    continue
                if any(
                    math.hypot(item["x_m"] - fx, item["y_m"] - fy) < HEAD_SAME_M
                    for fx, fy, _ in found
                ):
                    continue
                radius = max(item["width_m"], item["length_m"]) / 2
                found.append((item["x_m"], item["y_m"], radius))
        return found

    eye: NamedEye
    #: The request and the planner's form, for videos.
    request: str = ""
    plan: dict[str, Any] | None = None
    #: Who chooses each skill call, for the phase line in videos.
    decider = "Gemma 4 E2B (decision model)"
    last_decision: dict[str, Any] | None = None

    def _set_phase(self, what: str, who: str) -> None:
        who = who.replace("rule planner chose", f"{self.decider} chose").replace(
            " (stand-in for Gemma/Mushin)", ""
        )
        if "stereo matching + geometry" in who and "camera" in what:
            who = "YOLOE-26 masks + depth points + Gemma naming"
        super()._set_phase(what, who)


def _clearance(
    x: float, y: float, jaw_yaw: float, reach: float, neighbours: list[tuple[float, float, float]]
) -> float:
    """Smallest gap (m) between either open finger and a neighbour's outline."""
    ux, uy = math.cos(jaw_yaw), math.sin(jaw_yaw)
    return min(
        math.hypot(x + side * reach * ux - nx, y + side * reach * uy - ny) - radius
        for side in (-1.0, 1.0)
        for nx, ny, radius in neighbours
    )


def new_fruit_world(
    scene: FruitScene,
    assets: Path,
    grounder: Grounder,
    frame_hook: FrameHook | None = None,
    namer: ChatNamer | None = None,
    wanted_word: str | None = None,
) -> tuple[FruitWorld, FixtureClock, FixtureCase, FruitScene]:
    """``scene.wanted`` is the fruit the evaluator scores; ``wanted_word`` (default the same) is
    the word the robot's eyes look for, as its planner understood the request."""
    model, rest_z, scene = build_fruit_model(scene, assets)
    case = fruit_case(scene, rest_z)
    clock = FixtureClock()
    world = FruitWorld(
        case, clock, model, grounder, wanted_word or scene.wanted, frame_hook, namer=namer
    )
    return world, clock, case, scene


__all__ = [
    "FETCH_PROTOCOL",
    "FRUITS",
    "FruitScene",
    "FruitWorld",
    "LAYOUTS",
    "NamedEye",
    "VOCABULARY",
    "new_layout",
    "build_fruit_model",
    "fetch_fruits",
    "fruit_case",
    "new_fruit_world",
    "scene_for",
]
