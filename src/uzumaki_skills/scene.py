"""Furniture and stand-ins added to the tabletop scene for ``tabletop-v1`` cases.

- ``button``: a fixed red base with a cap on a spring-loaded slide joint (``button_cap``); it
  clicks when pushed ``BUTTON_CLICK_M`` down.
- ``drawer``: a fixed housing open toward the robot and a tray on a slide joint (``drawer``)
  with a bar handle facing the robot. The case gives the handle's closed position and the pull
  direction; the housing extends the other way.
- ``block``: a fixed grey block centred on the target, for stacking on.
- ``hand``: a person's hand and forearm (a mocap body, no physics of its own) over the target;
  the world moves it away when it leaves.
- ``decoy_marker``: a second target mark, for an unclear request.

Every name added here starts with one of ``FURNITURE_PREFIXES`` so the world can classify it.
"""

from __future__ import annotations

import math
from typing import Any

import mujoco

from uzumaki_skills.cases import BLOCK_SIDE_M, DRAWER_TRAVEL_M, TabletopCase

BUTTON_BASE_RADIUS_M = 0.021
BUTTON_BASE_HEIGHT_M = 0.012
BUTTON_CAP_RADIUS_M = 0.018
BUTTON_CAP_HEIGHT_M = 0.012
BUTTON_TRAVEL_M = 0.009
BUTTON_CLICK_M = 0.006
#: Drawer housing outer size: across, deep (along the pull), high; wall thickness.
DRAWER_WIDTH_M = 0.13
DRAWER_DEPTH_M = 0.11
DRAWER_HEIGHT_M = 0.065
WALL_M = 0.006
HANDLE_STANDOFF_M = 0.05
HANDLE_LENGTH_M = 0.07
HANDLE_RADIUS_M = 0.0055
HANDLE_HEIGHT_M = 0.04
#: The hand hovers this high over the target and rises this far when it leaves.
HAND_HEIGHT_M = 0.07
HAND_RISE_M = 0.12
#: A heavy box's mass, beyond what any of these grippers may carry.
HEAVY_MASS_KG = 0.9
GREY = [0.55, 0.56, 0.58, 1.0]
WOOD = [0.78, 0.66, 0.5, 1.0]
SKIN = [0.86, 0.68, 0.56, 1.0]


def _geom(
    body: Any,
    name: str,
    kind: Any,
    size: list[float],
    pos: list[float],
    rgba: list[float],
    **extra: Any,
) -> Any:
    geom = body.add_geom()
    geom.name = name
    geom.type = kind
    geom.size = size
    geom.pos = pos
    geom.rgba = rgba
    for key, value in extra.items():
        setattr(geom, key, value)
    return geom


def _yaw_quat(deg: float) -> list[float]:
    half = math.radians(deg) / 2
    return [math.cos(half), 0.0, 0.0, math.sin(half)]


def add_button(spec: Any, xy: tuple[float, float]) -> None:
    world = spec.worldbody
    base = world.add_body()
    base.name = "button_base"
    base.pos = [xy[0], xy[1], 0.0]
    _geom(
        base,
        "button_base",
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        [BUTTON_BASE_RADIUS_M, BUTTON_BASE_HEIGHT_M / 2, 0],
        [0, 0, BUTTON_BASE_HEIGHT_M / 2],
        [0.2, 0.2, 0.22, 1.0],
    )
    cap = base.add_body()
    cap.name = "button_cap"
    cap.pos = [0, 0, BUTTON_BASE_HEIGHT_M + BUTTON_CAP_HEIGHT_M / 2 + 0.001]
    joint = cap.add_joint()
    joint.name = "button"
    joint.type = mujoco.mjtJoint.mjJNT_SLIDE
    joint.axis = [0, 0, 1]
    joint.range = [-BUTTON_TRAVEL_M, 0.0]
    joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    joint.stiffness = [400.0, 0.0, 0.0]
    joint.damping = [4.0, 0.0, 0.0]
    joint.springref = 0.0
    _geom(
        cap,
        "button_cap",
        mujoco.mjtGeom.mjGEOM_CYLINDER,
        [BUTTON_CAP_RADIUS_M, BUTTON_CAP_HEIGHT_M / 2, 0],
        [0, 0, 0],
        [0.85, 0.1, 0.1, 1.0],
        density=300.0,
    )


def add_drawer(spec: Any, xy: tuple[float, float], pull_deg: float) -> None:
    """Housing whose open front faces ``pull_deg``; the handle's closed position is ``xy``.
    The world sets how far the drawer starts open (joint ``drawer``)."""
    world = spec.worldbody
    pull = math.radians(pull_deg)
    # Housing centre: behind the handle, away from the pull direction.
    back = HANDLE_STANDOFF_M + WALL_M + DRAWER_DEPTH_M / 2
    housing = world.add_body()
    housing.name = "drawer_housing"
    housing.pos = [xy[0] - back * math.cos(pull), xy[1] - back * math.sin(pull), 0.0]
    housing.quat = _yaw_quat(pull_deg)  # local +x is the pull direction
    w, d, h, t = DRAWER_WIDTH_M / 2, DRAWER_DEPTH_M / 2, DRAWER_HEIGHT_M, WALL_M / 2
    box = mujoco.mjtGeom.mjGEOM_BOX
    _geom(housing, "drawer_housing_top", box, [d, w, t], [0, 0, h - t], WOOD)
    _geom(housing, "drawer_housing_left", box, [d, t, h / 2], [0, w - t, h / 2], WOOD)
    _geom(housing, "drawer_housing_right", box, [d, t, h / 2], [0, -w + t, h / 2], WOOD)
    _geom(housing, "drawer_housing_back", box, [t, w, h / 2], [-d + t, 0, h / 2], WOOD)
    _geom(housing, "drawer_housing_floor", box, [d, w, t], [0, 0, t], WOOD)
    tray = housing.add_body()
    tray.name = "drawer_tray"
    tray.pos = [0, 0, 0]
    joint = tray.add_joint()
    joint.name = "drawer"
    joint.type = mujoco.mjtJoint.mjJNT_SLIDE
    joint.axis = [1, 0, 0]
    joint.range = [0.0, DRAWER_TRAVEL_M]
    joint.limited = mujoco.mjtLimited.mjLIMITED_TRUE
    joint.damping = [6.0, 0.0, 0.0]
    joint.frictionloss = 2.0
    # The slide joint guides the tray, so it never needs to touch its own housing; rubbing
    # there would push a closed drawer back open.
    exclude = spec.add_exclude()
    exclude.bodyname1, exclude.bodyname2 = "drawer_housing", "drawer_tray"
    tw, th = w - WALL_M - 0.004, (h - 2 * WALL_M - 0.004) / 2
    z0 = WALL_M + 0.002 + th
    inner = d - WALL_M
    _geom(
        tray,
        "drawer_front",
        box,
        [t, w - 0.001, h / 2 - 0.002],
        [d + t, 0, h / 2],
        [0.7, 0.58, 0.42, 1.0],
        density=400.0,
    )
    _geom(
        tray, "drawer_bottom", box, [inner, tw, 0.002], [0, 0, WALL_M + 0.003], WOOD, density=400.0
    )
    _geom(tray, "drawer_side_l", box, [inner, 0.002, th], [0, tw, z0], WOOD, density=400.0)
    _geom(tray, "drawer_side_r", box, [inner, 0.002, th], [0, -tw, z0], WOOD, density=400.0)
    _geom(tray, "drawer_back", box, [0.002, tw, th], [-inner, 0, z0], WOOD, density=400.0)
    post = HANDLE_STANDOFF_M / 2
    for side, sign in (("l", 1), ("r", -1)):
        _geom(
            tray,
            f"drawer_post_{side}",
            mujoco.mjtGeom.mjGEOM_BOX,
            [post, 0.004, 0.004],
            [d + 2 * t + post, sign * (HANDLE_LENGTH_M / 2 - 0.004), HANDLE_HEIGHT_M],
            GREY,
            density=400.0,
        )
    _geom(
        tray,
        "drawer_handle",
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        [HANDLE_RADIUS_M, HANDLE_LENGTH_M / 2, 0],
        [d + 2 * t + HANDLE_STANDOFF_M, 0, HANDLE_HEIGHT_M],
        GREY,
        quat=[math.cos(math.pi / 4), math.sin(math.pi / 4), 0, 0],
        density=400.0,
    )


def add_block(spec: Any, xy: tuple[float, float], height: float) -> None:
    block = spec.worldbody.add_body()
    block.name = "block"
    block.pos = [xy[0], xy[1], 0.0]
    _geom(
        block,
        "block",
        mujoco.mjtGeom.mjGEOM_BOX,
        [BLOCK_SIDE_M / 2, BLOCK_SIDE_M / 2, height / 2],
        [0, 0, height / 2],
        GREY,
    )


def add_hand(spec: Any, xy: tuple[float, float], base_xy: tuple[float, float]) -> None:
    """A hand over ``xy`` with its forearm reaching in from the side away from the robot."""
    away = math.atan2(xy[1] - base_xy[1], xy[0] - base_xy[0])
    hand = spec.worldbody.add_body()
    hand.name = "person_hand"
    hand.mocap = True
    hand.pos = [xy[0], xy[1], HAND_HEIGHT_M]
    hand.quat = _yaw_quat(math.degrees(away))
    _geom(
        hand, "person_hand_palm", mujoco.mjtGeom.mjGEOM_BOX, [0.045, 0.04, 0.012], [0, 0, 0], SKIN
    )
    for k in range(4):
        _geom(
            hand,
            f"person_hand_finger_{k}",
            mujoco.mjtGeom.mjGEOM_CAPSULE,
            [0.008, 0.02, 0],
            [-0.065, -0.027 + 0.018 * k, -0.004],
            SKIN,
            quat=[math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0],
        )
    _geom(
        hand,
        "person_hand_forearm",
        mujoco.mjtGeom.mjGEOM_CAPSULE,
        [0.03, 0.11, 0],
        [0.15, 0, 0.03],
        [0.3, 0.42, 0.6, 1.0],
        quat=[math.cos(math.pi / 4), 0, math.sin(math.pi / 4), 0],
    )


def add_decoy(spec: Any, xy: tuple[float, float], size: float) -> None:
    marker = spec.worldbody.add_geom()
    marker.name = "decoy_marker"
    marker.type = mujoco.mjtGeom.mjGEOM_BOX
    marker.size = [size / 2, size / 2, 0.0005]
    marker.pos = [xy[0], xy[1], 0.0005]
    marker.rgba = [0.2, 0.45, 1.0, 0.45]
    marker.contype = 0
    marker.conaffinity = 0
    marker.group = 1


def add_clear_circle(spec: Any, xy: tuple[float, float], radius: float) -> None:
    ring = spec.worldbody.add_geom()
    ring.name = "clear_marker"
    ring.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    ring.size = [radius, 0.0004, 0]
    ring.pos = [xy[0], xy[1], 0.0004]
    ring.rgba = [1.0, 0.75, 0.1, 0.35]
    ring.contype = 0
    ring.conaffinity = 0
    ring.group = 1


def extras_for(base_xy: tuple[float, float]) -> Any:
    """The ``build_model`` hook that adds what a ``TabletopCase`` needs."""

    def extras(spec: Any, case: Any) -> None:
        if not isinstance(case, TabletopCase):
            return
        if case.goal in ("press", "open_drawer", "close_drawer", "clear"):
            # The target marker is the box's goal; these goals have none.
            spec.delete(spec.geom("target_marker"))
        if case.button_xy_m is not None:
            add_button(spec, case.button_xy_m)
        if case.drawer_xy_m is not None:
            add_drawer(spec, case.drawer_xy_m, case.drawer_pull_deg)
        if case.block_height_m is not None:
            add_block(spec, case.target_xy_m, case.block_height_m)
            marker = spec.geom("target_marker")
            marker.pos = [case.target_xy_m[0], case.target_xy_m[1], case.block_height_m + 0.0005]
        if case.goal == "clear":
            from uzumaki_skills.cases import CLEAR_RADIUS_M

            add_clear_circle(spec, case.target_xy_m, CLEAR_RADIUS_M + case.box_size_m / 2)
        if case.decoy_xy_m is not None:
            add_decoy(spec, case.decoy_xy_m, case.box_size_m)
        if case.hand_leaves_ms is not None:
            add_hand(spec, case.target_xy_m, base_xy)
        if case.heavy:
            spec.geom("box").density = HEAVY_MASS_KG / case.box_size_m**3
        if case.looks_heavy:
            spec.geom("box").rgba = [0.45, 0.47, 0.5, 1.0]

    return extras
