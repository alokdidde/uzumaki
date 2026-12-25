"""Render looks: how a scene is lit and dressed for video, without changing its physics.

``plain`` (the default) is the original look: one overhead light, flat colours on black. The
``studio`` look dresses the scene like a product shot: a soft graded backdrop, a large matte grey
floor, an oak table top, a red target square, a warm key spot with smooth shadows, a soft
overhead light, a cool fill and a rim light, and finer shadow maps and antialiasing.

Only rendering fields change (textures, materials, lights, the skybox, ``visual`` settings and the
drawn size of the floor plane, which collides as an infinite plane at any size), so a case runs the
same in every look. Pick one with ``--look`` or ``UZUMAKI_LOOK``.
"""

from __future__ import annotations

import os
from typing import Any

LOOKS = ("plain", "studio")

#: The default geom colour: a geom with this colour shows its material's colour instead.
_MATERIAL_COLOUR = [0.5, 0.5, 0.5, 1.0]

#: Plain-look colours of table tops and legs.
_TABLE_TOP = [0.62, 0.52, 0.42, 1.0]
_TABLE_LEG = [0.45, 0.37, 0.3, 1.0]

_current = os.environ.get("UZUMAKI_LOOK", "plain")


def use(name: str) -> None:
    """Set the look for every scene built from now on in this process."""
    global _current
    if name not in LOOKS:
        raise ValueError(f"unknown look {name!r}; choose from {', '.join(LOOKS)}")
    _current = name


def current() -> str:
    return _current


def dress(spec: Any) -> None:
    """Apply the current look to ``spec`` just before it compiles (no-op for ``plain``)."""
    if _current == "studio":
        _studio(spec)


def _studio(spec: Any) -> None:
    import mujoco

    visual = spec.visual
    visual.quality.shadowsize = 8192
    visual.quality.offsamples = 8
    # A dim headlight only lifts the deepest shadows; the scene lights do the work.
    visual.headlight.ambient = [0.12, 0.12, 0.13]
    visual.headlight.diffuse = [0.18, 0.18, 0.18]
    visual.headlight.specular = [0.0, 0.0, 0.0]
    visual.map.haze = 0.6
    visual.rgba.haze = [0.62, 0.63, 0.65, 1.0]

    sky = spec.add_texture()
    sky.name = "look_backdrop"
    sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
    sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
    # Close to the haze colour, so the floor melts into the backdrop with no horizon line.
    sky.rgb1 = [0.74, 0.75, 0.77]
    sky.rgb2 = [0.6, 0.61, 0.63]
    sky.width = 512
    sky.height = 3072

    floor = spec.add_material()
    floor.name = "look_floor"
    # Plain matte grey: any fine pattern shimmers at the horizon.
    floor.rgba = [0.42, 0.42, 0.43, 1.0]
    floor.reflectance = 0.04
    floor.specular = 0.15
    floor.shininess = 0.2

    wood = spec.add_texture()
    wood.name = "look_wood"
    wood.type = mujoco.mjtTexture.mjTEXTURE_2D
    wood.width, wood.height, wood.nchannel = 512, 512, 3
    wood.data = _wood_grain(512)
    oak = spec.add_material()
    oak.name = "look_oak"
    oak.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "look_wood"
    oak.texrepeat = [1.5, 1.5]
    oak.texuniform = True
    oak.specular = 0.25
    oak.shininess = 0.35
    leg = spec.add_material()
    leg.name = "look_oak_leg"
    leg.rgba = [0.42, 0.3, 0.2, 1.0]
    leg.specular = 0.2
    leg.shininess = 0.3

    box = spec.add_material()
    box.name = "look_box"
    box.rgba = [0.16, 0.62, 0.3, 1.0]
    box.specular = 0.3
    box.shininess = 0.5

    # Tables are found by their plain-look colours (tops and legs are unnamed in some scenes);
    # hidden collision blocks (alpha 0) stay hidden.
    target = spec.add_material()
    target.name = "look_target"
    # A self-lit tint: the thin marker would otherwise speckle with shadow-map noise.
    target.rgba = [0.85, 0.12, 0.1, 0.7]
    target.emission = 0.5
    target.specular = 0.0

    for geom in spec.geoms:
        colour = [round(c, 2) for c in geom.rgba]
        if geom.name == "floor":
            geom.size = [30.0, 30.0, geom.size[2]]
            material = "look_floor"
        elif colour == _TABLE_TOP:
            material = "look_oak"
        elif colour == _TABLE_LEG:
            material = "look_oak_leg"
        elif geom.name == "box":
            material = "look_box"
        elif geom.name == "target_marker":
            material = "look_target"
        else:
            continue
        geom.material = material
        geom.rgba = list(_MATERIAL_COLOUR)

    _legs_under_slab(spec)

    # The scene's own lights stay, softened, so robot-specific lighting still reads.
    for light in spec.lights:
        light.diffuse = [0.25, 0.25, 0.25]
        light.specular = [0.05, 0.05, 0.05]
        light.castshadow = False
    world = spec.worldbody
    # The key is a narrow spot on the work area, so its whole shadow map covers a few metres and
    # shadow edges stay smooth; a soft overhead light without shadows evens out the far floor.
    _light(world, "look_key", [2.0, -2.8, 5.4], [0.85, 0.8, 0.73], shadow=True, spot=True)
    _light(world, "look_sky", [0.0, 0.0, 10.0], [0.34, 0.34, 0.35], shadow=False)
    _light(world, "look_fill", [-2.4, -1.2, 1.6], [0.26, 0.29, 0.34], shadow=False)
    _light(world, "look_rim", [-0.6, 2.6, 2.2], [0.4, 0.4, 0.43], shadow=False)


def _legs_under_slab(spec: Any) -> None:
    """Legs under a table drawn as a bare slab above the floor (the SO-101, Panda and ALOHA
    scenes), so it stands instead of floating. Drawn only: they collide with nothing."""
    import mujoco

    geoms = {geom.name: geom for geom in spec.geoms if geom.name}
    table, floor = geoms.get("table"), geoms.get("floor")
    if table is None or floor is None or table.rgba[3] == 0:
        return
    if table.type != mujoco.mjtGeom.mjGEOM_BOX:
        return
    # Scenes that already draw legs (Spot, G1, Go1) keep theirs.
    if any([round(c, 2) for c in geom.rgba] == _TABLE_LEG for geom in spec.geoms):
        return
    half_x, half_y, half_z = table.size
    bottom = table.pos[2] - half_z
    height = bottom - floor.pos[2]
    if height < 0.05:
        return
    inset = 0.06
    for sx in (-1, 1):
        for sy in (-1, 1):
            leg = spec.worldbody.add_geom()
            leg.name = f"look_leg_{sx}_{sy}"
            leg.type = mujoco.mjtGeom.mjGEOM_BOX
            leg.size = [0.025, 0.025, height / 2]
            leg.pos = [
                table.pos[0] + sx * (half_x - inset),
                table.pos[1] + sy * (half_y - inset),
                bottom - height / 2,
            ]
            leg.material = "look_oak_leg"
            leg.rgba = list(_MATERIAL_COLOUR)
            leg.contype = leg.conaffinity = 0
            leg.mass = 0.0
            leg.density = 0.0


def _light(world: Any, name: str, pos: list[float], colour: list[float], **kind: Any) -> None:
    import mujoco

    light = world.add_light()
    light.name = name
    if kind.get("spot"):
        # A wide spot with a large bulb: soft-edged shadows that stay short.
        light.type = mujoco.mjtLightType.mjLIGHT_SPOT
        light.cutoff = 44.0
        light.exponent = 6.0
        light.bulbradius = 0.4
        light.attenuation = [1.0, 0.0, 0.0]
    else:
        light.type = mujoco.mjtLightType.mjLIGHT_DIRECTIONAL
    light.pos = pos
    light.dir = [-p for p in pos]
    light.diffuse = colour
    light.specular = [c * 0.3 for c in colour]
    light.ambient = [0.0, 0.0, 0.0]
    light.castshadow = kind["shadow"]


def _wood_grain(size: int) -> bytes:
    """Light oak: fine, nearly straight grain lines with slow colour variation (seeded)."""
    import numpy as np

    rng = np.random.default_rng(7)
    y, x = np.mgrid[0:size, 0:size].astype(np.float32) / size
    # Grain runs along x; a slow wobble keeps it from looking ruled.
    wobble = 0.004 * np.sin(2 * np.pi * x * 2.0) + 0.002 * np.sin(2 * np.pi * (x * 7.0 + y * 3.0))
    lines = np.sin(2 * np.pi * (y + wobble) * 90.0) * 0.5 + 0.5
    lines = lines**6
    noise = rng.standard_normal(size)
    streak = np.convolve(noise, np.ones(9) / 9, mode="same")[:, None]
    speckle = rng.standard_normal((size, size))
    fine = (speckle + sum(np.roll(speckle, shift, axis=1) for shift in range(1, 4))) / 4
    shade = 0.9 - 0.045 * lines + 0.05 * streak + 0.015 * fine
    base = np.array([0.76, 0.64, 0.5], dtype=np.float32)
    image = np.clip(shade[..., None] * base[None, None, :], 0, 1)
    data: bytes = (image * 255).astype(np.uint8).tobytes()
    return data
