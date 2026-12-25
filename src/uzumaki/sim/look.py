"""Render looks: how a scene is lit and dressed for video, without changing its physics.

``plain`` (the default) is the original look: one overhead light, flat colours on black. The
``studio`` look dresses the scene like a product shot: a soft graded backdrop, a large matte grey
floor, an oak table top, a warm key light with soft shadows, a cool fill and a
rim light, and finer shadow maps and antialiasing.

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

#: How the studio look draws the box and its target: ``bright`` (green cube, blue square),
#: ``block`` (a painted wooden block on a felt mat), ``parcel`` (a taped cardboard parcel inside a
#: tape outline) or ``muted`` (the same shapes in matte, muted colours). Sizes never change.
PROPS = ("bright", "block", "parcel", "muted")
_props = os.environ.get("UZUMAKI_PROPS", "bright")


def current_props() -> str:
    return _props


def use_props(name: str) -> None:
    """Set how the studio look draws the box and target for scenes built from now on."""
    global _props
    if name not in PROPS:
        raise ValueError(f"unknown props {name!r}; choose from {', '.join(PROPS)}")
    _props = name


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
    target.rgba = [0.2, 0.45, 1.0, 0.55]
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
    _dress_props(spec)

    # The scene's own lights stay, softened, so robot-specific lighting still reads.
    for light in spec.lights:
        light.diffuse = [0.25, 0.25, 0.25]
        light.specular = [0.05, 0.05, 0.05]
        light.castshadow = False
    world = spec.worldbody
    _light(world, "look_key", [3.5, -4.8, 12.0], [0.85, 0.8, 0.73], shadow=True, spot=True)
    _light(world, "look_fill", [-2.4, -1.2, 1.6], [0.26, 0.29, 0.34], shadow=False)
    _light(world, "look_rim", [-0.6, 2.6, 2.2], [0.4, 0.4, 0.43], shadow=False)


def _dress_props(spec: Any) -> None:
    """Re-dress the box and the target marker in the chosen props style (drawn only)."""
    import mujoco

    if _props == "bright":
        return
    geoms = {geom.name: geom for geom in spec.geoms if geom.name}
    box, target = geoms.get("box"), geoms.get("target_marker")
    if box is None or target is None:
        return
    box_material = spec.add_material()
    box_material.name = "look_props_box"
    target_material = spec.add_material()
    target_material.name = "look_props_target"
    if _props == "muted":
        box_material.rgba = [0.47, 0.56, 0.44, 1.0]
        box_material.specular = 0.05
        box_material.shininess = 0.1
        target_material.rgba = [0.36, 0.45, 0.58, 0.9]
        target_material.emission = 0.3
        target_material.specular = 0.0
    elif _props == "block":
        _cube_texture(spec, "look_props_block", _painted_wood(128))
        box_material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "look_props_block"
        box_material.specular = 0.25
        box_material.shininess = 0.45
        # A dark felt mat a little larger than the target area, its top just above the table.
        target.size = [target.size[0] * 1.6, target.size[1] * 1.6, 0.001]
        target.pos = [target.pos[0], target.pos[1], 0.0012]
        target_material.rgba = [0.2, 0.23, 0.28, 1.0]
        target_material.emission = 0.15
        target_material.specular = 0.0
    elif _props == "parcel":
        _cube_texture(spec, "look_props_parcel", _cardboard(128))
        box_material.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "look_props_parcel"
        box_material.specular = 0.05
        box_material.shininess = 0.1
        # Four strips of yellow floor tape around the target area; the marker itself is hidden.
        target_material.rgba = [0.0, 0.0, 0.0, 0.0]
        tape = spec.add_material()
        tape.name = "look_props_tape"
        tape.rgba = [0.95, 0.78, 0.15, 1.0]
        tape.emission = 0.2
        tape.specular = 0.1
        half_x, half_y = target.size[0] + 0.006, target.size[1] + 0.006
        width = 0.004
        cx, cy = target.pos[0], target.pos[1]
        strips = (
            ((cx, cy + half_y), (half_x + width, width)),
            ((cx, cy - half_y), (half_x + width, width)),
            ((cx + half_x, cy), (width, half_y - width)),
            ((cx - half_x, cy), (width, half_y - width)),
        )
        for index, ((x, y), (sx, sy)) in enumerate(strips):
            strip = spec.worldbody.add_geom()
            strip.name = f"look_tape_{index}"
            strip.type = mujoco.mjtGeom.mjGEOM_BOX
            strip.size = [sx, sy, 0.0006]
            strip.pos = [x, y, 0.0008]
            strip.material = "look_props_tape"
            strip.rgba = list(_MATERIAL_COLOUR)
            strip.contype = strip.conaffinity = 0
            strip.group = 1
            strip.mass = 0.0
            strip.density = 0.0
    box.material = "look_props_box"
    box.rgba = list(_MATERIAL_COLOUR)
    target.material = "look_props_target"
    target.rgba = list(_MATERIAL_COLOUR)


def _cube_texture(spec: Any, name: str, face: Any) -> None:
    """A cube texture with the same ``face`` (square uint8 RGB array) on all six sides."""
    import mujoco
    import numpy as np

    texture = spec.add_texture()
    texture.name = name
    texture.type = mujoco.mjtTexture.mjTEXTURE_CUBE
    size = face.shape[0]
    texture.width, texture.height, texture.nchannel = size, size * 6, 3
    texture.data = np.concatenate([face] * 6, axis=0).tobytes()


def _painted_wood(size: int) -> Any:
    """Green paint over wood: the grain shows faintly through, edges a little worn."""
    import numpy as np

    rng = np.random.default_rng(11)
    y, x = np.mgrid[0:size, 0:size] / size
    grain = (np.sin(2 * np.pi * (y + 0.01 * np.sin(2 * np.pi * x * 3)) * 14) * 0.5 + 0.5) ** 4
    speckle = rng.standard_normal((size, size)) * 0.015
    edge = np.minimum.reduce([x, y, 1 - x, 1 - y])
    wear = np.clip(1 - edge / 0.04, 0, 1) * 0.25
    paint = np.array([0.16, 0.5, 0.27])
    wood = np.array([0.72, 0.58, 0.42])
    shade = (0.96 - 0.06 * grain + speckle)[..., None]
    image = shade * ((1 - wear)[..., None] * paint + wear[..., None] * wood)
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


def _cardboard(size: int) -> Any:
    """Corrugated-cardboard brown with a band of clear brown tape across the middle."""
    import numpy as np

    rng = np.random.default_rng(13)
    y, x = np.mgrid[0:size, 0:size] / size
    flutes = np.sin(2 * np.pi * x * 40) * 0.012
    speckle = rng.standard_normal((size, size)) * 0.02
    base = np.array([0.76, 0.6, 0.41])
    image = (0.95 + flutes + speckle)[..., None] * base
    band = np.abs(y - 0.5) < 0.12
    tape = np.array([0.74, 0.55, 0.3])
    image[band] = image[band] * 0.3 + tape * 0.8
    image[np.abs(np.abs(y - 0.5) - 0.12) < 0.006] *= 0.85
    return (np.clip(image, 0, 1) * 255).astype(np.uint8)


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
        light.cutoff = 60.0
        light.exponent = 0.0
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
