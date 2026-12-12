"""Plugins: add robots and task packs from your own package, without editing the core.

A plugin is an importable Python module that registers what it adds when it is imported::

    # my_robot/uzumaki_plugin.py
    from uzumaki.embodiments import Embodiment, register_embodiment
    from uzumaki.robots import Arm, Gripper, SingleArm

    register_embodiment(Embodiment(
        "my-arm", SingleArm("my-arm", model="my_arm.xml", arm=Arm(("j1", "j2", "j3")),
                            gripper=Gripper(("finger",), site="tcp")),
        "mujoco", "my arm in MuJoCo", ("pick-place",), "my_robot.adapter:MyArmAdapter",
    ))

The harness finds plugins in two places, the first time an unknown embodiment or task pack is
looked up (``uzumaki.embodiments.embodiment``, ``uzumaki.tasks.task_pack``), or when a command
is given ``--plugin``:

- the ``UZUMAKI_PLUGINS`` environment variable: module names separated by commas;
- installed packages that declare an entry point in the ``uzumaki.plugins`` group, in their
  ``pyproject.toml``::

      [project.entry-points."uzumaki.plugins"]
      my-arm = "my_robot.uzumaki_plugin"

  An entry point may also name a function (``module:register``), which is called once.

A plugin runs with the harness's own privileges: install only plugins you trust, as with any
Python package. Each module is imported at most once per process.
"""

from __future__ import annotations

import importlib
import os
from collections.abc import Iterable
from importlib.metadata import entry_points

ENTRY_POINT_GROUP = "uzumaki.plugins"
ENVIRONMENT_VARIABLE = "UZUMAKI_PLUGINS"

_loaded: set[str] = set()


class PluginError(RuntimeError):
    """A plugin could not be imported or failed while registering."""


def _load_one(reference: str, load: object = None) -> None:
    if reference in _loaded:
        return
    _loaded.add(reference)
    try:
        if load is None:
            module, _, attribute = reference.partition(":")
            target: object = importlib.import_module(module)
            if attribute:
                target = getattr(target, attribute)
        else:
            target = load
        if callable(target):
            target()
    except Exception as error:
        raise PluginError(f"plugin {reference!r} failed: {error}") from error


def load_plugins(modules: Iterable[str] = ()) -> list[str]:
    """Import the given plugin modules, those in ``UZUMAKI_PLUGINS`` and every installed
    ``uzumaki.plugins`` entry point; returns everything loaded so far, sorted."""
    names = [m.strip() for m in modules if m.strip()]
    names += [m.strip() for m in os.environ.get(ENVIRONMENT_VARIABLE, "").split(",") if m.strip()]
    for name in names:
        _load_one(name)
    for point in entry_points(group=ENTRY_POINT_GROUP):
        if point.value not in _loaded:
            try:
                loaded = point.load()
            except Exception as error:
                _loaded.add(point.value)
                raise PluginError(f"plugin {point.value!r} failed: {error}") from error
            _load_one(point.value, loaded)
    return sorted(_loaded)
