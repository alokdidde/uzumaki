# Plugins: keep your robot in your own package

You never need to edit Uzumaki to add a robot or a task pack. Put them in your own package and register them from a plugin module; the harness imports it when it needs it.

## A plugin module

```python
# my_robot/uzumaki_plugin.py
from uzumaki.embodiments import Embodiment, register_embodiment
from uzumaki.robots import Arm, Gripper, SingleArm

MY_ARM = SingleArm(
    "my-arm",
    model="my_arm/my_arm.xml",
    arm=Arm(("shoulder", "upper_arm", "elbow", "wrist_pitch", "wrist_roll")),
    gripper=Gripper(("finger",), site="tcp"),
)

register_embodiment(
    Embodiment(
        "my-arm",                          # the name on every command
        MY_ARM,
        "mujoco",                          # a label: mujoco, fixture, hardware, ...
        "my five-joint arm in MuJoCo",
        ("pick-place",),                   # task packs it supports
        "my_robot.adapter:MyArmAdapter",   # imported only when the robot is used
        notes="Short reach (0.3 m); grasps are top-down.",   # optional, shown to the generator
    )
)
```

A plugin can also register task packs (`uzumaki.tasks.register_task`, see [Write a task pack](task-packs.md)) and new protocols.

`register_embodiment` compiles the robot description at once, so a broken description fails at registration, not mid-run. Names are unique: registering a taken name raises, unless you pass `replace=True` for one of your own entries. Built-in embodiments and packs are never replaced.

## How the harness finds it

Either, or both:

```
export UZUMAKI_PLUGINS=my_robot.uzumaki_plugin,other_robot.plugin
```

```toml
# your package's pyproject.toml
[project.entry-points."uzumaki.plugins"]
my-arm = "my_robot.uzumaki_plugin"
```

Plugins load the first time a command looks up a name the harness does not know (`embodiment("my-arm")`, `task_pack("stack")`), or up front with `--plugin MODULE` on `uzumaki.skillgen`, `uzumaki.sim.demo` and `uzumaki.conformance`. An entry point may name a function (`module:register`), which is called once. Each plugin loads at most once per process, and a failure names the plugin (`PluginError: plugin 'my_robot.uzumaki_plugin' failed: ...`).

From Python, `uzumaki.plugins.load_plugins(["my_robot.uzumaki_plugin"])` does the same.

## Then

```
python -m uzumaki.conformance --embodiment my-arm
python -m uzumaki.skillgen --embodiment my-arm --provider anthropic
python -m uzumaki.sim.demo --embodiment my-arm --provider anthropic --video
```

## Trust

A plugin is Python code imported with the harness's own privileges, like any package you install. Install only plugins you trust. This is different from generated skills, which never run in the host: they run only in the restricted worker.

## A complete example in the tests

`tests/test_skillgen.py` writes a plugin that registers a hexapod with a mandible on a short neck (a `Robot` assembled from components, on the scripted fixture world) and a task pack on a protocol of its own. It then generates `transfer-box` for the hexapod from the command line and `move-box` for the new protocol, with no change to the core.
