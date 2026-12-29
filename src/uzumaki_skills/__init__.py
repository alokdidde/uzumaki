"""uzumaki_skills: a skill library for uzumaki, loaded as a plugin.

It adds the ``tabletop`` task pack (protocol ``tabletop-v1``): furniture and situations around
the tabletop (a button, a drawer, a block to stack on, a person's hand, unclear requests, heavy
objects), the tools the new skills need, their success checks, and seven motion skills:
``push-to``, ``sweep-aside``, ``stack-on``, ``press-button``, ``open-drawer``,
``close-drawer`` and ``test-weight``. The robot-independent skills it relies on, ``look-again``,
``ask`` and ``wait``, are part of the core (``uzumaki.baseline``, ``uzumaki.sim.interaction``).

The core never imports this package. ``register()`` adds everything to the harness; it runs
when the package is named in ``UZUMAKI_PLUGINS`` or through its ``uzumaki.plugins`` entry point,
and is safe to call more than once. See ``docs/features/tabletop-skills.md``.
"""

from __future__ import annotations

_registered = False


def register() -> None:
    global _registered
    if _registered:
        return
    from uzumaki.baseline import register_skill_body
    from uzumaki.tasks import TASKS, register_task
    from uzumaki_skills.cases import PROTOCOL
    from uzumaki_skills.pack import (
        RULE_SELECTOR_ID,
        TABLETOP,
        TabletopRuleSelector,
        tabletop_environment,
    )
    from uzumaki_skills.skills import BODIES

    for label, body in BODIES.items():
        register_skill_body(label, body)
    if TABLETOP.name not in TASKS:
        register_task(TABLETOP, rule_selector=(RULE_SELECTOR_ID, TabletopRuleSelector))
    try:
        from uzumaki.sim.run import register_sim_protocol
    except ImportError:
        pass  # without the simulator the pack still loads; there is just nothing to run on
    else:
        register_sim_protocol(PROTOCOL, tabletop_environment)
    _registered = True
