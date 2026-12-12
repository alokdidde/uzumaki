"""Task packs: what a task asks of a body and how success is judged.

A ``TaskPack`` bundles everything task-specific: the capabilities it needs on one effector, the
tools it uses and the capability behind each, the planner's ``TaskCard``, the capability specs the
generator may be asked for, and the episode runner with its independent evaluator. It never names
a robot; ``bind`` matches it to a ``BodyModel`` and fixes which effector it uses and which parts
each tool call claims. A pack runs on every body that has an effector with the capabilities it
requires, so ``pick-place`` runs on a single arm, either hand of a humanoid or a quadruped's jaw.

A pack that needs several effectors names roles instead: ``handover`` needs a ``giver`` and a
``taker``, two different effectors that can each reach and grasp. ``bind`` assigns one effector
per role (in the body's order unless given), and each tool claims the parts of the roles it uses,
so ``handover`` occupies both arms while ``pick`` occupies only the giver's.

Case sets belong to the embodiment, because what a robot can reach depends on its body
(``uzumaki.embodiments``); the pack's evaluator and outcome rules stay the same for all of them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from uzumaki.body import BodyError, BodyModel
from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
from uzumaki.evidence import DecisionSource
from uzumaki.fixture_env import FETCH_PROTOCOL, HANDOVER_PROTOCOL, PROTOCOL_TOOLS, TASK_PROTOCOL
from uzumaki.generator import (
    FETCH_BOX,
    FETCH_GENERATOR,
    HANDOVER_BOX,
    HANDOVER_GENERATOR,
    PICK_PLACE_GENERATOR,
    TRANSFER_BOX,
    CapabilitySpec,
    GeneratorCard,
)
from uzumaki.planner import FETCH_CARD, HANDOVER_CARD, PICK_PLACE_CARD, TaskCard


class TaskMismatch(BodyError):
    """The body cannot do what the task needs; the message says what is missing."""


@dataclass(frozen=True)
class TaskPack:
    name: str
    protocol: str
    about: str
    #: Capabilities one effector must have (an empty set: the task needs no effector).
    requires: frozenset[str]
    #: Tool name -> the capability it uses (``None``: it reads state and claims no part).
    tools: Mapping[str, str | None]
    tool_version: str
    card: TaskCard
    specs: tuple[CapabilitySpec, ...] = ()
    #: Further capabilities the body must have anywhere (for example locomote).
    also_requires: frozenset[str] = field(default_factory=frozenset)
    #: The pack's hand-authored skill set (``uzumaki.skillset/1.0``), relative to the repository.
    skill_set: str | None = None
    #: Role -> capabilities its effector must have, for packs that use several effectors (each
    #: role gets a different one); tool -> the roles it uses (default: every role).
    roles: Mapping[str, frozenset[str]] = field(default_factory=lambda: MappingProxyType({}))
    tool_roles: Mapping[str, tuple[str, ...]] = field(default_factory=lambda: MappingProxyType({}))
    #: What the skill generator is told about this task's world (``None``: the pack offers no
    #: generation). ``specs`` are the capabilities it may be asked to write.
    generator: GeneratorCard | None = None
    #: Default memory strategy of the pack's model planner (``uzumaki.memory``); ``--memory``
    #: and ``UZUMAKI_MEMORY`` override it. See docs/guides/choose-a-memory-strategy.md.
    memory: str = "ledger"

    def spec(self, skill_id: str | None = None) -> CapabilitySpec:
        """The capability spec named ``skill_id`` (default: the pack's first)."""
        for spec in self.specs:
            if skill_id is None or spec.skill_id == skill_id:
                return spec
        known = ", ".join(s.skill_id for s in self.specs) or "none"
        raise KeyError(f"task pack {self.name!r} has no capability {skill_id!r}; known: {known}")

    @property
    def tool_catalog(self) -> dict[str, str]:
        """The tool catalog the skill registry checks skill permissions against."""
        return {name: self.tool_version for name in self.tools}

    def bind(
        self,
        body: BodyModel,
        effector: str | None = None,
        effectors: Mapping[str, str] | None = None,
    ) -> TaskBinding:
        """Match this task to ``body``: pick the effector (or one per role, ``effectors``
        naming any of them) and fix each tool's part claims."""
        if self.roles:
            return self._bind_roles(body, dict(effectors or {}))
        candidates = body.effectors_with(self.requires) if self.requires else ()
        if self.requires:
            if effector is not None and effector not in candidates:
                raise TaskMismatch(
                    f"effector {effector!r} of {body.name!r} lacks {sorted(self.requires)}"
                )
            if not candidates:
                raise TaskMismatch(
                    f"{body.name!r} has no effector with {sorted(self.requires)} for {self.name!r}"
                )
            effector = effector or candidates[0]
        missing = sorted(c for c in self.also_requires if not body.provides(c))
        if missing:
            raise TaskMismatch(f"{body.name!r} lacks {missing} for {self.name!r}")
        claims: dict[str, frozenset[str]] = {}
        for tool, capability in self.tools.items():
            if capability is None:
                claims[tool] = frozenset()
            elif capability in ("reach", "grasp"):
                claims[tool] = body.claims("reach", effector) | body.claims("grasp", effector)
            else:
                claims[tool] = body.claims(capability)
        return TaskBinding(self, body, effector, MappingProxyType(claims))

    def _bind_roles(self, body: BodyModel, chosen: dict[str, str]) -> TaskBinding:
        assigned: dict[str, str] = {}
        for role, needs in self.roles.items():
            candidates = body.effectors_with(needs)
            effector = chosen.get(role)
            if effector is None:
                taken = set(assigned.values()) | set(chosen.values())
                effector = next((e for e in candidates if e not in taken), None)
            if effector is None or effector not in candidates:
                raise TaskMismatch(
                    f"{body.name!r} has no free effector with {sorted(needs)} for role {role!r}"
                    f" of {self.name!r}"
                )
            if effector in assigned.values():
                raise TaskMismatch(f"roles of {self.name!r} need different effectors")
            assigned[role] = effector
        claims: dict[str, frozenset[str]] = {}
        for tool, capability in self.tools.items():
            if capability is None:
                claims[tool] = frozenset()
            elif capability in ("reach", "grasp"):
                parts: frozenset[str] = frozenset()
                for role in self.tool_roles.get(tool, tuple(self.roles)):
                    parts |= body.claims("reach", assigned[role])
                    parts |= body.claims("grasp", assigned[role])
                claims[tool] = parts
            else:
                claims[tool] = body.claims(capability)
        first = next(iter(assigned.values()))
        return TaskBinding(self, body, first, MappingProxyType(claims), MappingProxyType(assigned))


@dataclass(frozen=True)
class TaskBinding:
    """A task pack matched to one body: the effector it uses (the first role's, for a pack with
    roles), the effector of each role, and the parts each tool claims."""

    task: TaskPack
    body: BodyModel
    effector: str | None
    claims: Mapping[str, frozenset[str]]
    roles: Mapping[str, str] = field(default_factory=lambda: MappingProxyType({}))

    def robot_card(self, notes: str = "") -> dict[str, Any]:
        """What the skill generator is told about the body: its name and configuration, the
        effector of each role, each effector's kind and capabilities, and the parts each tool
        moves. Data only; the adapter, not the program, enforces the body's limits."""
        body = self.body
        used: dict[str, str] = dict(self.roles)
        if not used and self.effector is not None:
            used["effector"] = self.effector
        effectors = {}
        for effector in body.effectors:
            if effector.name in used.values():
                effectors[effector.name] = {
                    "kind": effector.kind,
                    "on": effector.part,
                    "capabilities": sorted(
                        c.name for c in body.capabilities if c.effector == effector.name
                    ),
                }
        card: dict[str, Any] = {
            "name": body.name,
            "configuration": body.configuration or "custom",
            "roles": used,
            "effectors": effectors,
            "capabilities": sorted({c.name for c in body.capabilities}),
            "tool_moves": {tool: sorted(parts) for tool, parts in self.claims.items()},
        }
        if notes:
            card["notes"] = notes
        return card


#: Rigid-object pick-and-place on a tabletop (protocol ``pick-place-v1``): ``pick`` and
#: ``place`` reach and grasp with one effector, ``observe`` reads state, ``abort`` stops.
PICK_PLACE = TaskPack(
    name="pick-place",
    protocol=TASK_PROTOCOL,
    about="move a box to a target pose on a tabletop and release it",
    requires=frozenset({"reach", "grasp"}),
    tools=MappingProxyType({"observe": None, "pick": "grasp", "place": "grasp", "abort": "stop"}),
    tool_version=PICK_PLACE_V1_TOOL_VERSION,
    card=PICK_PLACE_CARD,
    specs=(TRANSFER_BOX,),
    skill_set="tests/fixtures/skills_pick_place_v1.json",
    generator=PICK_PLACE_GENERATOR,
)

_REACH_GRASP = frozenset({"reach", "grasp"})
#: Two-effector handover (protocol ``handover-v1``): the giver picks the object, ``handover``
#: passes it to the taker (both arms), and the taker places it.
HANDOVER = TaskPack(
    name="handover",
    protocol=HANDOVER_PROTOCOL,
    about="pick an object with one effector, hand it to another, place it at a target pose",
    requires=frozenset(),
    tools=MappingProxyType(
        {"observe": None, "pick": "grasp", "handover": "grasp", "place": "grasp", "abort": "stop"}
    ),
    tool_version=PICK_PLACE_V1_TOOL_VERSION,
    card=HANDOVER_CARD,
    specs=(HANDOVER_BOX,),
    generator=HANDOVER_GENERATOR,
    skill_set="tests/fixtures/skills_handover_v1.json",
    roles=MappingProxyType({"giver": _REACH_GRASP, "taker": _REACH_GRASP}),
    tool_roles=MappingProxyType(
        {"pick": ("giver",), "handover": ("giver", "taker"), "place": ("taker",)}
    ),
)

#: Mobile pick-and-place across two tables (protocol ``fetch-v1``): ``go_to`` moves the body
#: (any part that locomotes) until a point is within reach, then one effector picks and places.
FETCH = TaskPack(
    name="fetch",
    protocol=FETCH_PROTOCOL,
    about="fetch a box from one table and place it at a target pose on another",
    requires=frozenset({"reach", "grasp"}),
    tools=MappingProxyType(
        {
            "observe": None,
            "go_to": "locomote",
            "pick": "grasp",
            "place": "grasp",
            "abort": "stop",
        }
    ),
    tool_version=PICK_PLACE_V1_TOOL_VERSION,
    card=FETCH_CARD,
    specs=(FETCH_BOX,),
    generator=FETCH_GENERATOR,
    also_requires=frozenset({"locomote"}),
    skill_set="tests/fixtures/skills_fetch_v1.json",
)

_TASKS: dict[str, TaskPack] = {
    PICK_PLACE.name: PICK_PLACE,
    HANDOVER.name: HANDOVER,
    FETCH.name: FETCH,
}
#: Every known task pack, built-in and registered (read-only view; see ``register_task``).
TASKS: Mapping[str, TaskPack] = MappingProxyType(_TASKS)


def register_task(
    pack: TaskPack,
    *,
    replace: bool = False,
    rule_selector: tuple[str, Callable[[], DecisionSource]] | None = None,
) -> TaskPack:
    """Add a task pack from outside the core (a plugin module, see ``uzumaki.plugins``).

    A pack on a new protocol also registers that protocol with the driver
    (``uzumaki.baseline.register_protocol``): its tools are the pack's, the observation fields a
    selector sees are the planner card's, and ``rule_selector`` (``(id, factory)``) is the
    selector of baseline runs; without one, baseline runs abstain. Refuses a name that is taken
    unless ``replace``; a built-in pack is never replaced."""
    if not isinstance(pack, TaskPack):
        raise TypeError("register_task needs a TaskPack")
    if pack.name in _TASKS and (not replace or pack.name in _BUILT_IN_TASKS):
        raise ValueError(f"task pack {pack.name!r} is already registered")
    if pack.generator is not None:
        for spec in pack.specs:
            pack.generator.system_prompt(spec.tools)  # every permitted tool is described
            if spec.protocol != pack.protocol:
                raise ValueError(f"capability {spec.skill_id!r} does not serve {pack.protocol!r}")
    from uzumaki.baseline import NO_RULE_SELECTOR_ID, AbstainingSelector, register_protocol

    selector_id, selector = rule_selector or (NO_RULE_SELECTOR_ID, AbstainingSelector)
    if pack.protocol not in PROTOCOL_TOOLS or rule_selector is not None:
        register_protocol(
            pack.protocol,
            tools=tuple(pack.tools),
            decision_fields=pack.card.observation_fields,
            selector_id=selector_id,
            selector=selector,
        )
    _TASKS[pack.name] = pack
    return pack


_BUILT_IN_TASKS = frozenset(_TASKS)


def default_memory(protocol: str) -> str:
    """The default memory strategy of the task pack that runs ``protocol`` (none if no pack)."""
    for pack in TASKS.values():
        if pack.protocol == protocol:
            return pack.memory
    return "none"


def task_pack(name: str) -> TaskPack:
    pack = TASKS.get(name)
    if pack is None:
        from uzumaki.plugins import load_plugins

        load_plugins()
        pack = TASKS.get(name)
    if pack is None:
        raise KeyError(f"unknown task pack {name!r}; known: {', '.join(sorted(TASKS))}")
    return pack
