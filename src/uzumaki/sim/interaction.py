"""Robot-independent tools for looking, asking and waiting, for any ``SimWorld``.

These three tools move nothing in the scene, so they belong to the harness rather than to a skill
library: any protocol may declare them, and the core skill bodies ``look-again@1``, ``ask@1`` and
``wait@1`` (``uzumaki.baseline``) call them.

- ``look``: the arm moves its camera close over the estimated object position and holds still.
  From then on the world's pose estimate is the close one (``estimate_quality: fine``).
- ``ask``: the person is asked what one unclear part of the request means (``about``). The answer
  comes from the world (``answer_for``); a question about something that is not unclear gets no
  answer.
- ``wait``: hold still for up to ``seconds`` until the workspace is clear (``workspace_clear``),
  for example until a person's hand has moved away.

A world that mixes ``InteractionTools`` in before ``SimWorld`` provides the three hooks
``answer_for``, ``workspace_clear`` and ``on_answer``; the defaults have nothing unclear and nothing
in the way.
"""

from __future__ import annotations

import math
from typing import Any

#: Camera height above the tabletop for a close look (metres), and how long it holds still.
LOOK_HEIGHTS_M = (0.12, 0.10, 0.08, 0.14, 0.06)
LOOK_HOLD_S = 0.4
LOOK_MOVE_S = 0.8
#: Answering takes this long (a person replying), and a wait is checked this often.
ASK_MS = 1500
WAIT_STEP_MS = 100
MAX_WAIT_S = 5.0
#: What a question may be about.
ASK_TOPICS = ("target", "object", "goal")


class InteractionTools:
    """Mixin for a ``SimWorld`` subclass: ``look``, ``ask`` and ``wait`` tool handlers."""

    looked_closely = False

    # Hooks a world overrides.
    def answer_for(self, about: str) -> Any:
        """The person's answer about ``about``, or ``None`` if that is not unclear."""
        return None

    def on_answer(self, about: str, answer: Any) -> None:
        """Record that the person answered (the observation may now show it)."""

    def workspace_clear(self) -> bool:
        """Whether nothing (such as a person's hand) is in the way of the task."""
        return True

    # Tools.
    def interaction_handlers(self) -> dict[str, Any]:
        return {"look": self.look, "ask": self.ask, "wait": self.wait}

    def look(self, args: dict[str, Any]) -> dict[str, Any]:
        world: Any = self
        reason, context = world._admission(args, ())
        estimate = world._estimated_xy() if reason is None else None
        pose = None
        if reason is None and estimate is not None:
            sync = getattr(world, "_sync_kinematics", None)
            if sync is not None:
                sync()
            x, y = estimate
            yaw = math.atan2(y - world.kin.base_xy[1], x - world.kin.base_xy[0])
            for height in LOOK_HEIGHTS_M:
                for turn in (0.5, 0.0, -0.5, 1.0):
                    pose = world.kin.solve((x, y, height), yaw + turn * math.pi)
                    if pose is not None and world.kin.collision_free(pose):
                        break
                    pose = None
                if pose is not None:
                    break
        if reason is None and pose is None:
            reason = "unreachable_target"
        world._log("look", reason, context)
        if reason is not None:
            return _reply(world, "rejected", reason=reason)
        if world.held:
            world._move(pose, LOOK_MOVE_S)
        else:
            world._move(world.kin.ready_toward(pose), LOOK_MOVE_S)
            world._move(pose, LOOK_MOVE_S)
        world._hold(LOOK_HOLD_S)
        world._move(world.kin.ready_toward(pose), LOOK_MOVE_S)
        self.looked_closely = True
        world._last_result = "looked"
        return _reply(world, "ok", looked=True)

    def ask(self, args: dict[str, Any]) -> dict[str, Any]:
        world: Any = self
        about = args.get("about")
        rest = {k: v for k, v in args.items() if k != "about"}
        reason, context = world._admission(rest, ())
        if reason is None and about not in ASK_TOPICS:
            reason = "malformed_arguments"
        world._log("ask", reason, context)
        if reason is not None:
            return _reply(world, "rejected", reason=reason)
        world._idle(ASK_MS)
        answer = self.answer_for(str(about))
        if answer is None:
            world._last_result = "no_answer"
            return _reply(world, "ok", answered=False)
        self.on_answer(str(about), answer)
        world._last_result = "answered"
        return _reply(world, "ok", answered=True, answer=answer)

    def wait(self, args: dict[str, Any]) -> dict[str, Any]:
        world: Any = self
        seconds = args.get("seconds")
        rest = {k: v for k, v in args.items() if k != "seconds"}
        reason, context = world._admission(rest, ())
        if not isinstance(seconds, int | float) or not 0 < seconds <= MAX_WAIT_S:
            reason = reason or "malformed_arguments"
        world._log("wait", reason, context)
        if reason is not None:
            return _reply(world, "rejected", reason=reason)
        assert isinstance(seconds, int | float)
        waited = 0
        while waited < seconds * 1000 and not self.workspace_clear():
            world._hold(WAIT_STEP_MS / 1000)
            waited += WAIT_STEP_MS
        clear = self.workspace_clear()
        world._last_result = "clear" if clear else "still_blocked"
        return _reply(world, "ok", clear=clear, waited_ms=waited)


def _reply(world: Any, status: str, **fields: Any) -> dict[str, Any]:
    reply: dict[str, Any] = world._reply(status, **fields)
    return reply
