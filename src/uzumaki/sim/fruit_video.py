"""The explained video of a fruit fetch (``uzumaki.sim.fruit_fetch --video``).

The camera-only video (``uzumaki.sim.camera_video``) with what is new here: every object the
robot's eyes named, outlined with its name in the camera panel (the wanted one in green); the
request and the planner's form; the decision model's latest answer; and what the simulator still
gives the robot.
"""

from __future__ import annotations

import json
import textwrap
from typing import Any

import cv2
import numpy as np

from uzumaki.sim.camera_compare import STILL_GIVEN
from uzumaki.sim.camera_video import (
    GREEN,
    GREY,
    OVERVIEW,
    PANEL,
    RED,
    WHITE,
    CameraVideo,
    LookPanels,
    _text,
)

YELLOW = (60, 220, 240)


class FruitPanels(LookPanels):
    def _camera(self, look: Any, mount: Any, name: str) -> Any:
        canvas = super()._camera(look, mount, name)
        scale = PANEL[0] / look.frame.colour.shape[1]
        wanted = None
        for item in look.notes.get("named", []):
            x0, y0, x1, y1 = (int(v * scale) for v in item["pixel_box"])
            chosen = (
                look.chosen is not None
                and abs(item["x_m"] - look.chosen.x_m) < 0.002
                and abs(item["y_m"] - look.chosen.y_m) < 0.002
            )
            colour = GREEN if chosen else YELLOW
            cv2.rectangle(canvas, (x0, y0), (x1, y1), colour, 1)
            _text(canvas, item["name"] or "?", (x0, max(y1 + 14, 60)), 0.42, colour)
            if chosen:
                wanted = item["name"]
        timing = (
            f"YOLOE {look.notes.get('grounding_s', 0):.1f} s + Gemma names"
            f" {look.notes.get('naming_s', 0):.1f} s (CPU)"
        )
        _text(canvas, timing, (10, 340), 0.45, GREY)
        if wanted is None and look.notes.get("named"):
            _text(canvas, "wanted object not among these", (380, 340), 0.45, RED)
        return canvas


class FruitVideo(CameraVideo):
    def _look_panels(self) -> LookPanels | None:
        world = self.world
        if not world.looks:
            return None
        index = len(world.looks) - 1
        for i in range(index, -1, -1):
            if world.looks[i].chosen is not None:
                index = i
                break
        if index not in self._panels:
            look = world.looks[index]
            mount = next(m for m in world.mounts.values() if m.name == look.camera)
            self._panels[index] = FruitPanels(look, mount, self.truth)
        return self._panels[index]

    def compose(self, overview: Any) -> Any:
        frame: Any = super().compose(overview)
        world = self.world
        # Title over the camera-only one.
        frame[0:32, : OVERVIEW[0]] = 12
        _text(frame, f"TidyBot fetches by name: \"{getattr(world, 'request', '')}\"", (16, 26),
              0.7, WHITE, 2)  # fmt: skip
        # Planner form and latest decision, top right of the overview.
        x0, y0 = 16, 96
        form = getattr(world, "plan", None)
        if form:
            steps = ", ".join(f"{s['skill']} {s['what']}" for s in form.get("steps", []))
            _text(frame, "Plan (Gemma 4 E2B, planning model, filled-in form):", (x0, y0), 0.5,
                  YELLOW)  # fmt: skip
            _text(frame, f"object = \"{form['object']}\"  ->  the words the eyes search for",
                  (x0, y0 + 22), 0.5)  # fmt: skip
            for i, line in enumerate(textwrap.wrap(f"steps: {steps}", 95)[:2]):
                _text(frame, line, (x0, y0 + 44 + 20 * i), 0.45)
        decision = getattr(world, "last_decision", None)
        if decision:
            answer = decision.get("answer", "")
            try:
                parsed = json.loads(answer)
                answer = json.dumps(parsed, separators=(", ", ": "))
            except ValueError:
                pass
            _text(frame, f"Latest decision (Gemma 4 E2B, decision model, {decision['seconds']} s"
                  " on CPU):", (x0, y0 + 96), 0.5, YELLOW)  # fmt: skip
            for i, line in enumerate(textwrap.wrap(answer, 100)[:3]):
                _text(frame, line, (x0, y0 + 118 + 20 * i), 0.42)
        return frame

    def _numbers(self, frame: Any) -> None:
        super()._numbers(frame)
        frame[1030:1080, : OVERVIEW[0]] = 12
        _text(frame, "Still given by the simulator: " + "; ".join(STILL_GIVEN[:2]), (16, 1048),
              0.45, RED)  # fmt: skip
        _text(frame, "   and " + "; ".join(STILL_GIVEN[2:]) + ". Which fruit is which: never.",
              (16, 1070), 0.45, RED)  # fmt: skip


__all__ = ["FruitVideo", "GREY", "np"]
