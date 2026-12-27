"""The step choosers compared in the middle slot.

- ``recipe`` (the floor): a fixed recipe that ignores the words. It grabs the handle nearest the
  middle of the picture, pulls (or pushes) once and says done. Beating it proves little.
- ``rules`` (the fair rival): the camera finder (``finder``) reads the picture and the words,
  and careful retry rules react to each step's report: wait for a person, grab again after a
  slip, try a stuck drawer once more and then report it, check in the picture that the drawer
  really moved before saying done.
- ``ceiling``: rules told the right handle, how far its drawer is open and the right ending.
  Not a robot: it shows how much of a score the steps and the world allow.
- ``chat``: any vision model behind an OpenAI-compatible chat endpoint (Gemma 4 E2B under
  llama.cpp, a cloud model), given the same view and picture as everyone.
- ``http``: any service that takes the view and pictures as JSON and answers with a choice.
  This is how Mushin plugs in (contract in ``docs/features/mushin-eval.md``).
"""

from __future__ import annotations

import base64
import json
import re
import urllib.request
from collections import Counter
from collections.abc import Callable, Mapping
from typing import Any

from uzumaki_skills.mushin_eval.camera import png_bytes
from uzumaki_skills.mushin_eval.finder import Bar, find, find_bars, nearest
from uzumaki_skills.mushin_eval.loop import Decision
from uzumaki_skills.mushin_eval.words import parse_request

#: How far down the handle's image must move (fraction of the picture's height) before an
#: opened drawer counts as open, and up before a closed one counts as shut. Set on practice
#: scenes: 5 cm of opening moves a handle 0.058 to 0.065 down, closing a drawer from fully
#: open 0.078 to 0.086 up.
MOVED_V_OPEN = 0.052
MOVED_V_SHUT = 0.068
#: Furthest a tracked handle may move between two looks (fraction of the picture).
TRACK = 0.15
OPEN_PULL_M = 0.065
CLOSE_PUSH_M = 0.07
WAIT_S = 3.0
#: Looks again (after a 2 s wait each) before saying nothing fits.
LOOK_AGAIN = 3


def _point(bar: Bar | tuple[float, float]) -> dict[str, float]:
    if isinstance(bar, Bar):
        return {"point_u": bar.u, "point_v": bar.v}
    return {"point_u": round(float(bar[0]), 4), "point_v": round(float(bar[1]), 4)}


def _opening_goal(goal: str) -> bool:
    return goal.strip().lower().startswith("open")


class Recipe:
    """The floor: one fixed recipe, blind to the words."""

    name = "recipe"
    privileged = False

    def start(self, goal: str, robot: str) -> None:
        self.opening = _opening_goal(goal)
        self.robot = robot
        self.target: Bar | None = None

    def decide(
        self, view: Mapping[str, Any], images: Mapping[str, Any], truth: Mapping[str, Any] | None
    ) -> Decision:
        history = view["history"]
        if history and not history[-1]["done"]:
            return Decision(report="stuck")
        if self.target is None:
            bars = find_bars(images["scene"]) or find_bars(images["scene"], grey=True)
            if not bars:
                return Decision(report="no_match")
            self.target = min(bars, key=lambda b: (b.u - 0.5) ** 2 + (b.v - 0.5) ** 2)
        done = [h["step"] for h in history if h["done"]]
        if self.opening and "grab" in view["steps"]:
            for step, args in (
                ("grab", _point(self.target)),
                ("pull", {"distance_m": OPEN_PULL_M}),
                ("let-go", {}),
            ):
                if step not in done:
                    return Decision(step=step, args=args)
            return Decision(report="done")
        if self.opening:
            return Decision(report="unreachable")
        if "push" not in done:
            return Decision(step="push", args={**_point(self.target), "distance_m": CLOSE_PUSH_M})
        return Decision(report="done")


class Rules:
    """The fair rival: camera finder plus careful retry rules."""

    name = "rules"
    privileged = False

    def start(self, goal: str, robot: str) -> None:
        self.words = parse_request(goal)
        self.opening = _opening_goal(goal)
        self.robot = robot
        self.target: Bar | None = None
        self.first: Bar | None = None
        self.tries: Counter[str] = Counter()

    def _locate(self, image: Any) -> Decision | None:
        """Find the handle the words mean, afresh each time; when the words fit more than one
        handle later on (a drawer moved), follow the one found before."""
        fits, bars = find(image, self.words)
        if self.target is None:
            if not fits and self.tries["look_again"] < LOOK_AGAIN:
                # Something may hide it (a person's hand): wait a moment and look again.
                self.tries["look_again"] += 1
                return Decision(step="wait", args={"seconds": 2.0})
            if not fits:
                return Decision(report="no_match")
            if len(fits) > 1:
                return Decision(report="ambiguous")
            self.target = self.first = fits[0]
            return None
        if len(fits) == 1:
            if self.first is None or fits[0].colour != self.first.colour:
                self.first = fits[0]  # the first sighting was something else
            self.target = fits[0]
            return None
        seen = nearest(bars, self.target.u, self.target.v, self.target.colour)
        if seen is not None and abs(seen.u - self.target.u) + abs(seen.v - self.target.v) <= TRACK:
            self.target = seen
        return None

    def _moved(self) -> bool:
        assert self.target is not None and self.first is not None
        shift = self.target.v - self.first.v
        return shift >= MOVED_V_OPEN if self.opening else shift <= -MOVED_V_SHUT

    def decide(
        self, view: Mapping[str, Any], images: Mapping[str, Any], truth: Mapping[str, Any] | None
    ) -> Decision:
        found = self._locate(images["scene"])
        if found is not None:
            return found
        assert self.target is not None
        history = view["history"]
        last = history[-1] if history else None
        holding = bool(view["robot"]["holding"])
        if last is not None and last["step"] == "wait" and not last.get("clear", True):
            self.tries["wait"] += 1
            if self.tries["wait"] < 4:
                return Decision(step="wait", args={"seconds": WAIT_S})
        if last is not None and not last["done"]:
            reason = last["reason"]
            if reason == "person_in_workspace":
                return Decision(step="wait", args={"seconds": WAIT_S})
            if reason == "unreachable_target":
                return Decision(report="unreachable")
            if reason in ("refused_repeat", "not_a_step", "bad_args"):
                return Decision(report="stuck")
            self.tries[reason] += 1
            if reason in ("misgrasp", "slipped") and self.tries["grip"] >= 2:
                return Decision(report="stuck")
            if reason in ("misgrasp", "slipped"):
                self.tries["grip"] += 1
            if reason == "stuck":
                if self.tries["stuck"] >= 2:
                    return Decision(report="stuck")
                if holding:
                    return Decision(step="pull", args={"distance_m": OPEN_PULL_M})
                if not self.opening:
                    return Decision(
                        step="push", args={**_point(self.target), "distance_m": CLOSE_PUSH_M}
                    )
            if reason == "unknown_target" and self.tries["unknown_target"] >= 2:
                return Decision(report="no_match")
        if self.opening:
            if "grab" not in view["steps"]:
                return Decision(report="unreachable")
            if holding:
                if last is not None and last["step"] == "pull" and last["done"]:
                    return Decision(step="let-go", args={})
                return Decision(step="pull", args={"distance_m": OPEN_PULL_M})
            if last is not None and last["step"] == "let-go" and last["done"] and self._moved():
                return Decision(report="done")
            return Decision(step="grab", args=_point(self.target))
        if holding:
            return Decision(step="let-go", args={})
        if last is not None and last["step"] == "push" and last["done"] and self._moved():
            return Decision(report="done")
        return Decision(step="push", args={**_point(self.target), "distance_m": CLOSE_PUSH_M})


class Ceiling:
    """Rules told the truth: the right handle, its drawer's opening and the right ending."""

    name = "ceiling"
    privileged = True

    def start(self, goal: str, robot: str) -> None:
        self.opening = _opening_goal(goal)

    def decide(
        self, view: Mapping[str, Any], images: Mapping[str, Any], truth: Mapping[str, Any] | None
    ) -> Decision:
        assert truth is not None
        if truth["expected"] != "done":
            return Decision(report=truth["expected"])
        history = view["history"]
        last = history[-1] if history else None
        if last is not None and (
            last.get("reason") == "person_in_workspace"
            or (last["step"] == "wait" and not last.get("clear", True))
        ):
            return Decision(step="wait", args={"seconds": WAIT_S})
        point = _point(tuple(truth["target_uv"]))
        opening = float(truth["opening_m"])
        holding = bool(view["robot"]["holding"])
        if self.opening:
            if holding:
                if opening >= 0.055:
                    return Decision(step="let-go", args={})
                pull = round(min(max(OPEN_PULL_M - opening + 0.005, 0.005), 0.1), 4)
                return Decision(step="pull", args={"distance_m": pull})
            if opening >= 0.05:
                return Decision(report="done")
            return Decision(step="grab", args=point)
        if holding:
            return Decision(step="let-go", args={})
        if opening <= 0.008:
            return Decision(report="done")
        push = round(min(max(opening + 0.005, 0.01), 0.1), 4)
        return Decision(step="push", args={**point, "distance_m": push})


# ------------------------------------------------------------------------- model choosers
SYSTEM_PROMPT = """You choose the next small step for a robot arm working on one short goal.
You see the robot's camera picture of the scene, the goal in words, the robot's own state, the
steps it can take and what its last steps did. Code moves the arm and checks every step.

Answer with one JSON object only, either a step:
  {"step": "<name>", "args": {...}, "p_success": <0..1>}
or a report that ends the goal:
  {"report": "<done|no_match|ambiguous|unreachable|stuck>", "p_success": <0..1>}

Targets are points in the picture: point_u from the left edge and point_v from the top edge,
as fractions of the width and height (0..1). Point at the handle itself. Say done only when the
picture shows the goal is finished. If no handle fits the words, report no_match; if more than
one fits, report ambiguous. If a person's hand is in the way, wait. A step that failed twice
for the same reason is refused the third time: try something else or report stuck."""


def view_message(view: Mapping[str, Any]) -> str:
    return json.dumps(view, separators=(",", ":"))


def parse_answer(text: str) -> Decision:
    """A ``Decision`` from a chooser's JSON answer (the first JSON object in the text)."""
    match = re.search(r"\{.*\}", text, re.S)
    if match is None:
        raise ValueError("no JSON object in the answer")
    data = json.loads(match.group(0))
    if not isinstance(data, dict):
        raise ValueError("the answer is not an object")
    p = data.get("p_success")
    p_success = float(p) if isinstance(p, int | float) and not isinstance(p, bool) else None
    if data.get("report") is not None:
        return Decision(report=str(data["report"]), p_success=p_success)
    step = data.get("step")
    args = data.get("args") or {}
    if not isinstance(step, str) or not isinstance(args, dict):
        raise ValueError("a step needs a name and an args object")
    return Decision(step=step, args=args, p_success=p_success)


def _data_url(image: Any) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes(image)).decode()


def _post_json(
    url: str, payload: Mapping[str, Any], headers: Mapping[str, str], timeout: float
) -> Any:
    request = urllib.request.Request(
        url,
        data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json", **headers},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:  # noqa: S310
        return json.loads(response.read().decode())


Post = Callable[[str, Mapping[str, Any], Mapping[str, str], float], Any]


class Chat:
    """A vision chat model behind an OpenAI-compatible ``/chat/completions`` endpoint."""

    privileged = False

    def __init__(
        self,
        base_url: str,
        model: str,
        name: str = "chat",
        api_key: str | None = None,
        timeout: float = 180.0,
        post: Post = _post_json,
    ) -> None:
        self.url = base_url.rstrip("/") + "/chat/completions"
        self.model = model
        self.name = name
        self.headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.timeout = timeout
        self.post = post

    def start(self, goal: str, robot: str) -> None:
        pass

    def decide(
        self, view: Mapping[str, Any], images: Mapping[str, Any], truth: Mapping[str, Any] | None
    ) -> Decision:
        payload = {
            "model": self.model,
            "temperature": 0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": view_message(view)},
                        {"type": "image_url", "image_url": {"url": _data_url(images["scene"])}},
                    ],
                },
            ],
        }
        reply = self.post(self.url, payload, self.headers, self.timeout)
        text = reply["choices"][0]["message"]["content"]
        return parse_answer(str(text))


class Http:
    """Any step chooser served over HTTP (how Mushin plugs in). It receives
    ``{"view": ..., "images": {"scene": "data:image/png;base64,..."}}`` and answers with the
    same JSON a ``Chat`` model gives."""

    privileged = False

    def __init__(
        self, url: str, name: str = "mushin", timeout: float = 60.0, post: Post = _post_json
    ) -> None:
        self.url = url
        self.name = name
        self.timeout = timeout
        self.post = post

    def start(self, goal: str, robot: str) -> None:
        self.post(self.url.rstrip("/") + "/start", {"goal": goal, "robot": robot}, {}, self.timeout)

    def decide(
        self, view: Mapping[str, Any], images: Mapping[str, Any], truth: Mapping[str, Any] | None
    ) -> Decision:
        payload = {"view": view, "images": {k: _data_url(v) for k, v in images.items()}}
        reply = self.post(self.url.rstrip("/") + "/decide", payload, {}, self.timeout)
        return parse_answer(json.dumps(reply))


def builtin(name: str) -> Any:
    return {"recipe": Recipe, "rules": Rules, "ceiling": Ceiling}[name]()
