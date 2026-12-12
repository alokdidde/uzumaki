"""Scripted generator answers for offline tests: a realistic first draft and two repairs.

``STALE_PLACE`` places with the observation it picked with, which is stale by then. ``NO_RESUME``
observes again before placing but always picks first, so a retry while holding is rejected.
``TRANSFER`` handles both and maps rejections to protocol diagnostics.
"""

import json
from typing import Any

STALE_PLACE = """
def run(tools, payload):
    obs = payload["observation"]
    est = obs["object_pose_estimate"]
    target = obs["target_pose"]
    picked = tools.call("pick", {
        "observation_id": obs["observation_id"], "x_m": est["x_m"], "y_m": est["y_m"],
        "yaw_deg": est["yaw_deg"], "grasp_height_m": target["z_m"],
    })["result"]
    if not picked.get("held"):
        return {"outputs": {"released": False}, "failure": "misgrasp"}
    placed = tools.call("place", {
        "observation_id": obs["observation_id"], "x_m": target["x_m"], "y_m": target["y_m"],
        "z_m": target["z_m"], "yaw_deg": target["yaw_deg"], "approach": "vertical",
    })["result"]
    if placed["status"] != "ok":
        return {"outputs": {"released": False}, "failure": "placement_failure"}
    return {"outputs": {"released": True}, "failure": None}
"""

NO_RESUME = """
def run(tools, payload):
    obs = payload["observation"]
    est = obs["object_pose_estimate"]
    picked = tools.call("pick", {
        "observation_id": obs["observation_id"], "x_m": est["x_m"], "y_m": est["y_m"],
        "yaw_deg": est["yaw_deg"], "grasp_height_m": obs["target_pose"]["z_m"],
    })["result"]
    if picked["status"] == "rejected":
        return {"outputs": {"released": False}, "failure": "tool_rejected"}
    if not picked.get("held"):
        return {"outputs": {"released": False}, "failure": "misgrasp"}
    seen = tools.call("observe", {})["result"]
    if seen["status"] != "ok":
        return {"outputs": {"released": False}, "failure": "missing_observation"}
    fresh = seen["observation"]
    target = fresh["target_pose"]
    placed = tools.call("place", {
        "observation_id": fresh["observation_id"], "x_m": target["x_m"], "y_m": target["y_m"],
        "z_m": target["z_m"], "yaw_deg": target["yaw_deg"], "approach": "vertical",
    })["result"]
    if placed["status"] == "rejected" and placed.get("reason") == "unreachable_target":
        return {"outputs": {"released": False}, "failure": "unreachable_target"}
    if placed["status"] != "ok":
        return {"outputs": {"released": False}, "failure": "placement_failure"}
    return {"outputs": {"released": True}, "failure": None}
"""

TRANSFER = '''
"""Pick the box (unless already held), observe again, place it at the target."""

FAILED = {"released": False}


def diagnose(reply, default):
    if reply.get("reason") == "unreachable_target":
        return "unreachable_target"
    return "tool_rejected" if reply["status"] == "rejected" else default


def run(tools, payload):
    obs = payload["observation"]
    if obs["gripper_state"] != "holding":
        est = obs["object_pose_estimate"]
        picked = tools.call("pick", {
            "observation_id": obs["observation_id"], "x_m": est["x_m"], "y_m": est["y_m"],
            "yaw_deg": est["yaw_deg"], "grasp_height_m": obs["target_pose"]["z_m"],
        })["result"]
        if not picked.get("held"):
            return {"outputs": FAILED, "failure": diagnose(picked, "misgrasp")}
        seen = tools.call("observe", {})["result"]
        if seen["status"] != "ok":
            return {"outputs": FAILED, "failure": "missing_observation"}
        obs = seen["observation"]
    target = obs["target_pose"]
    placed = tools.call("place", {
        "observation_id": obs["observation_id"], "x_m": target["x_m"], "y_m": target["y_m"],
        "z_m": target["z_m"], "yaw_deg": target["yaw_deg"], "approach": "vertical",
    })["result"]
    if placed["status"] != "ok":
        return {"outputs": FAILED, "failure": diagnose(placed, "placement_failure")}
    return {"outputs": {"released": True}, "failure": None}
'''

#: Claims success without acting: the evaluator must not accept it.
CLAIMS_ONLY = """
def run(tools, payload):
    return {"outputs": {"released": True}, "failure": None}
"""

#: Tries to read files and import modules: rejected by static checks, never run.
ESCAPE = """
import os


def run(tools, payload):
    return {"outputs": {"released": open("/etc/passwd").read() != ""}, "failure": None}
"""


def fenced(program: str) -> str:
    return "Here is the program.\n```python\n" + program.strip("\n") + "\n```\n"


def answer(program: str) -> dict[str, Any]:
    return {
        "text": fenced(program),
        "usage": {"input_tokens": 2400, "output_tokens": 600},
        "latency_ms": 9,
    }


class ScriptedGenerator:
    """A provider that answers generator requests from a fixed list of programs."""

    def __init__(self, programs: list[Any]) -> None:
        self.programs = list(programs)
        self.requests: list[dict[str, Any]] = []

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        item = self.programs.pop(0)
        if isinstance(item, Exception):
            raise item
        if isinstance(item, dict):
            return item
        return answer(item)


class DemoModel:
    """Both roles of one model for the end-to-end demo: the planner selects the generated
    capability (``skill_id``, default ``transfer-box``) when it is offered and otherwise
    abstains; the generator answers from ``programs``."""

    def __init__(self, programs: list[Any], skill_id: str = "transfer-box") -> None:
        self.generator = ScriptedGenerator(programs)
        self.skill_id = skill_id
        self.requests: list[dict[str, Any]] = []

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        self.requests.append(request)
        if request["role"] == "generator":
            return self.generator.request(request)
        content = request["messages"][0]["content"]
        context = json.loads(content.split("```json\n", 1)[1].rsplit("\n```", 1)[0])
        offered = {card["skill_id"]: card for card in context["eligible_skills"]}
        if self.skill_id in offered:
            card = offered[self.skill_id]
            decision = {
                "action": "select",
                "skill_id": self.skill_id,
                "skill_version": card["skill_version"],
                "parameters": {},
                "reason": f"{self.skill_id} moves the box to the target",
            }
        else:
            decision = {"action": "abstain", "reason": "no listed skill can move the box"}
        return {
            "text": json.dumps(decision),
            "usage": {"input_tokens": 900, "output_tokens": 40},
            "latency_ms": 5,
        }


#: ``handover-box`` (``handover-v1``): pick with the giver unless something is held, hand over
#: while the giver holds it, then place with the taker; observes again after every move.
HANDOVER = '''
"""Pick with the giver, hand over to the taker, place at the target."""

FAILED = {"released": False}


def diagnose(reply, default):
    if reply.get("reason") == "unreachable_target":
        return "unreachable_target"
    return "tool_rejected" if reply["status"] == "rejected" else default


def fresh(tools):
    seen = tools.call("observe", {})["result"]
    return seen["observation"] if seen["status"] == "ok" else None


def run(tools, payload):
    obs = payload["observation"]
    if obs.get("holder") is None:
        est = obs["object_pose_estimate"]
        picked = tools.call("pick", {
            "observation_id": obs["observation_id"], "x_m": est["x_m"], "y_m": est["y_m"],
            "yaw_deg": est["yaw_deg"], "grasp_height_m": obs["target_pose"]["z_m"],
        })["result"]
        if not picked.get("held"):
            return {"outputs": FAILED, "failure": diagnose(picked, "misgrasp")}
        obs = fresh(tools)
        if obs is None:
            return {"outputs": FAILED, "failure": "missing_observation"}
    if obs.get("holder") == "giver":
        passed = tools.call("handover", {"observation_id": obs["observation_id"]})["result"]
        if passed.get("holder") != "taker":
            return {"outputs": FAILED, "failure": diagnose(passed, "misgrasp")}
        obs = fresh(tools)
        if obs is None:
            return {"outputs": FAILED, "failure": "missing_observation"}
    target = obs["target_pose"]
    placed = tools.call("place", {
        "observation_id": obs["observation_id"], "x_m": target["x_m"], "y_m": target["y_m"],
        "z_m": target["z_m"], "yaw_deg": target["yaw_deg"], "approach": "vertical",
    })["result"]
    if placed["status"] != "ok":
        return {"outputs": FAILED, "failure": diagnose(placed, "placement_failure")}
    return {"outputs": {"released": True}, "failure": None}
'''

#: ``fetch-box`` (``fetch-v1``): go to the box unless it is within reach, pick it, go to the
#: target unless it is within reach, place it; observes again after every move.
FETCH = '''
"""Go to the box, pick it, go to the target, place it."""

FAILED = {"released": False}


def diagnose(reply, default):
    if reply.get("reason") == "unreachable_target":
        return "unreachable_target"
    return "tool_rejected" if reply["status"] == "rejected" else default


def fresh(tools):
    seen = tools.call("observe", {})["result"]
    return seen["observation"] if seen["status"] == "ok" else None


def go(tools, obs, pose):
    moved = tools.call("go_to", {
        "observation_id": obs["observation_id"], "x_m": pose["x_m"], "y_m": pose["y_m"],
    })["result"]
    if moved["status"] != "ok":
        return None, diagnose(moved, "placement_failure")
    obs = fresh(tools)
    return obs, None if obs is not None else "missing_observation"


def run(tools, payload):
    obs = payload["observation"]
    if obs["gripper_state"] != "holding":
        if not obs["within_reach"]["object"]:
            obs, failure = go(tools, obs, obs["object_pose_estimate"])
            if failure:
                return {"outputs": FAILED, "failure": failure}
        est = obs["object_pose_estimate"]
        picked = tools.call("pick", {
            "observation_id": obs["observation_id"], "x_m": est["x_m"], "y_m": est["y_m"],
            "yaw_deg": est["yaw_deg"], "grasp_height_m": obs["target_pose"]["z_m"],
        })["result"]
        if not picked.get("held"):
            return {"outputs": FAILED, "failure": diagnose(picked, "misgrasp")}
        obs = fresh(tools)
        if obs is None:
            return {"outputs": FAILED, "failure": "missing_observation"}
    if not obs["within_reach"]["target"]:
        obs, failure = go(tools, obs, obs["target_pose"])
        if failure:
            return {"outputs": FAILED, "failure": failure}
    target = obs["target_pose"]
    placed = tools.call("place", {
        "observation_id": obs["observation_id"], "x_m": target["x_m"], "y_m": target["y_m"],
        "z_m": target["z_m"], "yaw_deg": target["yaw_deg"], "approach": "vertical",
    })["result"]
    if placed["status"] != "ok":
        return {"outputs": FAILED, "failure": diagnose(placed, "placement_failure")}
    return {"outputs": {"released": True}, "failure": None}
'''

#: The program that solves each built-in task pack's capability.
SOLUTIONS = {"pick-place": TRANSFER, "handover": HANDOVER, "fetch": FETCH}
