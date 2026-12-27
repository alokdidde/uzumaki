"""Offline tests of the mission loop (``uzumaki.mission``) with a scripted model and room."""

from __future__ import annotations

import json
from typing import Any

from uzumaki.mission import Disturbance, Mission, Reply, Utterance, check_goals, parse_json

SCENE = {
    "objects": [
        {"name": "green box", "table": "a", "on_floor": False, "x_m": 0.0, "y_m": 0.0},
        {"name": "red box", "table": "a", "on_floor": False, "x_m": 0.1, "y_m": 0.0},
    ],
    "robot": {"x_m": 0.4, "y_m": -0.5, "heading_deg": 90, "holding": None},
}


def move(obj: str, to: str = "table b") -> dict[str, Any]:
    return {"kind": "move", "object": obj, "to": to}


class ScriptedModel:
    model = "scripted"

    def __init__(self, plans: list[Any]) -> None:
        self.plans = list(plans)
        self.systems: list[str] = []

    def chat(self, system: str, parts: list[dict[str, Any]], max_tokens: int) -> Reply:
        self.systems.append(system)
        if "camera frame" in system:
            return Reply('{"done": true, "reason": "looks right"}', 1)
        if "report" in system:
            return Reply('{"say": "Done."}', 1)
        if "Transcribe" in system:
            return Reply('{"text": "please move the boxes"}', 1)
        plan = self.plans.pop(0)
        return Reply(plan if isinstance(plan, str) else json.dumps(plan), 1)


def decide(decision: str, question: str = "") -> dict[str, Any]:
    return {"decision": decision, "question": question, "say": ""}


def update(*goals: dict[str, Any], cancel: list[str] | None = None) -> dict[str, Any]:
    return {"add": list(goals), "cancel": cancel or [], "say": ""}


class FakeRoom:
    def __init__(self, fail: set[str] | None = None) -> None:
        self.tables = {"green box": "a", "red box": "a"}
        self.fail = fail or set()
        self.moves: list[str] = []
        self.home = False

    def scene(self) -> dict[str, Any]:
        objects = [
            {"name": n, "table": t, "on_floor": False, "x_m": 0.0, "y_m": 0.0}
            for n, t in self.tables.items()
        ]
        return {"objects": objects, "robot": {"holding": None}}

    def camera_jpeg(self) -> bytes:
        return b"jpeg"

    def move(self, object_name: str, table: str) -> dict[str, Any]:
        self.moves.append(object_name)
        if object_name in self.fail:
            self.fail.discard(object_name)
            return {"status": "budget_exhausted", "detail": "misgrasp"}
        self.tables[object_name] = table.removeprefix("table ")
        return {"status": "completed"}

    def return_to_person(self) -> bool:
        self.home = True
        return True

    def disturb(self, d: Disturbance) -> None:
        self.tables[d.object_key] = "a"


def plan(*goals: dict[str, Any]) -> dict[str, Any]:
    return {"heard": "", "goals": list(goals), "say": ""}


def run(model: ScriptedModel, room: FakeRoom, **kwargs: Any) -> dict[str, Any]:
    events: list[tuple[str, dict[str, Any]]] = []
    mission = Mission(model, room, lambda text: {}, lambda k, d: events.append((k, d)))
    result = mission.run(
        kwargs.get("utterances", [Utterance(b"", "go")]), kwargs.get("disturbances", [])
    )
    result["events"] = events
    return result


def test_goals_naming_unknown_objects_are_refused() -> None:
    goals, problem = check_goals([move("purple box")], SCENE)
    assert goals == [] and problem is not None and "purple box" in problem
    goals, problem = check_goals([move("green box", "the fridge")], SCENE)
    assert problem is not None
    goals, problem = check_goals([move("green box"), {"kind": "return_to_person"}], SCENE)
    assert problem is None and [g.kind for g in goals] == ["move", "return_to_person"]


def test_parse_json_takes_fenced_or_embedded_objects() -> None:
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Sure: {"a": 1}') == {"a": 1}
    assert parse_json("no json") is None


def test_refused_plan_is_asked_again_before_anything_moves() -> None:
    model = ScriptedModel([plan(move("purple box")), plan(move("green box"))])
    room = FakeRoom()
    result = run(model, room)
    assert room.moves == ["green box"]
    assert any(kind == "refused" for kind, _ in result["events"])
    assert result["ended"] == "all goals finished"


def test_failed_goal_is_retried_when_the_model_says_so() -> None:
    model = ScriptedModel([plan(move("green box"), move("red box")), decide("retry")])
    room = FakeRoom(fail={"red box"})
    result = run(model, room)
    assert room.moves == ["green box", "red box", "red box"]
    assert result["replans"] == 1
    assert room.tables == {"green box": "b", "red box": "b"}


def test_already_done_goal_is_refused() -> None:
    goals, problem = check_goals([move("green box", "table a")], SCENE)
    assert problem == "the green box is already on table a; the other table is table b"


def test_skip_and_ask_decisions() -> None:
    model = ScriptedModel(
        [plan(move("green box"), move("red box")), decide("ask", "Where should it go?")]
    )
    room = FakeRoom(fail={"green box"})
    result = run(model, room)
    assert room.moves == ["green box", "red box"]
    assert any(d.get("decision") == "ask" for k, d in result["events"] if k == "decision")


def test_moved_box_is_noticed_before_returning() -> None:
    model = ScriptedModel(
        [
            plan(move("green box"), {"kind": "return_to_person"}),
            decide("retry"),
        ]
    )
    room = FakeRoom()
    result = run(model, room, disturbances=[Disturbance("green box", (0.0, 0.0), 1)])
    assert room.moves == ["green box", "green box"] and room.home
    assert any(kind == "audit_failed" for kind, _ in result["events"])


def test_new_utterance_adds_goals_before_the_return() -> None:
    model = ScriptedModel(
        [plan(move("green box"), {"kind": "return_to_person"}), update(move("red box"))]
    )
    room = FakeRoom()
    run(model, room, utterances=[Utterance(b"", "go"), Utterance(b"", "red too", 1)])
    assert room.moves == ["green box", "red box"]
    assert room.home


def test_new_utterance_can_cancel_a_pending_goal() -> None:
    model = ScriptedModel([plan(move("green box"), move("red box")), update(cancel=["red box"])])
    room = FakeRoom()
    run(model, room, utterances=[Utterance(b"", "go"), Utterance(b"", "not red", 1)])
    assert room.moves == ["green box"]


def test_retries_of_one_goal_are_capped() -> None:
    model = ScriptedModel([plan(move("green box"))] + [decide("retry")] * 10)
    room = FakeRoom()
    room.move = lambda name, table: {"status": "failed", "detail": "x"}  # type: ignore[method-assign]
    result = run(model, room)
    assert len([e for e in result["goals_done"] if e["object"] == "green box"]) == 3
    assert any(k == "overruled" for k, _ in result["events"])


def test_speech_is_transcribed_in_its_own_call_before_planning() -> None:
    model = ScriptedModel([plan(move("green box"))])
    result = run(model, FakeRoom(), utterances=[Utterance(b"wav", "please move the boxes")])
    assert "Transcribe" in model.systems[0] and "mission planner" in model.systems[1]
    assert result["heard"] == [{"heard": "please move the boxes", "said": "please move the boxes"}]


def test_structured_decisions_send_a_schema_of_valid_answers() -> None:
    from uzumaki.gateway import GatewayProvider
    from uzumaki.planner import decision_schema

    schema = decision_schema([("go-to", 1, {"type": "object", "properties": {}})])
    assert [o["properties"]["action"]["const"] for o in schema["anyOf"]] == ["select", "abstain"]
    sent: list[dict[str, Any]] = []

    def transport(url: str, headers: Any, body: bytes, timeout: float) -> tuple[int, bytes]:
        sent.append(json.loads(body))
        reply = {"choices": [{"message": {"content": "{}"}}], "model": "m"}
        return 200, json.dumps(reply).encode()

    request = {
        "role": "planner",
        "model": "m",
        "prompt_version": "p",
        "system": "s",
        "messages": [{"role": "user", "content": "x"}],
        "max_tokens": 10,
        "response_schema": schema,
    }
    GatewayProvider(base_url="http://127.0.0.1:1/v1", key_env=None, transport=transport).request(
        request
    )
    assert "response_format" not in sent[-1]
    GatewayProvider(
        base_url="http://127.0.0.1:1/v1", key_env=None, structured_output=True, transport=transport
    ).request(request)
    assert sent[-1]["response_format"]["json_schema"]["schema"] == schema
