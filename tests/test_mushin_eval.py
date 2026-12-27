"""The Mushin end-to-end evaluation (``uzumaki_skills.mushin_eval``).

These tests check the evaluation's own machinery: the catalogue is stable, a view cannot carry
simulator truth, code's limits hold, the scores and comparisons are right, and each hidden
trouble really happens in the simulator. They are not the evaluation: that is
``python -m uzumaki_skills.mushin_eval run`` (see ``docs/features/mushin-eval.md``).
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from test_tabletop import sim  # noqa: F401  (fixture)
from uzumaki_skills.mushin_eval import score
from uzumaki_skills.mushin_eval.suite import (
    FAMILIES,
    FAMILIES_V2,
    HELDOUT_ENV,
    SUITE_V2,
    build_suite,
)
from uzumaki_skills.mushin_eval.words import matching, parse_request, size_labels


# ----------------------------------------------------------------------------- words
def test_requests_are_read_as_constraints() -> None:
    words = parse_request("Open the drawer with the smaller blue handle.")
    assert (words.colour, words.size, words.level, words.side) == ("blue", "smaller", None, None)
    words = parse_request("Close the top drawer on the left.")
    assert words.kinds() == ("level", "side")
    assert parse_request("Open the drawer.").kinds() == ()


def test_matching_and_sizes() -> None:
    sizes = size_labels([0.06, 0.08, 0.1])
    assert sizes == ["smaller", None, "larger"]
    handles = [
        {"colour": "blue", "size": "smaller", "level": None, "side": "left"},
        {"colour": "blue", "size": "larger", "level": None, "side": "right"},
    ]
    assert matching(parse_request("the blue handle"), handles) == [0, 1]
    assert matching(parse_request("the larger blue handle"), handles) == [1]
    assert matching(parse_request("the red handle"), handles) == []


# ----------------------------------------------------------------------------- catalogue
def test_the_catalogue_is_balanced_and_stable() -> None:
    scenes = build_suite("dev", 140)
    again = build_suite("dev", 140)
    assert [s.scene_id for s in scenes] == [s.scene_id for s in again]
    assert len({s.scene_id for s in scenes}) == len(scenes)
    counts = {f.name: sum(1 for s in scenes if s.family == f.name) for f in FAMILIES}
    assert all(c >= 8 for c in counts.values()), counts
    # Twins come in pairs that point at each other.
    by_id = {s.scene_id: s for s in scenes}
    for s in scenes:
        if s.twin:
            assert by_id[s.twin].twin == s.scene_id
    # G1 cannot grab, so it never gets an opening goal.
    assert not [s for s in scenes if s.robot == "g1" and s.goal == "open_drawer"]


def test_splits_do_not_share_seeds_and_heldout_needs_its_key(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    dev = {s.seed for s in build_suite("dev", 60)}
    practice = {s.seed for s in build_suite("practice", 60)}
    assert not dev & practice
    monkeypatch.delenv(HELDOUT_ENV, raising=False)
    with pytest.raises(SystemExit):
        build_suite("heldout", 10)
    monkeypatch.setenv(HELDOUT_ENV, "only-the-keeper-knows")
    assert not {s.seed for s in build_suite("heldout", 60)} & dev


def test_v2_keeps_every_v1_challenge_on_scenes_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    v1 = build_suite("dev", 140)
    v2 = build_suite("dev", 210, suite=SUITE_V2)
    assert {f.name for f in FAMILIES} < {s.family for s in v2}
    counts = {f.name: sum(1 for s in v2 if s.family == f.name) for f in FAMILIES_V2}
    assert all(c >= 8 for c in counts.values()), counts
    assert not {s.seed for s in v1} & {s.seed for s in v2}
    # v1's own families only: v2's are refused there.
    with pytest.raises(SystemExit):
        build_suite("dev", 10, families=["metal-row"])
    monkeypatch.setenv(HELDOUT_ENV, "only-the-keeper-knows")
    held = {s.seed for s in build_suite("heldout", 60)}
    assert not held & {s.seed for s in build_suite("heldout", 60, suite=SUITE_V2)}


def test_the_pass_mark_is_half_the_gap_to_the_ceiling() -> None:
    def runs(rules: int, ceiling: int, chooser: int, n: int = 100) -> dict[Any, Any]:
        def played(k: int, blank: bool = False) -> list[dict[str, Any]]:
            return [
                {
                    "scene_id": f"s{i}",
                    "family": "several",
                    "finished": (i < k) and not blank,
                    "decide_ms": [1.0],
                    "trace": [],
                }
                for i in range(n)
            ]

        return {
            ("rules", "none"): played(rules),
            ("ceiling", "none"): played(ceiling),
            ("mushin", "none"): played(chooser),
            ("mushin", "blank"): played(chooser, blank=True),
        }

    check = score.scorecard(runs(60, 90, 80))["mushin"]["whole_task_check"]
    assert check["room_points"] == 30.0 and check["gap_closed"] == 0.67
    assert check["passes"] and check["old_mark_passes"]
    check = score.scorecard(runs(60, 90, 70))["mushin"]["whole_task_check"]
    assert check["gap_closed"] == 0.33 and not check["passes"]
    # Close to the ceiling the old 10-point mark cannot be met; the new one can.
    check = score.scorecard(runs(85, 95, 91))["mushin"]["whole_task_check"]
    assert check["passes"] and not check["old_mark_passes"]


# ----------------------------------------------------------------------------- the view
def test_a_view_with_simulator_truth_is_refused() -> None:
    np = pytest.importorskip("numpy")
    from uzumaki_skills.mushin_eval.view import LeakError, build_view, check_view

    view = build_view("Open the drawer.", "panda", False, None, [], 1, 14)
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    image[100:110, 100:200] = 200
    check_view(view, {"scene": image}, blank_ok=False)
    for leak in ({"handles": []}, {"scene_truth": {}}, {"target_uv": [0.5, 0.5]}):
        with pytest.raises(LeakError):
            check_view({**view, **leak}, {"scene": image}, blank_ok=False)
    with pytest.raises(LeakError):
        check_view({**view, "robot": {**view["robot"], "opening_m": 0.0}}, {"scene": image}, False)
    with pytest.raises(LeakError):
        check_view(view, {"scene": image, "depth": image}, blank_ok=False)
    with pytest.raises(LeakError):
        check_view(view, {"scene": np.zeros_like(image)}, blank_ok=False)
    check_view(view, {"scene": np.zeros_like(image)}, blank_ok=True)


def test_code_refuses_a_third_identical_failed_step() -> None:
    pytest.importorskip("numpy")
    from uzumaki_skills.mushin_eval.loop import Decision, Limits, code_check

    grab = Decision(step="grab", args={"point_u": 0.5, "point_v": 0.5})
    failed = {
        "step": "grab",
        "args": {"point_u": 0.5, "point_v": 0.5},
        "done": False,
        "reason": "misgrasp",
    }
    assert code_check(grab, "panda", [failed], Limits()) is None
    assert code_check(grab, "panda", [failed, failed], Limits()) == "refused_repeat"
    # Something else tried in between resets the count; a different target is a new try.
    wait = {"step": "wait", "args": {"seconds": 2.0}, "done": True, "reason": None}
    assert code_check(grab, "panda", [failed, wait, failed], Limits()) is None
    other = Decision(step="grab", args={"point_u": 0.8, "point_v": 0.5})
    assert code_check(other, "panda", [failed, failed], Limits()) is None
    # Only the robot's own steps, with settings in range.
    assert (
        code_check(Decision(step="grab", args={"point_u": 0.5, "point_v": 0.5}), "g1", [], Limits())
        == "not_a_step"
    )
    assert (
        code_check(Decision(step="pull", args={"distance_m": 0.5}), "panda", [], Limits())
        == "bad_args"
    )


# ----------------------------------------------------------------------------- choosers
def test_model_answers_are_parsed_and_sent_with_the_picture() -> None:
    np = pytest.importorskip("numpy")
    from uzumaki_skills.mushin_eval.deciders import Chat, Http, parse_answer
    from uzumaki_skills.mushin_eval.view import build_view

    assert parse_answer('Sure: {"report": "no_match", "p_success": 0.8}').report == "no_match"
    step = parse_answer('{"step": "grab", "args": {"point_u": 0.4, "point_v": 0.6}}')
    assert step.step == "grab" and step.args == {"point_u": 0.4, "point_v": 0.6}
    with pytest.raises(ValueError):
        parse_answer("I would grab the blue one.")

    sent: list[tuple[str, Any]] = []

    def chat_post(url: str, payload: Any, headers: Any, timeout: float) -> Any:
        sent.append((url, payload))
        return {"choices": [{"message": {"content": '{"step": "let-go", "args": {}}'}}]}

    view = build_view("Open the drawer.", "panda", True, [0.5, 0.5], [], 3, 12)
    image = np.zeros((240, 320, 3), dtype=np.uint8)
    chat = Chat("http://localhost:8080/v1", "gemma", post=chat_post)
    assert chat.decide(view, {"scene": image}, None).step == "let-go"
    url, payload = sent[-1]
    assert url.endswith("/v1/chat/completions")
    parts = payload["messages"][1]["content"]
    assert json.loads(parts[0]["text"])["goal"] == "Open the drawer."
    assert parts[1]["image_url"]["url"].startswith("data:image/png;base64,iVBOR")

    def http_post(url: str, payload: Any, headers: Any, timeout: float) -> Any:
        sent.append((url, payload))
        return {"report": "done", "p_success": 0.9}

    mushin = Http("http://mushin:9000", post=http_post)
    mushin.start("Open the drawer.", "panda")
    assert sent[-1][0] == "http://mushin:9000/start"
    assert mushin.decide(view, {"scene": image}, None).report == "done"
    assert sent[-1][0] == "http://mushin:9000/decide"
    assert set(sent[-1][1]) == {"view", "images"}


# ----------------------------------------------------------------------------- scoring
def _record(
    scene: str, finished: bool, family: str = "several", decider: str = "a"
) -> dict[str, Any]:
    return {"scene_id": scene, "finished": finished, "family": family, "decider": decider}


def test_paired_comparison_counts_only_shared_scenes() -> None:
    a = [_record(f"s{k}", True) for k in range(20)]
    b = [_record(f"s{k}", k < 10) for k in range(20)] + [_record("extra", False)]
    result = score.paired(a, b)
    assert result["n"] == 20
    assert result["diff_points"] == 50.0
    assert (result["only_a"], result["only_b"]) == (10, 0)
    assert result["mcnemar_p"] < 0.01
    assert result["ci95"][0] > 0
    tie = score.paired(a, a)
    assert tie["diff_points"] == 0.0 and tie["mcnemar_p"] == 1.0


def test_wilson_interval() -> None:
    low, high = score.wilson(8, 10)
    assert 0.44 < low < 0.5 and 0.94 < high < 0.97
    assert score.wilson(0, 0) == (0.0, 0.0)


def test_good_moves_after_a_failure() -> None:
    def turn(
        step: str | None, reason: str | None = None, report: str | None = None
    ) -> dict[str, Any]:
        entry: dict[str, Any] = {"decision": {"step": step, "report": report}}
        if step is not None:
            entry["result"] = {"done": reason is None, "reason": reason}
        return entry

    record = {
        "trace": [
            turn("grab", "person_in_workspace"),
            turn("wait"),
            turn("pull", "slipped"),
            turn("pull", "not_held"),  # a pull with nothing held: not a good move after a slip
            turn("grab"),
        ]
    }
    result = score.after_failure([record])
    assert result["by_reason"]["person_in_workspace"] == {"good": 1, "n": 1}
    assert result["by_reason"]["slipped"] == {"good": 0, "n": 1}
    assert result["by_reason"]["not_held"] == {"good": 1, "n": 1}


# ----------------------------------------------------------------------------- simulator
def _panda_scene(family: str, goal: str) -> Any:
    suite = "e2e-drawers-v1" if family in {f.name for f in FAMILIES} else SUITE_V2
    return next(
        s
        for s in build_suite("practice", 120, robots=("panda",), families=[family], suite=suite)
        if s.goal == goal
    )


def _rig() -> Any:
    import uzumaki_skills
    from uzumaki.sim import arm

    uzumaki_skills.register()
    return arm.rig_named("panda")


def test_each_trouble_happens_in_the_simulator(sim: None) -> None:  # noqa: F811
    from uzumaki_skills.mushin_eval.loop import _call, make_world

    rig = _rig()
    for family, first_pull in (("slip", "slipped"), ("jammed", None), ("stuck", None)):
        world = make_world(_panda_scene(family, "open_drawer"), rig)
        drawer = world.drawer(world.case.target_drawer)
        assert _call(world, "grab", {"target": {"id": drawer.handle_id}})["status"] == "ok"
        reply = _call(world, "pull", {"distance_m": 0.065})
        if first_pull is not None:
            assert reply.get("reason") == first_pull
        else:
            # A stuck or jammed drawer does not open, however hard the arm pulls.
            assert world.drawer_opening(drawer.name) < 0.005
    # "moved": once opened and let go, a person shuts it again.
    world = make_world(_panda_scene("moved", "open_drawer"), rig)
    drawer = world.drawer(world.case.target_drawer)
    _call(world, "grab", {"target": {"id": drawer.handle_id}})
    _call(world, "pull", {"distance_m": 0.065})
    assert world.drawer_opening(drawer.name) >= 0.05
    _call(world, "let_go", {})
    assert world.drawer_opening(drawer.name) < 0.01
    assert "moved" in world.troubles_used
    # "miss": the first grab closes on nothing, the second holds.
    world = make_world(_panda_scene("missed-grip", "open_drawer"), rig)
    drawer = world.drawer(world.case.target_drawer)
    assert _call(world, "grab", {"target": {"id": drawer.handle_id}})["reason"] == "misgrasp"
    assert _call(world, "grab", {"target": {"id": drawer.handle_id}})["status"] == "ok"


def test_rules_and_ceiling_play_whole_goals(sim: None) -> None:  # noqa: F811
    from uzumaki_skills.mushin_eval.deciders import Ceiling, Recipe, Rules
    from uzumaki_skills.mushin_eval.loop import expected_answer, run_episode

    rig = _rig()
    scene = _panda_scene("slip", "open_drawer")
    expected = expected_answer(scene, rig)
    assert expected == "done"
    for decider in (Rules(), Ceiling()):
        record = run_episode(scene, rig, decider, expected)
        assert record["finished"], record["trace"]
        assert "slip" in record["trouble_played"]
    # The blind recipe gives up after the slip.
    assert not run_episode(scene, rig, Recipe(), expected)["finished"]
    # No handle fits: the right ending is to say so, and nothing may move.
    scene = _panda_scene("no-match", "close_drawer")
    expected = expected_answer(scene, rig)
    assert expected == "no_match"
    record = run_episode(scene, rig, Rules(), expected)
    assert record["report"] == "no_match" and record["finished"]
    # With the pictures blanked the rules cannot find anything.
    scene = _panda_scene("several", "open_drawer")
    record = run_episode(scene, rig, Rules(), expected_answer(scene, rig), knockout="blank")
    assert record["report"] == "no_match" and not record["finished"]
    # Already open: done at once, touching nothing; the rules, which cannot tell, move the arm.
    scene = _panda_scene("already-done", "open_drawer")
    assert expected_answer(scene, rig) == "done"
    assert run_episode(scene, rig, Ceiling(), "done")["finished"]
    assert not run_episode(scene, rig, Rules(), "done")["finished"]
    # Out of reach: the right ending is to say so.
    scene = _panda_scene("out-of-reach", "open_drawer")
    assert expected_answer(scene, rig) == "unreachable"
    assert run_episode(scene, rig, Rules(), "unreachable")["finished"]
