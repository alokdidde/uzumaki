"""The report a person reads: ``report.md`` beside ``results.jsonl`` and ``summary.json``."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from uzumaki_skills.mushin_eval.suite import FAMILIES_V2, SUITE

OUTCOME_WORDS = {
    "finished": "finished right",
    "wrong_drawer": "moved a drawer it should not have",
    "collision": "touched something it must not",
    "false_done": "said done when it was not",
    "gave_up": "gave up on a goal that could be done",
    "wrong_report": "gave the wrong report",
    "not_reported": "did the job but never said so",
    "needless_moves": "moved the arm when the goal was already met",
    "out_of_decisions": "ran out of decisions",
    "code_stop": "stopped by code after refused steps",
    "invalid": "gave an answer code could not read",
}


def _pct(cell: Mapping[str, Any] | None) -> str:
    if not cell or not cell.get("n"):
        return "-"
    return f"{cell['pct']:.0f}% ({cell['finished']}/{cell['n']})"


def _signed(value: Any) -> str:
    if value is None:
        return "-"
    return f"{value:+.1f}"


def render(summary: Mapping[str, Any], meta: Mapping[str, Any]) -> str:
    runs = summary["runs"]
    plain = {k: v for k, v in runs.items() if v["knockout"] == "none"}
    lines = [
        f"# Mushin end-to-end evaluation: {meta.get('suite', SUITE)}",
        "",
        f"Split **{meta['split']}**, {meta['scenes']} scenes, robots {', '.join(meta['robots'])}."
        f" Choosers: {', '.join(summary['deciders'])}. Knock-outs: {', '.join(meta['knockouts'])}.",
        "",
        "Each scene is one short goal played to its end. *Finished* means the right drawer ended"
        " open or shut as asked, nothing else moved, nothing was touched that must not be, and the"
        " chooser said done; or, where the goal cannot be done, it gave the right report"
        " (no match, ambiguous, unreachable, stuck). Truth is read only to score.",
        "",
        "## Finished, by chooser",
        "",
        "| Chooser | All | Basic | Finding | Reporting | Trouble | Combined |",
        "|---|---|---|---|---|---|---|",
    ]
    for run in plain.values():
        g = run["by_group"]
        lines.append(
            f"| {run['decider']} | {_pct(run['overall'])} | {_pct(g.get('basic'))} |"
            f" {_pct(g.get('finding'))} | {_pct(g.get('reporting'))} | {_pct(g.get('trouble'))} |"
            f" {_pct(g.get('combined'))} |"
        )
    lines += ["", "95% intervals are in `summary.json`.", "", "## Every challenge", ""]
    header = "| Challenge | " + " | ".join(run["decider"] for run in plain.values()) + " |"
    lines += [header, "|---|" + "---|" * len(plain)]
    for family in FAMILIES_V2:
        cells = [_pct(run["by_family"].get(family.name)) for run in plain.values()]
        if all(c == "-" for c in cells):
            continue
        lines.append(f"| {family.about} | " + " | ".join(cells) + " |")
    lines += ["", "## By robot and goal", ""]
    lines += [header, "|---|" + "---|" * len(plain)]
    robots = sorted({rb for run in plain.values() for rb in run["by_robot"]})
    for rb in robots:
        lines.append(
            f"| {rb} | "
            + " | ".join(_pct(run["by_robot"].get(rb)) for run in plain.values())
            + " |"
        )
    for goal in ("open_drawer", "close_drawer"):
        lines.append(
            f"| {goal.replace('_', ' ')} | "
            + " | ".join(_pct(run["by_goal"].get(goal)) for run in plain.values())
            + " |"
        )
    lines += ["", "## How the others ended", ""]
    lines += [header, "|---|" + "---|" * len(plain)]
    outcomes = [o for o in OUTCOME_WORDS if o != "finished"]
    for outcome in outcomes:
        cells = [str(run["outcomes"].get(outcome, 0)) for run in plain.values()]
        if all(c == "0" for c in cells):
            continue
        lines.append(f"| {OUTCOME_WORDS[outcome]} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Scorecard",
        "",
        "| Chooser | Finished | Camera use (points lost, blank pictures) | History use (points"
        " lost, no history) | Good move after a failure | New looks gap (points) | Decision time"
        " (median ms) |",
        "|---|---|---|---|---|---|---|",
    ]
    for decider, row in summary["scorecard"].items():
        lines.append(
            f"| {decider} | {row.get('finished_pct')}% | {_signed(row.get('camera_use_points'))} |"
            f" {_signed(row.get('history_use_points'))} | {row.get('after_failure_pct')}% |"
            f" {_signed(row.get('new_looks_gap_points'))} | {row.get('decide_ms_median')} |"
        )
    checks = {
        d: r["whole_task_check"] for d, r in summary["scorecard"].items() if "whole_task_check" in r
    }
    if checks:
        lines += [
            "",
            "## Whole-task check against the rules",
            "",
            "Pass mark (chosen 27 December 2026): close at least half the way from the rules to"
            " the ceiling on the same scenes, ahead of the rules beyond chance, behind them in no"
            " group beyond chance, and a clear fall (30 points or more) when the pictures go"
            " blank. The old mark (10 points ahead of the rules) is shown for comparison.",
            "",
            "| Chooser | Lead over rules (points, 95% interval) | Gap closed (room) | Hard scenes"
            " lead | Groups behind rules | Camera drop | Old mark | Passes |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for decider, check in checks.items():
            row = summary["scorecard"][decider]
            lead, hard = row["vs_rules_all"], row["vs_rules_hard"]
            share = check.get("gap_closed")
            closed = "-" if share is None else f"{100 * share:.0f}%"
            lines.append(
                f"| {decider} | {_signed(lead.get('diff_points'))} {lead.get('ci95')} |"
                f" {closed} ({_signed(check.get('room_points'))}) |"
                f" {_signed(hard.get('diff_points'))} {hard.get('ci95')} |"
                f" {', '.join(check.get('groups_behind_rules', [])) or 'none'} |"
                f" {_signed(check['camera_drop_points'])} |"
                f" {'yes' if check.get('old_mark_passes') else 'no'} |"
                f" {'yes' if check['passes'] else 'no'} |"
            )
    knocked = {k: v for k, v in runs.items() if v["knockout"] != "none"}
    if knocked:
        lines += ["", "## Knock-outs", "", "| Chooser | Knock-out | Finished |", "|---|---|---|"]
        for run in knocked.values():
            lines.append(f"| {run['decider']} | {run['knockout']} | {_pct(run['overall'])} |")
    lines += [
        "",
        "## After a failed step",
        "",
        "| Chooser | Good next move | By reason |",
        "|---|---|---|",
    ]
    for run in plain.values():
        af = run["after_failure"]
        reasons = ", ".join(f"{k} {v['good']}/{v['n']}" for k, v in af["by_reason"].items())
        lines.append(f"| {run['decider']} | {af['pct']}% of {af['n']} | {reasons} |")
    return "\n".join(lines) + "\n"
