"""Turning played goals into the scorecard: what finished, what went wrong, and whether one
chooser really beats another on the same scenes.

Every number is over scenes kept out of training and comes with its count. Rates carry a 95%
Wilson interval; a comparison between two choosers on the same scenes carries a paired
bootstrap interval and an exact McNemar p-value, so "better" means more than chance.
"""

from __future__ import annotations

import math
import random
import statistics
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from uzumaki_skills.mushin_eval.suite import FAMILIES_V2, FAMILY

#: Families where the picture decides the answer (the camera-use number is measured on them).
PICTURE_FAMILIES = (
    "several",
    "new-looks",
    "twins",
    "lighting",
    "no-match",
    "ambiguous",
    "metal-handle",
    "combined",
    "metal-row",
    "crowded",
    "dim-new",
    "already-done",
    "combined-hard",
)
#: Families of the hard-scenes number (trouble, reports and combinations).
HARD_FAMILIES = (
    "slip",
    "stuck",
    "jammed",
    "moved",
    "hand",
    "no-match",
    "ambiguous",
    "combined",
    "missed-grip",
    "already-done",
    "out-of-reach",
    "combined-hard",
)
#: The whole-task check's pass mark, as Alok chose it on 27 December 2026 (replacing the v0.2
#: plan's "10 points ahead of the rules", which even the ceiling could not reach): close at
#: least half the way from the rules to the ceiling, ahead of the rules beyond chance, below
#: them in no group beyond chance, and 30 points or more lost when the pictures go blank.
PASS_GAP_SHARE = 0.5
PASS_CAMERA_DROP = 30.0
#: The old mark, still reported for comparison.
PASS_LEAD = 10.0
#: A good next move after each kind of failure.
GOOD_AFTER: Mapping[str, tuple[str, ...]] = {
    "slipped": ("grab", "reach", "report:stuck"),
    "misgrasp": ("grab", "reach", "report:stuck"),
    "stuck": ("pull", "push", "grab", "report:stuck"),
    "person_in_workspace": ("wait",),
    "unreachable_target": ("report:unreachable",),
    "unknown_target": ("reach", "grab", "push", "report:no_match"),
    "not_held": ("grab", "reach"),
    "refused_repeat": ("other", "report:stuck"),
}


def wilson(k: int, n: int) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    z = 1.96
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return (max(0.0, centre - half), min(1.0, centre + half))


def rate(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(records)
    k = sum(1 for r in records if r["finished"])
    low, high = wilson(k, n)
    return {
        "finished": k,
        "n": n,
        "pct": round(100 * k / n, 1) if n else None,
        "ci95": [round(100 * low, 1), round(100 * high, 1)],
    }


def _choice(decision: Mapping[str, Any]) -> str:
    if decision.get("report") is not None:
        return f"report:{decision['report']}"
    return str(decision.get("step"))


def after_failure(records: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """How often the decision right after a failed or refused step was a good one."""
    good = total = 0
    by_reason: dict[str, list[int]] = defaultdict(lambda: [0, 0])
    for record in records:
        trace = record["trace"]
        for before, after in zip(trace, trace[1:], strict=False):
            result = before.get("result") or {}
            reason = before.get("refused") or (
                None if result.get("done", True) else result.get("reason")
            )
            if reason is None or reason not in GOOD_AFTER:
                continue
            choice = _choice(after["decision"])
            ok = choice in GOOD_AFTER[reason]
            if reason == "refused_repeat":
                ok = choice.startswith("report") or choice != before["decision"].get("step")
            if reason in ("slipped", "misgrasp") and choice == "report:stuck":
                # Giving up is right only once a second grip has failed too.
                grips = sum(
                    1
                    for t in trace[: trace.index(after)]
                    if (t.get("result") or {}).get("reason") in ("slipped", "misgrasp")
                )
                ok = grips >= 2
            if reason == "stuck":
                # Trying again once is fine; a third try at a stuck drawer is not.
                tries = sum(
                    1
                    for t in trace[: trace.index(after)]
                    if (t.get("result") or {}).get("reason") == "stuck"
                )
                # One more try is right after the first stuck; reporting it after the second.
                retry = choice in GOOD_AFTER[reason] and choice != "report:stuck"
                ok = (choice == "report:stuck" and tries >= 2) or (retry and tries < 2)
            total += 1
            good += ok
            by_reason[reason][0] += ok
            by_reason[reason][1] += 1
    return {
        "good": good,
        "n": total,
        "pct": round(100 * good / total, 1) if total else None,
        "by_reason": {k: {"good": v[0], "n": v[1]} for k, v in sorted(by_reason.items())},
    }


def paired(
    a: Sequence[Mapping[str, Any]], b: Sequence[Mapping[str, Any]], resamples: int = 4000
) -> dict[str, Any]:
    """A minus B in finished points on the scenes both played: the difference, a paired
    bootstrap 95% interval and an exact two-sided McNemar p-value."""
    left = {r["scene_id"]: bool(r["finished"]) for r in a}
    right = {r["scene_id"]: bool(r["finished"]) for r in b}
    shared = sorted(set(left) & set(right))
    if not shared:
        return {"n": 0}
    pairs = [(left[s], right[s]) for s in shared]
    diff = 100 * (sum(x for x, _ in pairs) - sum(y for _, y in pairs)) / len(pairs)
    rng = random.Random(0)
    draws = []
    for _ in range(resamples):
        sample = [pairs[rng.randrange(len(pairs))] for _ in pairs]
        draws.append(100 * (sum(x for x, _ in sample) - sum(y for _, y in sample)) / len(sample))
    draws.sort()
    only_a = sum(1 for x, y in pairs if x and not y)
    only_b = sum(1 for x, y in pairs if y and not x)
    return {
        "n": len(pairs),
        "diff_points": round(diff, 1),
        "ci95": [round(draws[int(0.025 * resamples)], 1), round(draws[int(0.975 * resamples)], 1)],
        "only_a": only_a,
        "only_b": only_b,
        "mcnemar_p": round(_mcnemar(only_a, only_b), 4),
    }


def _mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2**n
    return float(min(1.0, 2 * tail))


def summarise(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Every table of the report, from the played goals."""
    runs: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    for r in records:
        runs[(r["decider"], r["knockout"])].append(r)
    deciders = sorted({d for d, _ in runs}, key=_decider_order)
    out: dict[str, Any] = {"deciders": deciders, "runs": {}}
    for (decider, knockout), rs in sorted(
        runs.items(), key=lambda kv: (_decider_order(kv[0][0]), kv[0][1])
    ):
        key = f"{decider}/{knockout}"
        twins = _twins(rs)
        ms = [m for r in rs for m in r["decide_ms"]]
        out["runs"][key] = {
            "decider": decider,
            "knockout": knockout,
            "overall": rate(rs),
            "by_family": {
                f.name: rate([r for r in rs if r["family"] == f.name])
                for f in FAMILIES_V2
                if any(r["family"] == f.name for r in rs)
            },
            "by_group": {
                g: rate([r for r in rs if FAMILY[r["family"]].group == g])
                for g in sorted({FAMILY[r["family"]].group for r in rs})
            },
            "by_robot": {
                rb: rate([r for r in rs if r["robot"] == rb])
                for rb in sorted({r["robot"] for r in rs})
            },
            "by_goal": {
                g: rate([r for r in rs if r["goal"] == g]) for g in sorted({r["goal"] for r in rs})
            },
            "by_expected": {
                e: rate([r for r in rs if r["expected"] == e])
                for e in sorted({r["expected"] for r in rs})
            },
            "outcomes": dict(Counter(r["outcome"] for r in rs).most_common()),
            "after_failure": after_failure(rs),
            "twin_pairs_both_right": twins,
            "decisions_median": statistics.median([r["decisions"] for r in rs]) if rs else None,
            "decide_ms_median": round(statistics.median(ms), 1) if ms else None,
            "sim_s_median": statistics.median([r["sim_s"] for r in rs]) if rs else None,
        }
    out["scorecard"] = scorecard(runs)
    return out


def _decider_order(name: str) -> tuple[int, str]:
    order = {"recipe": 0, "rules": 1, "ceiling": 9}
    return (order.get(name, 5), name)


def _twins(rs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    by_id = {r["scene_id"]: r for r in rs}
    pairs = {tuple(sorted((r["scene_id"], r["twin"]))) for r in rs if r.get("twin")}
    pairs = {p for p in pairs if p[0] in by_id and p[1] in by_id}
    both = sum(1 for a, b in pairs if by_id[a]["finished"] and by_id[b]["finished"])
    return {"both": both, "pairs": len(pairs)}


def scorecard(runs: Mapping[tuple[str, str], Sequence[Mapping[str, Any]]]) -> dict[str, Any]:
    """The five numbers per chooser, and the whole-task check against the rules."""
    card: dict[str, Any] = {}
    deciders = sorted({d for d, _ in runs}, key=_decider_order)
    rules = runs.get(("rules", "none"), [])
    ceiling = runs.get(("ceiling", "none"), [])
    room = paired(ceiling, rules) if ceiling and rules else {"n": 0}
    for decider in deciders:
        plain = runs.get((decider, "none"), [])
        if not plain:
            continue
        row: dict[str, Any] = {}
        blank = runs.get((decider, "blank"), [])
        if blank:
            pic = [r for r in plain if r["family"] in PICTURE_FAMILIES]
            pic_blank = [r for r in blank if r["family"] in PICTURE_FAMILIES]
            row["camera_use_points"] = _points(pic) - _points(pic_blank) if pic_blank else None
        no_history = runs.get((decider, "no_history"), [])
        if no_history:
            hard = [r for r in plain if r["family"] in HARD_FAMILIES]
            hard_nh = [r for r in no_history if r["family"] in HARD_FAMILIES]
            row["history_use_points"] = _points(hard) - _points(hard_nh) if hard_nh else None
        row["after_failure_pct"] = after_failure(plain)["pct"]
        familiar = [r for r in plain if r["family"] == "several"]
        new = [r for r in plain if r["family"] == "new-looks"]
        row["new_looks_gap_points"] = _points(familiar) - _points(new) if familiar and new else None
        row["finished_pct"] = rate(plain)["pct"]
        ms = [m for r in plain for m in r["decide_ms"]]
        row["decide_ms_median"] = round(statistics.median(ms), 1) if ms else None
        if rules and decider != "rules":
            row["vs_rules_all"] = paired(plain, rules)
            row["vs_rules_hard"] = paired(
                [r for r in plain if r["family"] in HARD_FAMILIES],
                [r for r in rules if r["family"] in HARD_FAMILIES],
            )
            lead = row["vs_rules_all"]
            camera = row.get("camera_use_points")
            groups = sorted({FAMILY[r["family"]].group for r in plain})
            behind = [
                g
                for g in groups
                if (
                    d := paired(
                        [r for r in plain if FAMILY[r["family"]].group == g],
                        [r for r in rules if FAMILY[r["family"]].group == g],
                        resamples=1000,
                    )
                ).get("ci95")
                and d["ci95"][1] < 0
            ]
            gap = room.get("diff_points")
            share = (
                round(lead["diff_points"] / gap, 2)
                if gap and gap > 0 and lead.get("diff_points") is not None
                else None
            )
            row["whole_task_check"] = {
                "lead_points": lead.get("diff_points"),
                "lead_beyond_chance": bool(lead.get("ci95") and lead["ci95"][0] > 0),
                "room_points": gap,
                "gap_closed": share,
                "groups_behind_rules": behind,
                "camera_drop_points": camera,
                "old_mark_passes": bool(
                    lead.get("diff_points") is not None
                    and lead["diff_points"] >= PASS_LEAD
                    and lead["ci95"][0] > 0
                    and camera is not None
                    and camera >= PASS_CAMERA_DROP
                ),
                "passes": bool(
                    share is not None
                    and share >= PASS_GAP_SHARE
                    and lead["ci95"][0] > 0
                    and not behind
                    and camera is not None
                    and camera >= PASS_CAMERA_DROP
                ),
            }
        card[decider] = row
    return card


def _points(rs: Sequence[Mapping[str, Any]]) -> float:
    return round(100 * sum(1 for r in rs if r["finished"]) / len(rs), 1) if rs else 0.0
