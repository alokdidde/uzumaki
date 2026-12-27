"""Score a go/retry/stop decision model on fixed decision moments (``decision_moments_v1``).

Each moment is what the fetch decider sees before a step: the request, the plan, the last step
and its result, the gripper and reach readings, the next step, and the head camera picture. The
right answers are known (``want``). The same moments score Gemma, Qwen or the new Mushin, so
their numbers compare. The code limits of ``fruit_fetch.check_decision`` are left out on purpose:
this measures the model alone.

    python -m uzumaki.sim.decision_bench --base-url http://127.0.0.1:8080/v1 --model gemma
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

from uzumaki.sim.fruit_fetch import GATE_SCHEMA

MOMENTS = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "decision_moments_v1.json"


def chat_decider(base_url: str, model: str) -> Callable[[str, str, str], str | None]:
    """A decider that asks an OpenAI-compatible chat server (llama.cpp, vLLM) for the word."""
    url = base_url.rstrip("/") + "/chat/completions"

    def decide(system: str, prompt: str, jpeg_b64: str) -> str | None:
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": "data:image/jpeg;base64," + jpeg_b64},
                        },
                        {"type": "text", "text": prompt},
                    ],
                },
            ],
            "temperature": 0,
            "max_tokens": 160,
            "response_format": {
                "type": "json_schema",
                "json_schema": {"name": "gate", "schema": GATE_SCHEMA},
            },
        }
        request = urllib.request.Request(
            url,
            json.dumps(payload).encode(),
            {"Content-Type": "application/json", "User-Agent": "uzumaki-bench/1.0"},
        )
        with urllib.request.urlopen(request, timeout=600) as response:
            body = json.load(response)
        try:
            return str(json.loads(body["choices"][0]["message"]["content"])["decision"])
        except (KeyError, ValueError, TypeError):
            return None

    return decide


def score(
    decide: Callable[[str, str, str], str | None], moments_path: Path = MOMENTS
) -> dict[str, Any]:
    """Run every moment through ``decide`` and count the right answers."""
    data = json.loads(moments_path.read_text())
    rows = []
    for moment in data["moments"]:
        started = time.perf_counter()
        answer = decide(data["system"], moment["prompt"], data["images"][moment["scene"]])
        result = moment["prompt"].split("Last step and result: ")[1].split("\n")[0]
        rows.append(
            {
                "result": result,
                "want": moment["want"],
                "answer": answer,
                "right": answer in moment["want"],
                "seconds": round(time.perf_counter() - started, 3),
            }
        )
    wrong = Counter((r["result"], r["answer"]) for r in rows if not r["right"])
    return {
        "right": sum(r["right"] for r in rows),
        "total": len(rows),
        "by_answer_wanted": dict(Counter("/".join(r["want"]) for r in rows)),
        "wrong": [{"result": k[0], "answer": k[1], "times": n} for k, n in wrong.items()],
        "mean_seconds": round(sum(r["seconds"] for r in rows) / max(len(rows), 1), 3),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--model", default="gemma")
    parser.add_argument("--moments", type=Path, default=MOMENTS)
    parser.add_argument("--out", type=Path)
    options = parser.parse_args(argv)
    result = score(chat_decider(options.base_url, options.model), options.moments)
    print(
        f"{options.model}: {result['right']}/{result['total']} right,"
        f" {result['mean_seconds']} s per decision"
    )
    for each in result["wrong"]:
        print(f"  wrong x{each['times']}: {each['result']} -> {each['answer']}")
    if options.out:
        options.out.parent.mkdir(parents=True, exist_ok=True)
        options.out.write_text(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
