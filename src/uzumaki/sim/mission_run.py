"""Run a spoken multi-goal mission in the TidyBot room, with one model serving both loops.

    python -m uzumaki.sim.mission_run --base-url http://127.0.0.1:8080/v1 \\
        --tts-url http://127.0.0.1:8001 --model gemma-4-e2b --out build/mission

The mission loop (``uzumaki.mission``) hears the person's request as audio, plans goals and checks
them; each move goal runs through the unchanged ``fetch-v1`` harness in a ``RoomWorld``, with the
model planner (``uzumaki.planner.ModelPlanner``) as the goal loop's decision source, on the same
model server. Replies are spoken through a text-to-speech server (``POST /tts``). The scenario
(``SCENARIO``) adds a failed grasp, a second request mid-mission (one object in it does not exist)
and a person moving a finished box back.

Writes ``timeline.jsonl`` (every event with wall and simulated time), ``mission.json`` (the result
and every model call), ``resources.json`` (GPU and RAM per process, sampled every 0.5 s, when
``nvidia-smi`` is present), spoken WAVs and, with ``--video``, ``mission.mp4``: the simulation
with a panel showing what each loop decided and how long each model call took (the simulation is
paused during model calls; the panel shows the real time they took).
"""

from __future__ import annotations

import argparse
import io
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any

import mujoco

from uzumaki.baseline import (
    BASELINE_BUDGETS,
    BASELINE_SKILL_BODIES,
    MODEL_BUDGETS,
    CaseEnvironment,
    run_case,
)
from uzumaki.broker import PICK_PLACE_V1_TOOL_VERSION
from uzumaki.fixture_env import FETCH_PROTOCOL, PROTOCOL_TOOLS
from uzumaki.gateway import GatewayProvider
from uzumaki.mission import Disturbance, Mission, OpenAIChat, Utterance
from uzumaki.planner import FETCH_CARD, ModelPlanner, TaskCard
from uzumaki.registry import load_snapshot
from uzumaki.sim.tidybot import RIG
from uzumaki.sim.tidyroom import RoomWorld, default_room
from uzumaki.tasks import default_memory

SKILLS = Path(__file__).resolve().parents[3] / "tests" / "fixtures" / "skills_fetch_v1.json"
#: The goal loop's task card, with the one hint text planners were missing in earlier live runs:
#: how to choose the grasp height.
MISSION_FETCH_CARD = TaskCard(
    intro=FETCH_CARD.intro,
    eligibility_rule=FETCH_CARD.eligibility_rule,
    goal=FETCH_CARD.goal
    + " The order is: go-to object, pick-box, go-to target, place-box. Choose go-to whenever"
    " within_reach says the next thing (the object before it is held, the target after) is not"
    " reachable. For pick-box, set grasp_height_m to observation.target_pose.z_m (half the box"
    " height, about 0.02 m): a higher grasp closes above the box and misses it.",
    observation_fields=FETCH_CARD.observation_fields,
)

#: Scenarios: the person's lines (spoken by the text-to-speech server in another voice, each
#: after so many finished goals) and the surprises. In both, the first pick of the red box closes
#: on nothing (the goal loop handles that) and after three goals a person puts the green box
#: back on table a (the mission loop must notice before it returns).
_FIRST = (
    "Hi robot. Could you move the green box and the red box over to the other table, and then"
    " come back to me?"
)
SCENARIOS: dict[str, dict[str, Any]] = {
    "full": {
        "utterances": [(0, _FIRST), (2, "Oh, and the yellow one too, please. And the purple one.")],
        "misgrasp": {"red_box": 1},
        "disturbances": [("green_box", (-0.12, -0.1), 3)],
    },
    "no-missing-object": {
        "utterances": [(0, _FIRST), (2, "Oh, and the yellow one too, please.")],
        "misgrasp": {"red_box": 1},
        "disturbances": [("green_box", (-0.12, -0.1), 3)],
    },
}
SCENARIO = SCENARIOS["full"]


class Tts:
    """Client for the text-to-speech server: ``POST /tts`` {text, voice, path}."""

    def __init__(self, url: str, out: Path) -> None:
        self.url = url.rstrip("/") + "/tts"
        self.out = out
        self.count = 0

    def synth(self, text: str, voice: str, name: str) -> tuple[bytes, dict[str, Any]]:
        path = (self.out / name).resolve()
        body = json.dumps({"text": text, "voice": voice, "path": str(path)}).encode()
        request = urllib.request.Request(self.url, body, {"Content-Type": "application/json"})
        with urllib.request.urlopen(request, timeout=120) as response:
            info = json.loads(response.read())
        return path.read_bytes(), info

    def speak(self, text: str) -> dict[str, Any]:
        self.count += 1
        _, info = self.synth(text, "af_heart", f"robot-{self.count}.wav")
        return {"file": f"robot-{self.count}.wav", **info}


class Monitor:
    """Samples GPU memory per process (``nvidia-smi``) and resident RAM per process every
    ``period_s``; keeps the peaks. ``cap_mib`` marks the run as over the cap if the GPU's total
    use ever exceeds it."""

    def __init__(self, watch: dict[str, int], cap_mib: int, period_s: float = 0.5) -> None:
        self.watch = watch
        self.cap_mib = cap_mib
        self.period_s = period_s
        self.peak_gpu: dict[str, int] = {}
        self.peak_rss: dict[str, int] = {}
        self.peak_total_gpu = 0
        self.peak_system_ram = 0
        self.samples = 0
        self.over_cap = False
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self.available = shutil.which("nvidia-smi") is not None

    def start(self) -> None:
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=5)

    def _loop(self) -> None:
        import psutil  # type: ignore[import-untyped]

        names = {pid: name for name, pid in self.watch.items()}
        while not self._stop.is_set():
            self.samples += 1
            if self.available:
                apps = subprocess.run(
                    ["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                     "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=False,
                ).stdout  # fmt: skip
                total = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, check=False,
                ).stdout  # fmt: skip
                for line in apps.strip().splitlines():
                    fields = [f.strip() for f in line.split(",")]
                    if len(fields) != 3 or not fields[2].isdigit():
                        continue
                    host_pid, process, used = fields[0], fields[1], int(fields[2])
                    # In a container nvidia-smi reports host PIDs and may not know the name.
                    key = process.rsplit("/", 1)[-1]
                    if host_pid.isdigit() and int(host_pid) in names:
                        key = names[int(host_pid)]
                    elif key.startswith("["):
                        key = f"gpu process {host_pid}"
                    self.peak_gpu[key] = max(self.peak_gpu.get(key, 0), used)
                try:
                    used_total = int(total.strip().splitlines()[0])
                except (ValueError, IndexError):
                    used_total = 0
                self.peak_total_gpu = max(self.peak_total_gpu, used_total)
                if used_total > self.cap_mib:
                    self.over_cap = True
            for name, pid in self.watch.items():
                try:
                    rss = psutil.Process(pid).memory_info().rss // (1 << 20)
                except psutil.Error:
                    continue
                self.peak_rss[name] = max(self.peak_rss.get(name, 0), rss)
            current = 0
            for pid in self.watch.values():
                try:
                    current += psutil.Process(pid).memory_info().rss >> 20
                except psutil.Error:
                    continue
            self.peak_system_ram = max(self.peak_system_ram, current)
            self._stop.wait(self.period_s)

    def report(self) -> dict[str, Any]:
        return {
            "gpu_cap_mib": self.cap_mib,
            "over_cap": self.over_cap,
            "peak_total_gpu_mib": self.peak_total_gpu,
            "peak_gpu_mib_by_process": self.peak_gpu,
            "peak_ram_mib_by_process": self.peak_rss,
            "peak_ram_sum_of_watched_mib": self.peak_system_ram,
            "samples": self.samples,
        }


class Hud:
    """Frame hook that renders the simulation with a side panel of the mission state."""

    def __init__(self, fps: int = 15, size: tuple[int, int] = (1280, 720), panel: int = 460):
        self.fps = fps
        self.width, self.height = size
        self.panel_w = panel
        self.view_w = self.width - panel
        self.frames: list[bytes] = []
        self.state: dict[str, Any] = {
            "heard": [], "status": "", "decision": "", "calls": 0, "said": "",
            "check": "", "done": [], "pending": [], "current": None,
        }  # fmt: skip
        self._renderer: Any = None
        self._camera: Any = None
        self._next = 0.0
        self._panel: Any = None
        self._last_view: Any = None
        self.enabled = True

    def __call__(self, model: Any, data: Any) -> None:
        if not self.enabled:
            return
        if self._renderer is None:
            self._renderer = mujoco.Renderer(model, self.height, self.view_w)
            camera = mujoco.MjvCamera()
            camera.lookat[:] = [0.4, -0.1, -0.05]
            camera.distance, camera.azimuth, camera.elevation = 2.3, 75.0, -32.0
            self._camera = camera
            self._next = data.time
        if data.time + 1e-9 < self._next:
            return
        self._next += 1.0 / self.fps
        self._renderer.update_scene(data, self._camera)
        self._last_view = self._renderer.render()
        self._emit()

    def changed(self) -> None:
        self._panel = None

    def hold(self, seconds: float, note: str) -> None:
        """Freeze the view for ``seconds`` of video with ``note`` in the panel (a model call)."""
        if self._last_view is None or not self.enabled:
            return
        self.state["status"] = note
        self.changed()
        for _ in range(max(1, round(seconds * self.fps))):
            self._emit()

    def _emit(self) -> None:
        import numpy as np

        if self._panel is None:
            self._panel = self._draw_panel()
        frame = np.concatenate([self._last_view, self._panel], axis=1)
        self.frames.append(frame.tobytes())

    def _draw_panel(self) -> Any:
        import numpy as np
        from PIL import Image, ImageDraw, ImageFont  # type: ignore[import-not-found, unused-ignore]

        img = Image.new("RGB", (self.panel_w, self.height), (24, 26, 32))
        draw = ImageDraw.Draw(img)
        font: Any
        bold: Any
        try:
            font = ImageFont.truetype("DejaVuSans.ttf", 17)
            bold = ImageFont.truetype("DejaVuSans-Bold.ttf", 18)
        except OSError:
            font = bold = ImageFont.load_default()
        y = 14

        def block(title: str, lines: list[str], colour: tuple[int, int, int]) -> None:
            nonlocal y
            draw.text((16, y), title, font=bold, fill=(150, 170, 200))
            y += 26
            for line in lines:
                for wrapped in _wrap(line, 44):
                    if y > self.height - 24:
                        return
                    draw.text((22, y), wrapped, font=font, fill=colour)
                    y += 22
            y += 10

        s = self.state
        block("Person said", [f'"{t}"' for t in s["heard"][-2:]] or ["-"], (235, 235, 235))
        plan = [*s["done"][-4:]]
        if s["current"]:
            plan.append(f"[>] {s['current']}")
        plan += [f"[ ] {g}" for g in s["pending"]]
        block("Mission loop plan (Gemma)", plan or ["-"], (235, 225, 160))
        block("Goal loop (Gemma, one skill at a time)", [s["decision"] or "-"], (170, 225, 175))
        block("Checks", [s["check"] or "-"], (200, 200, 240))
        block("Robot says", [f'"{s["said"]}"' if s["said"] else "-"], (240, 190, 160))
        block("Now", [s["status"] or "-", f"model calls so far: {s['calls']}"], (255, 255, 255))
        return np.asarray(img)

    def write(self, path: Path) -> Path:
        command = [
            "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{self.width}x{self.height}", "-r", str(self.fps), "-i", "-",
            "-pix_fmt", "yuv420p", "-vcodec", "libx264", "-crf", "23", str(path),
        ]  # fmt: skip
        subprocess.run(command, input=b"".join(self.frames), check=True)
        return path


def _wrap(text: str, width: int) -> list[str]:
    words, lines, line = text.split(), [], ""
    for word in words:
        if len(line) + len(word) + 1 > width and line:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return [*lines, line] if line else lines or [""]


class ObservedProvider:
    """Wraps the goal loop's provider: reports each decision call to a callback."""

    def __init__(self, inner: Any, on_call: Any) -> None:
        self.inner = inner
        self.on_call = on_call

    def request(self, request: dict[str, Any]) -> dict[str, Any]:
        return self.request_within(request, 120_000)

    def request_within(self, request: dict[str, Any], timeout_ms: int) -> dict[str, Any]:
        result: dict[str, Any] = self.inner.request_within(request, timeout_ms)
        self.on_call(result)
        return result


class SimRoom:
    """The mission's ``Room`` over a ``RoomWorld``: each move goal is one ``fetch-v1`` episode."""

    def __init__(self, world: RoomWorld, provider: Any, model: str, emit: Any) -> None:
        """``provider`` None runs the goal loop with the rule selector instead of the model."""
        self.world = world
        self.provider = provider
        self.model = model
        self.emit = emit
        self.snapshot = load_snapshot(
            SKILLS, {tool: PICK_PLACE_V1_TOOL_VERSION for tool in PROTOCOL_TOOLS[FETCH_PROTOCOL]}
        )
        self.memory = default_memory(FETCH_PROTOCOL)
        self.misgrasp: dict[str, int] = {}
        self.renderer = mujoco.Renderer(world.model, 360, 640)
        self.episodes: list[dict[str, Any]] = []

    def scene(self) -> dict[str, Any]:
        return self.world.scene()

    def camera_jpeg(self) -> bytes:
        from PIL import Image  # type: ignore[import-not-found, unused-ignore]

        buffer = io.BytesIO()
        Image.fromarray(self.world.snapshot(self.renderer)).save(buffer, "JPEG", quality=85)
        return buffer.getvalue()

    def move(self, object_name: str, table: str) -> dict[str, Any]:
        key = next(k for k, o in self.world.objects.items() if o.label == object_name)
        if self.world.held and key != self.world.OBJECT:
            held = self.world.objects[self.world.OBJECT].label
            return {"status": "not_run", "detail": f"still holding the {held}: move it first"}
        free = self.world.free_slots(table.removeprefix("table ").strip())
        if not free:
            return {"status": "not_run", "detail": f"no free place on {table}"}
        evaluator = self.world.focus(key, free[0], self.misgrasp.pop(key, 0))
        planner = None
        if self.provider is not None:
            planner = ModelPlanner(
                self.snapshot,
                self.model,
                frozenset(BASELINE_SKILL_BODIES),
                card=MISSION_FETCH_CARD,
                structured=True,
            )
        world = self.world

        def environment(case: Any) -> CaseEnvironment:
            return CaseEnvironment(world.clock, world, evaluator)

        started = time.monotonic()
        run = run_case(
            world.case,
            self.snapshot,
            environment,
            selector=planner,
            planner_id=None if planner is None else planner.model_version,
            budgets=MODEL_BUDGETS if planner else BASELINE_BUDGETS,
            provider=self.provider,
            protocol=FETCH_PROTOCOL,
            memory=self.memory if planner else "none",
        )
        verdict = run.verdict or {}
        result = {
            "object": key,
            "slot": free[0],
            "status": run.report.status,
            "primary": verdict.get("primary"),
            "attempts": run.report.usage["attempts"]["used"],
            "model_calls": run.report.usage["model_calls"]["used"],
            "detail": run.report.detail,
            "contacts": world.contact_events,
            "final": world.final_state(),
            "wall_s": round(time.monotonic() - started, 1),
        }
        self.episodes.append(result)
        return result

    def return_to_person(self) -> bool:
        return self.world.drive_home()

    def disturb(self, d: Disturbance) -> None:
        self.world.disturb(d.object_key, d.xy_m)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m uzumaki.sim.mission_run", description=__doc__)
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    parser.add_argument("--tts-url", default="http://127.0.0.1:8001")
    parser.add_argument("--model", default="gemma-4-e2b")
    parser.add_argument("--out", type=Path, default=Path("build/mission"))
    parser.add_argument("--video", action="store_true")
    parser.add_argument("--scenario", choices=sorted(SCENARIOS), default="full")
    parser.add_argument("--no-vision-check", action="store_true")
    parser.add_argument("--gpu-cap-mib", type=int, default=8192)
    parser.add_argument("--watch", action="append", default=[], help="NAME=PID to monitor")
    options = parser.parse_args(argv)
    out: Path = options.out
    out.mkdir(parents=True, exist_ok=True)
    timeline = (out / "timeline.jsonl").open("w")
    wall0 = time.monotonic()
    hud = Hud() if options.video else None
    world = default_room(RIG.assets.verify(), hud)
    watch = {"harness+sim": os.getpid()}
    for item in options.watch:
        name, _, pid = item.partition("=")
        watch[name] = int(pid)
    monitor = Monitor(watch, options.gpu_cap_mib)
    monitor.start()

    def emit(kind: str, data: dict[str, Any]) -> None:
        record = {
            "wall_s": round(time.monotonic() - wall0, 2),
            "sim_s": round(world.data.time, 2),
            "kind": kind,
            **data,
        }
        timeline.write(json.dumps(record, default=str) + "\n")
        timeline.flush()
        print(f"[{record['wall_s']:7.1f}s] {kind}: {json.dumps(data, default=str)[:220]}")
        if hud is not None:
            _update_hud(hud, kind, data)

    decisions: list[dict[str, Any]] = []

    def on_decision(result: dict[str, Any]) -> None:
        text = str(result.get("text", ""))
        latency = int(result.get("latency_ms", 0))
        decisions.append({"latency_ms": latency, "usage": result.get("usage"), "text": text[:600]})
        summary = text.strip().strip("`").removeprefix("json").strip()
        try:
            parsed = json.loads(summary)
            label = parsed.get("skill_id") or parsed.get("action")
            params = parsed.get("parameters") or {}
            summary = f"{label} {json.dumps(params)}" if params else str(label)
        except (ValueError, AttributeError):
            summary = summary[:80]
        emit("goal_loop_decision", {"latency_ms": latency, "choice": summary})
        if hud is not None:
            hud.state["calls"] += 1
            hud.state["decision"] = summary
            hud.hold(min(latency / 1000, 2.0), f"goal loop thinking: {latency / 1000:.1f} s")

    provider = ObservedProvider(
        GatewayProvider(base_url=options.base_url, key_env=None, structured_output=True),
        on_decision,
    )
    scenario = SCENARIOS[options.scenario]
    room = SimRoom(world, provider, options.model, emit)
    room.misgrasp = dict(scenario["misgrasp"])
    tts = Tts(options.tts_url, out)
    utterances = []
    for n, (after, text) in enumerate(scenario["utterances"]):
        wav, info = tts.synth(text, "am_michael", f"person-{n + 1}.wav")
        emit("person_audio", {"text": text, **info})
        utterances.append(Utterance(wav, text, after))
    disturbances = [Disturbance(k, xy, after) for k, xy, after in scenario["disturbances"]]
    chat = OpenAIChat(options.base_url, options.model)

    def listener(kind: str, data: dict[str, Any]) -> None:
        emit(kind, data)
        if kind == "model_call" and hud is not None:
            hud.state["calls"] += 1
            seconds = data["latency_ms"] / 1000
            hud.hold(min(seconds, 3.0), f"mission loop: {data['purpose']} ({seconds:.1f} s)")
        if monitor.over_cap:
            raise RuntimeError("GPU memory went over the cap")

    mission = Mission(chat, room, tts.speak, listener, vision_check=not options.no_vision_check)
    try:
        result = mission.run(utterances, disturbances)
    except RuntimeError as error:
        result = {"ended": f"stopped: {error}"}
    finally:
        monitor.stop()
    if hud is not None:
        hud.hold(2.0, "mission ended")
    world.all_contacts.extend(world.contact_events)
    result.update(
        episodes=room.episodes,
        goal_loop_calls=decisions,
        contacts=world.all_contacts,
        sim_s=round(world.data.time, 1),
        wall_s=round(time.monotonic() - wall0, 1),
        scene=world.scene(),
        model=options.model,
        scenario=options.scenario,
    )
    (out / "mission.json").write_text(json.dumps(result, indent=2, default=str) + "\n")
    (out / "resources.json").write_text(json.dumps(monitor.report(), indent=2) + "\n")
    if hud is not None:
        hud.write(out / "mission.mp4")
    timeline.close()
    print(json.dumps({"ended": result.get("ended"), "resources": monitor.report()}, indent=1))
    return 0


def _update_hud(hud: Hud, kind: str, data: dict[str, Any]) -> None:
    s = hud.state
    if kind == "hear":
        s["status"] = "listening"
    elif kind == "transcript":
        s["heard"].append(data["heard"])
    elif kind == "plan":
        s["pending"] = list(data["goals"])
        s["current"] = None
    elif kind == "goal_start":
        s["status"] = f"working on: {data['goal']}"
        s["current"] = data["goal"]
        if data["goal"] in s["pending"]:
            s["pending"].remove(data["goal"])
    elif kind == "goal_end":
        mark = "[ok]" if data["ok"] else "[X]"
        s["done"].append(f"{mark} {data['goal']}" + ("" if data["ok"] else f": {data['why']}"))
        s["current"] = None
        s["check"] = "postcondition ok" if data["ok"] else f"failed: {data['why']}"
    elif kind == "vision_check":
        s["check"] = (
            f"code check: {'ok' if data['check'] else 'failed'}; Gemma from camera: "
            f"{data['model_says']}"
        )
    elif kind == "audit_failed":
        s["check"] = "before returning: " + "; ".join(data["problems"])
    elif kind == "disturbance":
        s["status"] = f"a person moved the {data['object'].replace('_', ' ')}"
    elif kind == "say":
        s["said"] = data["text"]
    elif kind == "decision":
        s["check"] = f"Gemma decided: {data['decision']} ({data['goal']})"
        s["pending"] = list(data["goals"])
    elif kind == "overruled":
        s["check"] = f"harness overruled a retry: {data['reason']}"
    elif kind == "refused":
        s["check"] = f"plan refused by code: {data['reason']}"
    elif kind == "end":
        s["status"] = f"mission ended: {data['reason']}"
    hud.changed()


if __name__ == "__main__":
    sys.exit(main())
