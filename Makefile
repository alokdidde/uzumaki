.PHONY: check containment baseline-evidence memgrid memgrid-sim sim-assets sim sim-demo sim-demo-panda sim-demo-aloha sim-demo-tidybot sim-demo-spot sim-demo-g1 sim-demo-go1 sim-demo-go1-walk sim-footage live-smoke live-smoke-codex generate-live generate-live-codex demo-live demo-live-codex
# Offline check: no installs, network or live providers. Run after
# `python -m pip install -r requirements-dev.txt` and `python -m pip install --no-deps -e .`.
check:
	python -m ruff check .
	python -m ruff format --check .
	python -m mypy src
	python -m pytest
	python -m build --no-isolation --outdir build/dist

# Restricted-worker suites only, with the platform skip turned into a failure: on a host that
# fails admission (see docs/features/restricted-worker.md) this exits non-zero instead of skipping.
containment:
	UZUMAKI_REQUIRE_CONTAINMENT=1 python -m pytest tests/test_sandbox_admission.py tests/test_broker.py tests/test_sandbox_containment.py \
		tests/test_generator_worker.py tests/test_promotion.py

# Issue-08 offline baseline suite, also retaining the raw event bundles of every frozen case and
# a hash manifest in build/evidence/baseline (ignored by Git; bundles are never committed).
baseline-evidence:
	rm -rf build/evidence/baseline
	UZUMAKI_BASELINE_EVIDENCE_DIR=build/evidence/baseline python -m pytest tests/test_baseline.py

# Memory grid (docs/features/planner-memory.md): every memory strategy on every problem type.
# memgrid needs no simulator (the scripted worlds); memgrid-sim runs the eight simulated bodies.
memgrid:
	python -m uzumaki.memgrid --out build/memgrid

memgrid-sim:
	python -m uzumaki.memgrid --robot all --out build/memgrid-sim

# Optional MuJoCo SO-101 simulation (docs/features/so101-simulation.md). Needs
# `python -m pip install -r requirements-sim.txt` once; sim-assets downloads the pinned SO-101 model.
sim-assets:
	python -m uzumaki.sim.assets fetch so101 panda aloha tidybot spot g1 go1 umi go1_walk

# Simulator suite with the missing-simulator skip turned into a failure.
sim:
	UZUMAKI_REQUIRE_SIM=1 python -m pytest tests/test_sim.py tests/test_panda.py tests/test_aloha.py \
		tests/test_tidybot.py tests/test_spot.py tests/test_g1.py tests/test_go1.py \
		tests/test_go1_walk.py

# Every SO-101 case with bundles, summary and MP4 videos in build/sim (headless: MUJOCO_GL=osmesa).
sim-demo:
	rm -rf build/sim
	python -m uzumaki.sim --video --out build/sim

# The same for the Franka Panda, in build/sim-panda.
sim-demo-panda:
	rm -rf build/sim-panda
	python -m uzumaki.sim --robot panda --video --out build/sim-panda

# ALOHA handing a bar between its two arms (handover-v1), in build/sim-aloha.
sim-demo-aloha:
	rm -rf build/sim-aloha
	python -m uzumaki.sim --robot aloha --video --out build/sim-aloha

# TidyBot driving between two tables to fetch a box (fetch-v1), in build/sim-tidybot.
sim-demo-tidybot:
	rm -rf build/sim-tidybot
	python -m uzumaki.sim --robot tidybot --video --out build/sim-tidybot

# Spot standing on its legs, picking and placing with its arm (pick-place-v1), in build/sim-spot.
sim-demo-spot:
	rm -rf build/sim-spot
	python -m uzumaki.sim --robot spot --video --out build/sim-spot

# The Unitree G1 humanoid on a stand, picking and placing with its left Dex3 hand, in build/sim-g1.
sim-demo-g1:
	rm -rf build/sim-g1
	python -m uzumaki.sim --robot g1 --video --out build/sim-g1

# The Unitree Go1 standing, picking and placing with a jaw on its neck, in build/sim-go1.
sim-demo-go1:
	rm -rf build/sim-go1
	python -m uzumaki.sim --robot go1 --video --out build/sim-go1

# The Go1 walking between two tables on a learned policy to fetch a box (fetch-v1), in
# build/sim-go1-walk.
sim-demo-go1-walk:
	rm -rf build/sim-go1-walk
	python -m uzumaki.sim --robot go1_walk --video --out build/sim-go1-walk

# 1920x1080, 30 fps footage of every robot's nominal case and its fault-recovery case, rendered
# natively for video editing (the README GIFs are cut from 640x480). Videos land in
# build/footage/<robot>-<case>.mp4, per-run evidence in build/footage/runs/.
# LOOK=studio for the lit, dressed scene (uzumaki.sim.look); default plain.
LOOK ?= plain
FOOTAGE = so101:nominal so101:failed-grasp panda:nominal panda:failed-grasp \
	aloha:nominal aloha:dropped-handover tidybot:nominal tidybot:stopped-short \
	spot:nominal spot:failed-grasp g1:nominal g1:failed-grasp go1:nominal go1:failed-grasp \
	go1_walk:nominal go1_walk:stopped-short
sim-footage:
	rm -rf build/footage
	mkdir -p build/footage/runs
	for item in $(FOOTAGE); do \
		robot=$${item%%:*}; case=$${item#*:}; name=$$(echo $$robot | tr _ -)-$$case; \
		python -m uzumaki.sim --robot $$robot --case $$case --video --video-size 1080p \
			--video-fps 30 --look $(LOOK) --out build/footage/runs/$$name || exit 1; \
		cp build/footage/runs/$$name/$$case.mp4 build/footage/$$name.mp4; \
	done

# Live model runs (never in CI). Pick the backend with PROVIDER and MODEL, for example
#   make demo-live PROVIDER=anthropic                    (ANTHROPIC_API_KEY)
#   make demo-live PROVIDER=openai MODEL=gpt-5           (OPENAI_API_KEY)
#   make demo-live PROVIDER=openrouter MODEL=qwen/qwen3-coder   (OPENROUTER_API_KEY)
#   make demo-live PROVIDER=ollama MODEL=qwen3           (local server, no key)
#   make demo-live PROVIDER=openai-compatible BASE_URL=https://host/v1 MODEL=m API_KEY_ENV=MY_KEY
# Default: the Vercel AI Gateway (AI_GATEWAY_API_KEY). `python -m uzumaki.sim --help` lists the
# backends. Each run keeps its exchanges, so it replays offline with `--replay FILE`.
PROVIDER ?= vercel
# Any robot from `python -m uzumaki.skillgen --list` (generate-live and demo-live), e.g. ROBOT=aloha.
ROBOT ?= so101
MODEL ?=
BASE_URL ?=
API_KEY_ENV ?=
MODEL_OPTIONS = --provider $(PROVIDER) $(if $(MODEL),--model $(MODEL)) $(if $(BASE_URL),--base-url $(BASE_URL)) $(if $(API_KEY_ENV),--api-key-env $(API_KEY_ENV))

# The model planner on one SO-101 case.
live-smoke:
	rm -rf build/live
	python -m uzumaki.sim --planner model $(MODEL_OPTIONS) --case nominal --out build/live --record build/live-exchanges.json

# The model writes the robot's missing skill (transfer-box on the SO-101), repairs it on the 16
# development cases, and the accepted program is confirmed on the 12 withheld cases. Needs an admitted restricted-worker host.
generate-live:
	rm -rf build/generate
	MUJOCO_GL=osmesa python -m uzumaki.skillgen --embodiment $(ROBOT) $(MODEL_OPTIONS) --video --out build/generate --record build/generate-exchanges.json

# The whole loop from one command: the planner abstains for lack of a skill, the generator writes
# and repairs transfer-box, it is confirmed on withheld cases and promoted, and the planner then
# completes the task with it. Bundles, library, summary and video in build/demo.
demo-live:
	rm -rf build/demo
	MUJOCO_GL=osmesa python -m uzumaki.sim.demo --embodiment $(ROBOT) $(MODEL_OPTIONS) --video --out build/demo --record build/demo-exchanges.json

# Shorthands kept for the local command-line backend.
live-smoke-codex generate-live-codex demo-live-codex:
	$(MAKE) $(@:-codex=) PROVIDER=codex
