# Mission loop: two harness levels (prototype)

Status: prototype, `uzumaki.mission` (the loop), `uzumaki.sim.tidyroom` (a TidyBot room with several boxes that persists between goals) and `uzumaki.sim.mission_run` (a spoken scenario with video). Offline tests in `tests/test_mission.py`. First live runs on 2026-12-25 with one Gemma 4 E2B server serving both loops; results below.

## Why

A request like "move the green and the red box to the other table, then come back" is longer than one `fetch-v1` episode. It needs something to remember the plan, notice when a finished goal is undone, take a new request halfway, and decide what to do when a goal fails. The per-goal harness does none of that, and should not: it is good at one goal.

| | Mission loop | Goal loop (the existing harness) |
|---|---|---|
| Decides | which goal next | which skill now |
| Runs | once per goal | several times per goal |
| Model | any chat model with audio and image input | the model planner (or Mushin) |
| On failure | the model picks retry, skip or ask | retries within its budget |

## How it works

1. **Speech to text** in a call of its own (the same model). A 2B model given audio and a long JSON context together answered from the context and missed the new audio.
2. **Understand** the first request: the full goal list (`move`, `return_to_person`, `ask`) and a sentence to say.
3. Each `move` goal runs as one `fetch-v1` episode in the shared room, with the unchanged driver, broker, budgets, memory and evaluator.
4. **Postcondition by code** after every move (the object is on the destination table and nothing is held). A vision check by the model is recorded next to it and never overrides it.
5. **New speech between goals**: the model says only what to add or cancel; the harness keeps the plan and merges it (the return to the person stays last).
6. **Failure**: the model chooses `retry`, `skip` or `ask` for that goal only. The harness caps retries of one goal (2) and decisions per mission (6).
7. **Audit before returning**: every finished move is checked again, so a box a person moved back is noticed.

The model's answers are checked by code before anything moves: unknown objects, unknown tables, moving an object that is already there, and malformed answers are refused with the reason and asked again (twice). The interfaces are narrow on purpose: a full plan only once, then add/cancel and retry/skip/ask. Earlier versions that asked the 2B model to rewrite the whole plan after every event lost goals and invented requests.

The goal loop's planner can now send a JSON Schema of every valid answer (`ModelPlanner(structured=True)`, `decision_schema`), which `GatewayProvider(structured_output=True)` passes as `response_format`, so servers such as llama.cpp constrain decoding to it. Without it Gemma 4 E2B wrote `"action": "pick-box"` instead of `"select"` and ran out of retries.

## Running it

```
python -m uzumaki.sim.mission_run --base-url http://127.0.0.1:8080/v1 \
    --tts-url http://127.0.0.1:8001 --scenario no-missing-object --video --out build/mission
```

It needs an OpenAI-compatible server for a model that takes audio and images (we used `llama-server -m gemma-4-E2B-it-Q4_0.gguf --mmproj mmproj-gemma-4-E2B-it-Q8_0.gguf -c 16384 --jinja --reasoning off`) and a speech server answering `POST /tts {text, voice, path}` (we used Kokoro-82M). Scenarios: `full` (the second request also asks for a "purple one" that does not exist) and `no-missing-object`. In both, the first grasp of the red box fails, and after three goals a person puts the green box back.

## Limitations

- Prototype. Speech arrives between goals, not during a skill: a skill cannot be interrupted yet.
- The person's answer to an `ask` is not simulated; the mission goes on with the other goals.
- Perception is simulated: the room reports true positions rounded to 5 mm.
- The goal loop's task card for this run spells out the skill order and the grasp height (`MISSION_FETCH_CARD`). Without the grasp-height line Gemma chose 0.1 m every time and every grasp missed.
- Single runs at temperature 0, not a measured success rate.
