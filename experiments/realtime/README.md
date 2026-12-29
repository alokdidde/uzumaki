# Real-time changes: fixed plans vs live correction

An experiment, not part of the uzumaki package: does the "decide, then move" split cope when the
world changes while the arm moves? It runs the MuJoCo `pick-place-v1` world (SO-101) with three
movement layers under the same rule planner, on the same scenes and disturbances:

| Executor | Movement |
| --- | --- |
| `fixed` | Today's skills: plan once, play to the end; one pick and one place, no second decision. |
| `fixed_retry` | Today's uzumaki loop: the same skills, observe and decide again after every skill. |
| `live` | Live correction: re-read the object, goal and obstacles at 20 Hz, re-plan with the same `uzumaki.sim.arm` geometry, stop early with a reason (`dropped`, `missed_grasp`, `blocked`, ...). |

Unlike uzumaki's harness, the world keeps moving while the planner decides (`--decision`, seconds),
and every executor sees poses through a tracker with latency and noise (`--trackers`).

Scenarios: `nominal`, `nudge`, `drift` (`drift_<cm/s>`), `slip`, `goal`, `obstacle`,
`obstacle_stays`. Seeds are `rtc-<n>` through `uzumaki.sim.cases.generate_geometry`; no held-out
case is used.

```
pip install -e . -r requirements-sim.txt && python -m uzumaki.sim.assets fetch so101
python experiments/realtime/realtime_eval.py --seeds 40 --out runs/main.jsonl
python experiments/realtime/realtime_eval.py --executors fixed_retry,live \
    --scenarios nominal,nudge,drift,slip,goal --decision 0.08,1.2 --seeds 40 --out runs/delay.jsonl
python experiments/realtime/realtime_eval.py --executors fixed_retry,live \
    --scenarios nominal,nudge,drift,obstacle,goal --trackers perfect,poor --seeds 40 --out runs/tracker.jsonl
python experiments/realtime/realtime_eval.py --scenarios drift_1,drift_4,drift_8 --seeds 40 --out runs/speed.jsonl
```

Each line of the output is one episode: success (same thresholds as the uzumaki evaluator, with a
cube's 90-degree symmetry), collision, simulated time, and every skill call with its result.
About 3,000 episodes take under an hour on 4 CPU cores.
