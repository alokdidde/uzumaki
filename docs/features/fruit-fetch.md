# Fetch a fruit by name (Gemma plan + YOLOE-26 + depth + Gemma go/retry/stop)

"Could you bring me the orange, please?" goes in; the TidyBot finds the orange with its
cameras, picks it up and puts it on the red mark on the other table. The simulator gives
the robot side no object positions, sizes or names: it only renders camera images and
reads the robot's own joints. True positions are read only to score the run.

## The chain

1. **Plan (Gemma 4 E2B).** Gemma fills in a form, not free text: the object word (one or
   two words; `fruit` when none is named), how to pick it (`which`: `any`, `leftmost`,
   `rightmost`, `nearest`, `farthest`, `left of`, `right of`, `next to`, with
   `relative_to` naming the other thing) and a list of steps, each a skill from a fixed list (`go_to`, `pick`,
   `place`) and a target (`the object` or `the red mark`). Constrained decoding (JSON
   schema) forces the shape; `check_form` then checks the order (pick before place, go to
   the red mark between them) and asks again up to 3 times. Extra steps after the first
   place are dropped and listed in the report.
2. **Find (YOLOE-26m + Gemma).** YOLOE-26m (text-prompted segmentation) runs on the head
   camera with a fixed vocabulary of household words and returns masks. Each mask is cut
   out on a numbered contact sheet and Gemma names every crop. Names are kept by position
   (`TRACK_M`, 3 cm): later looks ask Gemma only about new or moved things, and none at all
   once the wanted object is being followed. A relation (`leftmost`, `left of the orange`)
   is solved by code (`uzumaki.perception.relations`): left and right by the picture
   columns, near and far and next-to by the 3D positions. If nothing by that name is seen,
   the robot drives up to the table and looks again, then stops and says it was not found.
3. **Measure (geometry, no model).** The mask is laid on the stereo depth image, giving
   the object's 3D points; the top, centre and footprint width come from those points.
   Tables and the red mark are found by the cameras too (see
   [camera-only-sensing.md](camera-only-sensing.md)).
4. **Decide (Gemma as a stand-in for Mushin).** Code keeps the plan state. Before each
   step Gemma sees the head picture and the last outcome and says `go`, `retry` (only
   accepted after a failure) or `stop`. Code limits around its word
   (`check_decision`): a dropped object or a third failure in a row stops, and `go` after
   a failed step becomes a retry. `python -m uzumaki.sim.decision_bench` scores any
   decision model (Gemma, Qwen, Mushin) alone on 27 fixed moments
   (`tests/fixtures/decision_moments_v1.json`).
5. **Act.** The existing skills (`go-to`, `pick-box`, `place-box`) and the camera-only
   grip (wrist re-look, close until the fingers stall, check by finger width) do the rest.
   A round fruit has no long side, so when the usual grasp would bring a finger within
   3 cm of anything standing above the table, the jaws turn to close along the line with
   the most room. "Anything" is depth points from the wrist look plus the head look
   shifted by how far the head's sighting of the fruit was off: the wrist camera cannot
   see right beside the open fingers.
   After the place step the plan ends: the robot does not go back for more.

`--decider free` lets Gemma choose every skill call itself instead (the mission-loop
style). It failed: it drove back to the fruit while holding it, or gave up. Keeping the
plan in code and asking Gemma narrow questions works.

## Still given by the simulator

Only the floor height. The robot works out where its base is itself (slipping wheel
odometry corrected by matching the table tops it sees, from
[camera-only-sensing.md](camera-only-sensing.md)); every named object moves with each
correction. The target position from the instruction would be used only when no red mark
is seen; every run below found the mark (`target_source: camera`).

## Naming test (`python -m uzumaki.sim.fruit_compare --shuffles 4`)

Five scanned YCB fruits (apple, orange, lemon, peach, plum; no free scanned mango
exists, so none is used), apart and touching, 5 shuffled placements each, seen from the
head camera (about 1 m away) and from the wrist camera (about 0.3 m). 25 asks per row.

| fruits | view | YOLOE-26m alone | 3D clusters + Gemma | YOLOE-26m masks + Gemma |
|---|---|---|---|---|
| apart | head | 14/25 | 23/25 | **25/25** |
| touching | head | 15/25 | 0/25 | **25/25** |
| apart | wrist | 7/25 | 25/25 | 21/25 |
| touching | wrist | 5/25 | 16/25 | 14/25 |

- YOLOE alone calls most round fruit "apple" at this range (s/m/l all tried; m was best).
- 3D clusters merge when fruits touch, so Gemma names a blob of two fruits.
- YOLOE masks split touching fruit well; Gemma names the crops well from the head view.
  Close up, the wrist crops show too little of the fruit, so naming is done at the head.
- Speed on 4 CPU cores: YOLOE-26m 1.0 to 1.5 s a look, Gemma naming 5 to 10 s, a
  go/retry/stop decision about 6 s, the plan about 10 s.
- Memory (CPU): this process about 5.5 GB peak (MuJoCo, renderers, YOLOE, MobileCLIP);
  llama-server about 5.8 GB with a 16k context. Earlier GPU runs of the same Gemma
  needed 2.6 GB of GPU memory.

## Fetch runs (`python -m uzumaki.sim.fruit_fetch`)

Final code, nothing given but the floor height, Gemma 4 E2B as planner and decision
model, CPU only. "Missed grip" injects one grip that closes on air, so the decision model
has to say retry.

| fruits | fruit | missed grip | result | distance from mark | Gemma decisions | wall time |
|---|---|---|---|---|---|---|
| apart | orange | | delivered | 4.2 mm | 4 | 198 s |
| apart | plum | | delivered | 0.4 mm | 4 | 188 s |
| apart | lemon | yes | delivered (retried) | 12 mm | 5 | 261 s |
| touching | orange | | delivered | 5.9 mm | 4 | 227 s |
| touching | lemon | yes | delivered (retried) | 2.7 mm | 5 | 259 s |
| touching | peach | | delivered | 12 mm | 4 | 183 s |
| touching | apple | | failed: grip missed, apple knocked over | | 2 | 89 s |

6 of 7 delivered. One run of each, so these are not rates. Seen in earlier rounds and not
yet solved:
- Close up, YOLOE often gives no mask for the wanted fruit; the robot then grips from the
  head-camera estimate, which can be 1 to 3 cm off. Round fruit can slip out or roll.
- A fruit put down 2 to 3 cm from the mark is a fail for the scorer (limit 2 cm), and the
  robot cannot tell; the plan just ends.
- Gemma sometimes swaps two names in one look (lemon and peach once).

### With camera and joint calibration errors (PR 52, 3012843)

Same 7 runs after the head and wrist camera mountings and the arm joint encoders were
made slightly wrong (unknown to the robot): 2 of 7 delivered (orange apart 1.7 mm, orange
touching 4.8 mm).
- Apple, peach and lemon: carried to the mark, but the wrist look before placing did not
  find the red mark, so the place was refused and the fruit stayed in the hand. Likely
  cause, not yet checked: the coloured fruit hanging in the wrist camera's view confuses
  the mark finder (it seeds from pixels unlike the table). A green box does not.
- Plum: slipped out of the fingers while driving.
- Touching lemon: after the missed grip, the retry touched the peach.

After two fixes in PR 52 (641ce75: the held object is kept out of the mark search;
9759b76: if the mark is hidden, a second wrist look aims past it, away from the hand):
apple touching delivered (14.5 mm), lemon apart with a missed grip delivered (8.4 mm),
peach touching put down 2.3 mm from the mark but scored `placement_failure` (not yet
understood). With the earlier two oranges that makes 4 of the 7 delivered; plum and
touching lemon were not re-run.

## Setup 1 improved, checked on new layouts (2026-12-26)

Alok chose setup 1 (Gemma plans, Gemma decides go/retry/stop, YOLOE-26 finds) over the
Jag setups (7 runs each: 6, 2 and 2 delivered, scored the same way). Qwen3.5 0.8B, 2B and
4B were tried in place of Gemma for planning, naming and deciding on a RunPod RTX 4090
(same recorded questions for each): none that fits 8 GB did better, so Gemma stays
(numbers in `/mnt/project-files/fruit-fetch/qwen-vs-gemma/results.md` of the project).

Then the fixes in "The chain" above (name once and track, code limits on decisions, not
found, relations by code, jaw angle from depth). Checked with
`python -m uzumaki.sim.fruit_fetch --scene-seed N` (`new_layout`: fruits swapped, turned and
moved; seeds never used while tuning before this round):

| runs | right |
|---|---|
| apart, by name (5 layouts) | 5/5 |
| touching, by name, layouts used while fixing the grip (5) | 4/5 |
| touching, by name, never used (6) | 3/6 |
| "the leftmost fruit" (apart, touching) | 1/2 (touching: lemon chosen right, fell at the put-down) |
| a fruit that is not there (banana, mango) | 2/2 said "not found" (about 30 s) |

15 of 20. Before these fixes the same first 14 runs gave 9 right. Delivered runs now take
a median 187 s (was 261 s): Gemma naming about 11 s a run (was about 46 s), decisions
about 16 s. Misses left: Gemma naming the orange "peach" (the robot then follows the wrong
fruit), a finger meeting a neighbour when a fruit is boxed in on three sides, two
put-downs (fruit touched the table edge or fell), and one run stopped at the start by the
scorer for a reason not yet found (touching seed 11).

## Setup (CPU, nothing paid)

- `pip install ultralytics git+https://github.com/ultralytics/CLIP.git`, then
  `pip uninstall triton` (it segfaults beside OSMesa). YOLOE weights and
  `mobileclip2_b.ts` download on first use into the working directory.
- llama.cpp built from source, Gemma 4 E2B Q4_0 + mmproj Q8_0 (ggml-org GGUF):
  `llama-server -m gemma-4-E2B-it-Q4_0.gguf --mmproj mmproj-gemma-4-E2B-it-Q8_0.gguf -c 16384 -np 1 --jinja --reasoning off`.
- YCB fruit meshes (CC BY 4.0) download from the YCB S3 bucket, SHA-256 pinned, into
  `~/.cache/uzumaki/ycb`.
- `MUJOCO_GL=osmesa python -m uzumaki.sim.fruit_fetch --layout touching --fruit lemon --request "Could you bring me the lemon, please?" --video lemon.mp4`

## License

YOLOE-26 code and weights are AGPL-3.0 (Ultralytics). They are an optional dependency
here: nothing from Ultralytics is vendored, and `uzumaki.perception.grounding` imports it
only when a `YoloeGrounder` is used. Shipping it in a product needs AGPL compliance or an
Ultralytics enterprise license; Grounding DINO or OWL-ViT (Apache 2.0) can stand behind
the same `Grounder` interface.

## Round 2: naming checked from nearer (2026-12-26)

Changes: names are checked again at the second head look; if the nearer look puts the
wanted name on a different object, Gemma picks between the two crops side by side; if the
nearer look names nothing as the wanted object, the first naming stands. Lemons (elongated)
are gripped across their width. Fruit resting on another side counts as resting (1 cm).

| Set | Before | After |
|---|---|---|
| Same 20 layouts (tuned on) | 15 right | 16 right (touching lemon now delivered) |
| 12 fresh layouts, fetches | - | 6 of 10 delivered |
| 12 fresh layouts, missing fruit | - | 1 of 2 said "not found" |

Median delivered run: about 195 s (was 187 s). Fresh misses: one starting layout where the
plum never settled (scorer flags it at 1 s; layout fault), two fingers bumping a neighbour
while gripping a lemon or apple-boxed fruit, one apple dropped on the way, and one
"mango" request where the nearer look called the plum "mango" and the robot fetched it.
