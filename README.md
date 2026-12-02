# MineSafe Vision — F01 Synthetic Perception Viewer

MineSafe Vision is a CPU-first, deterministic visual lab for industrial perception. F01 renders an original 640×360 mine haul-road scene with a pedestrian and a haul truck, applies a simulated fixed-ID person detection, and checks the pedestrian's bottom-center support point against an image-space exclusion polygon.

This is a simulation only. It is not validated on a mine site and must not be used as an operational safety system.

## Run the demo

Install the project and its test extra in a Python 3.10+ environment:

```bash
python3 -m pip install -e '.[dev]'
```

Open the interactive viewer:

```bash
make demo
```

Controls: **Space** pauses or resumes, **N** advances one frame while paused, **R** restarts from frame 0 and rereads the YAML configuration, and **Q** or **Esc** closes the window. The overlay is explicitly labeled `SIMULATION`.

## Headless export

Export the 60-frame MP4 and its per-frame CSV without opening a window:

```bash
make export
```

This writes `artifacts/demo.mp4` and `artifacts/demo.csv`. Frame 25 omits the simulated detection, so its state is `UNKNOWN` and its position fields are empty. To select another omitted frame or another output path:

```bash
python3 scripts/run_demo.py --headless --missing-frame 25 \
  --output artifacts/demo.mp4 --csv artifacts/demo.csv
```

For a headless run without a simulated drop, omit `--missing-frame`:

```bash
python3 scripts/run_demo.py --headless
```

## Zone and coordinate convention

Edit `zone.vertices_px` in [`configs/demo.yaml`](configs/demo.yaml). The four values are `(x, y)` pixel coordinates measured from the image's top-left corner; x increases right and y increases down. On replay start or **R**, the YAML file is read again. Polygon edges count as inside.

The simulated pedestrian support point is `(120 + 4*n, 220)` px at frame `n`. The box's lower center represents the footpoint used by the geometric rule. With the default rectangle, frame 19 is outside at x=196 px and frame 20 is inside on the left boundary at x=200 px (video time 1.00 s).

## Latency and CSV

The CSV has one row per video frame and records frame index, video timestamp, footpoint coordinates, zone status, rule latency, overlay latency, and their sum. `rule_latency_ms` times the point-in-polygon / missing-detection decision. `overlay_latency_ms` times grid, zone, detection, frame/time, status, and timing-panel drawing. The numeric timing values are refreshed immediately afterward so the measurement does not recursively time its own final refresh. MP4/CSV writing, playback pause, and `waitKey` time are outside both measurements.

`stage_latency_ms` is rule plus overlay latency; the headless command reports its p95 (and p95 for each stage) by reading the exported CSV. `STAGE RATE` in the window is the reciprocal of the two measured stages, not end-to-end playback FPS. Video time is `frame / 20`, independent of processing latency.

## Tests

```bash
make test
```

The tests cover an exterior point, an edge point, an interior point, a missing detection (`UNKNOWN`), a missing detection at frame 25, and reloading a changed polygon after replay reset.

## F02: same zone, two resolutions

Launch the interactive side-by-side comparison:

```bash
make f02
```

The left panel is the native 640×360 reference. The right panel uses an aspect-preserving letterbox canvas configured in [`configs/f02.yaml`](configs/f02.yaml), initially 320×240. Press **F** to toggle the deliberate coordinate bug on the same frame, **Space** to pause/resume, **N** to step while paused, **R** to restart and reread both configurations, and **Q** or **Esc** to close.

Export all 60 frames without a window:

```bash
make f02-export
```

This writes `artifacts/f02_comparison.csv` and a three-panel frame-20 image at `artifacts/f02_frame20_comparison.png` (native reference, corrected transform, and intentional mismatch). The CSV records the frame timestamp and states for reference, corrected, and defective modes. Run the frame-25 dropout as a separate replay:

```bash
python3 scripts/run_f02.py --headless --missing-frame 25 \
  --csv artifacts/f02_missing_detection.csv --skip-png
```

To try the manual 480×320 canvas without changing the default, override the configured size:

```bash
python3 scripts/run_f02.py --headless --canvas-width 480 --canvas-height 320 \
  --csv /tmp/f02_480x320.csv --png /tmp/f02_480x320.png
```

For 320×240, the transform is scale 0.5 with a 30 px vertical offset; the support point `(200, 220)` maps to `(100, 140)`. For 480×320, it is scale 0.75 with a 25 px vertical offset, mapping that point to `(150, 190)`. `src/minesafe/transforms.py` keeps these coordinates continuous; rounding occurs only when pixels are drawn.

## F03: radial lens distortion

Start the three-panel ideal / distorted / corrected replay:

```bash
make f03
```

The viewer keeps the same frame in all panels and shows a frame-synchronized state timeline. Press **Space** to pause/resume, **N** to step while paused, **R** to restart and reload `configs/f03.yaml`, and **Q** or **Esc** to close. Change only `camera.k1` in that file to compare distortion strength.

Export the 40-frame comparison without a window:

```bash
make f03-export
```

This writes `artifacts/f03_comparison.csv`, the frame-20 three-panel PNG, and `artifacts/f03_exit_frames_18_22.png` as evidence of the delayed exit. The scenario uses a known synthetic camera model for geometric evaluation; it does not estimate calibration parameters from real observations.

`src/minesafe/camera.py` implements radial projection and iterative correction. The normalized point `(u, v)` is multiplied by `1 + k1*(u²+v²)`; the same model maps the grid and support point. The baseline deliberately checks a distorted point against the ideal zone. The corrected mode iteratively maps that observed point back to ideal pixels before applying the polygon rule.

## F04: project image points onto metric ground

Run the synchronized camera / bird's-eye viewer:

```bash
make f04
```

Press **Space** to pause or resume, **N** to step one frame while paused, **R** to restart and reread `configs/f04.yaml`, and **Q** or **Esc** to close. The camera view shows the synthetic perspective scene and ground-plane exclusion zone; the adjacent view shows the same frame in meters with reference, homography, and fixed-scale positions. All scene and detection evidence is simulated.

Export the comparison PNG and per-frame CSV without a window:

```bash
make f04-export
```

This writes `artifacts/f04_comparison.csv` and `artifacts/f04_frame15_comparison.png`. The CSV includes video timestamp, image and ground coordinates, reference / estimated positions, zone states, and Euclidean errors. A separate missing-detection case at frame 15 (0.75 s) is:

```bash
python3 scripts/run_f04.py --headless --missing-frame 15 \\
  --csv artifacts/f04_missing_detection.csv \\
  --png artifacts/f04_missing_detection.png
```

The dropout keeps the timestamp and reference state, marks both estimated states `UNKNOWN`, and leaves estimate and error columns empty. Missing positions are excluded from positional RMSE.

Edit `trajectory.y_m` in [`configs/f04.yaml`](configs/f04.yaml) to change replay depth. Press **R** in the viewer to reload it. At `Y=5 m`, the first homography `INSIDE` is frame 10 (0.50 s); the fixed-scale baseline is outside for the whole sequence because it ignores perspective and estimates `Y≈3.33 m`. At `Y=8 m`, the homography stays outside, while the fixed-scale baseline produces a false inside state from frame 6; at frame 15 it estimates `Y≈4.44 m` although the reference is at 8 m.

The four calibration marks in `homography.image_points_px` and `homography.ground_points_m` define `H` in the direction **ideal image pixels → ground-plane meters**. `src/minesafe/homography.py` estimates the matrix with OpenCV and projects continuous-valued coordinates. The baseline in `src/minesafe/f04.py` uses configured constant pixel scales and intentionally ignores depth. The reserved-point tolerance is 0.01 m; the zone's inclusive boundary tolerance is configured in meters (`zone.boundary_tolerance_m`). The synthetic plane-to-image equation and calibration marks are mutually consistent, so reserved points and trajectory samples provide an independent check of the estimated transform.

## F05: detection and annotation evaluation

Open the synchronized reserved-clip viewer:

```bash
make f05
```

The panels show simulator annotations, the raw HSV mask, and filtered predictions. Green is the pedestrian reference, blue is a matched proposal, and orange is an unmatched proposal. **F** switches the highlighted rule on the current frame, **Space** pauses/resumes, **N** steps while paused, **R** restarts the reserved replay, and **Q** or **Esc** closes it. On frames 8 and 9, the annotation is `NOT_VISIBLE` and the support position is `UNKNOWN`.

Run all clips and export them without a window:

```bash
make f05-export
```

The CPU-only run creates deterministic 640×360, 20 fps development and reserved clips (12 frames each) plus an 8-frame tall-decoy challenge. It writes the raw MP4s, separate simulator annotation CSVs, a per-frame detection metrics/box CSV, a development threshold sweep, and frame-4 comparison PNGs to `artifacts/`. The detector processes the rendered image before video compression and receives no annotation data.

The HSV color interval and candidate height/width ratios live in [`configs/f05.yaml`](configs/f05.yaml). The program evaluates candidate shape thresholds using the development clip first, selecting the strictest ratio with zero false negatives; it then freezes that threshold before generating/evaluating the reserved clip. The default sweep selects `h/w >= 1.5`. The IoU gate is 0.50, and xyxy boxes use half-open pixel edges, so width is `x2-x1` and height is `y2-y1`. Box assignments maximize one-to-one matches above the IoU gate.

For the manual development-only ablation at `h/w >= 2.1` while keeping the held-out threshold at 1.5, run:

```bash
python3 scripts/run_f05.py --headless --dev-threshold 2.1 --output-dir /tmp/f05-dev-2p1
```

The 20×40 px pedestrian has `h/w=2.0`, so this setting rejects its detections in development. It does not alter the threshold selected from the development sweep or applied to the reserved and challenge clips. The tall same-color challenge lure has `h/w > 1.5` and remains a false positive after filtering, documenting the shape rule's limit.

The expected reserved totals are color-only `TP/FP/FN=10/4/0` and filtered `10/0/0`, each with 100% recall on the ten visible pedestrian frames. The two hidden frames are reported separately. A proposal in a hidden frame has no visible ground-truth box to match and therefore remains a false positive.

## F06: temporal association through occlusion

Open the synchronized last-position / constant-velocity viewer:

```bash
make f06
```

Both panels use the same image-only F05 component boxes and timestamps. Solid boxes and footpoints are observed detections; dashed boxes and points are tracker predictions labeled `NOT_OBSERVED`. The footer keeps the observation gap visible. Press **Space** to pause/resume, **N** to step one frame while paused, **R** to restart, and **Q** or **Esc** to close.

Export the 20-frame nominal and turnaround replays:

```bash
make f06-export
```

This writes annotated comparison MP4s, separate simulator-reference CSVs, per-frame tracker CSVs, a synchronized frame-12 PNG, and a turnaround evidence strip for frames 8–12. Reference identity and visibility are stored separately; tracker updates accept only boxes, footpoints, frame indexes, and timestamps.

The nominal replay hides both pedestrians on frames 9–11. IDs are assigned without detection IDs, and the detector input order alternates each frame. The CSV reports reference identity, assigned track ID, observation/prediction state, switch reason, and any expired track IDs. Coverage is reported alongside identity switches so a tracker cannot look better by dropping observations.

The tracker parameters are in [`configs/f06.yaml`](configs/f06.yaml). `max_missing_frames: 3` keeps a track available through three unobserved frames; it expires after the fourth consecutive missing frame. The configured motion gate is 20 px per elapsed frame, scaled by the number of frames since the last observation. This allows the 32 px displacement between frame 8 and frame 12 to be reassociated while retaining a bounded per-frame motion assumption. Constant velocity uses the last two observed footpoints and their timestamps. For scoring, F05 boxes are paired one-to-one with visible reference boxes at the configured IoU threshold of 0.50.

Expected nominal totals with the default lifecycle are 34/34 visible associations for both methods, with two ID switches for last-position association and zero for constant-velocity extrapolation. The turnaround clip reverses both pedestrians inside the hidden interval; this is a separate failure case where constant-velocity extrapolation can produce two ID switches. To reduce track retention to two missing frames and inspect the expiry/rebirth event:

```bash
python3 scripts/run_f06.py --headless --max-missing-frames 2 \
  --output-dir /tmp/f06-max-missing-2
```

The nominal tracks expire at frame 11 in that run; the returning observations receive new IDs at frame 12, with `new_track_after_expiry` in the CSV. With the default three-frame allowance, frame-12 changes from last-position matching are marked `active_track_id_swap`.

## F07: uncertainty near an exclusion boundary

Open the synchronized three-scenario uncertainty viewer:

```bash
make f07
```

The viewer separates simulator truth from sensor measurement and draws the measured value, its `±1.96 sigma` band, and the `X=0 m` exclusion edge. The lower trace shows all 400 frames; its color indicates `INSIDE`, `OUTSIDE`, or `UNCERTAIN`. Press **Space** to pause/resume, **N** to step while paused, **R** to reload `configs/f07.yaml` and replay with the same seeded noise, and **Q** or **Esc** to close.

Export the three scenario CSVs, a summary CSV, and a comparison PNG without opening a window:

```bash
make f07-export
```

The normal exports are `artifacts/f07_near.csv`, `artifacts/f07_far.csv`, `artifacts/f07_biased.csv`, `artifacts/f07_metrics.csv`, and `artifacts/f07_uncertainty_comparison.png`. A separate near-boundary replay at frame 200 is written to `artifacts/f07_missing_observation.csv`; it keeps the 10.000 s timestamp and marks both rules `NOT_OBSERVED`. An arbitrary one-frame dropout can be exported with:

```bash
python3 scripts/run_f07.py --headless --scenario near --missing-frame 25 \
  --output-dir /tmp/f07-missing-25
```

Edit `uncertainty.sigma_band_m` in [`configs/f07.yaml`](configs/f07.yaml), save, and press **R** to repeat with the same PCG64 samples. The same comparison can be exported without editing the file:

```bash
python3 scripts/run_f07.py --headless --scenario near --sigma-band 0.05 \
  --output-dir /tmp/f07-near-sigma-005
```

`src/minesafe/f07_source.py` generates measurements using `numpy.random.Generator(PCG64(seed))`; the rule sees only `x_observed_m`. `src/minesafe/f07_rules.py` implements the binary baseline and the interval decision. A band with its upper edge at or below zero is `INSIDE`; one whose lower edge is strictly above zero is `OUTSIDE`; a band spanning/touching zero from the outside is `UNCERTAIN`; no sample is `NOT_OBSERVED`. `src/minesafe/f07_evaluation.py` compares decisions and interval coverage to the simulator reference, which remains separate from the rule input.

For the default `sigma_band_m=0.10`, the seeded simulation reports: near boundary, 68 binary vs. 1 band false `INSIDE`, 52/400 firm band decisions, and 385/400 empirical coverage; far, 0 vs. 0 false `INSIDE`, 373/400 firm decisions, and 380/400 coverage; biased, 376 vs. 126 false `INSIDE`, 126/400 firm decisions, and 124/400 coverage. With the near scenario's band sigma changed to 0.05 m, the same measurements produce 192/400 firm decisions and 281/400 coverage. A narrower band makes more classifications firm while covering the truth less often; the sensor samples themselves do not change.

## F08: evaluate zone alerts as temporal events

Open the synchronized scene and event timeline:

```bash
make f08
```

The reference lane, immediate alerts, and N=2/N=3 confirmation lanes share a frame index and timestamp. Press **Space** to pause/resume, **N** to step while paused, **A** to select an alert, **V** to seek to its first-indication evidence frame, **R** to restart and reload `configs/f08.yaml`, and **Q** or **Esc** to close. Yellow markers show first indication; white markers show confirmation. The viewer keeps false alerts red, matched alerts green, and the hidden interval gray.

Run all configured policies and export the event log, frame-state log, timeline PNG, and evidence clips:

```bash
make f08-export
```

The outputs are `artifacts/f08_events.csv`, `artifacts/f08_state_stream.csv`, `artifacts/f08_timeline.png`, one short false-alert MP4, and one brief-crossing MP4. Clip filenames and overlays carry the policy, alert ID, evidence frame range, frame number, and video timestamp. Set `events.confirmation_frames` in `configs/f08.yaml` to `[2]` and press **R** to inspect only N=2 on the same deterministic input stream; restore `[1, 2, 3]` to compare the defaults.

`events.references` contains simulator annotations; `rule_input.inside_intervals`, `false_inside_frames`, and `rule_input.not_observed` independently define the input to the temporal decision. `src/minesafe/f08_evaluation.py` consumes the shared F07 `ZoneState` values, preserves every first indication, opens alerts on the confirmation frame without backdating, and treats `UNCERTAIN`/`NOT_OBSERVED` as interruptions rather than physical exits. It matches half-open frame intervals one-to-one by temporal IoU at or above 0.50. `NOT_OBSERVED` coverage is reported separately.

For the default 60-frame stream, observable coverage is 55/60; `[42,47)` remains an explicit 0.25 s gap. N=1 yields `TP/FP/FN=2/2/0` (50% precision, 100% recall); N=2 yields `2/0/0` (100%/100%) and confirms the brief event at frame 33, one frame / 50 ms after its first indication at frame 32; N=3 yields `1/0/1` (100% precision, 50% recall) and misses the two-frame event. An active alert is closed with `interrupted=true` if an uncertain or unobserved state arrives before `OUTSIDE`.

## F09: latency and static-overlay profiling

Run the three-batch CPU comparison and open the annotated replay:

```bash
make f09
```

For export without a window:

```bash
make f09-export
```

F09 replays the same 60-frame F08 state fixture with `N=2`. It performs one warmup per mode, then three batches of five replays per mode in alternating order. The temporal rule resets for every replay. `artifacts/f09_f08_reference_n2.csv` preserves F08 reference/input states and the expected confirmation frames 11 and 33. `artifacts/f09_profile_raw.csv` contains monotonic timestamps at entry-ready, perception-end, rule-end, and image-ready, plus per-stage durations for all measured frames. `artifacts/f09_batch_metrics.csv` contains per-tandem p50/p95 and budget misses. `artifacts/f09_fault_injection.csv` records the separate 60 ms pause run. The PNGs compare normal rendering and the injected-delay frame; `artifacts/f09_profiled_replay.mp4` shows the per-frame stage panel.

The timing starts after a synthetic source frame is available. The perception adapter reads a known F08 state fixture; this is synthetic observation input and does not run an image detector. Decision time ends when the existing streaming temporal rule returns its state. Image-ready time ends after the fixed layer and dynamic status overlay are composed. Capture, source rendering, upstream queues, playback pacing, GUI calls, and file writing are excluded. The one-time fixed-layer preparation is timed separately. Both modes draw the grid and zone before the same dynamic overlay; cache keys include image resolution, polygon vertices, and grid spacing, and rebuild when any key changes.

The default one-off pause is injected into the measured perception-adapter stage at frame 10. Move it to frame 33 and export only that faulted comparison with:

```bash
python3 scripts/run_f09.py --headless --injected-pause-frame 33 --output-dir /tmp/f09-pause-frame-33
```

To repeat only the injected-fault replay, without rerunning the 30 benchmark replays per mode:

```bash
python3 scripts/run_f09.py --headless --fault-only --injected-pause-frame 33 \
  --output-dir /tmp/f09-pause-frame-33
```

The CSV video timestamp remains `frame / 20`: the delayed row changes wall-clock latency, not the F08 confirmation frame. F09 reports p50/p95 per stage, counts rows where image-ready time exceeds 50 ms, and checks exact equality of states, event intervals, confirmation frames, and composed pixels between modes. `f09_summary.json` records CPU/Python/OpenCV environment, cache cost, repeat order, and equivalence results.

Recorded CPU run: Intel Core i7-14650HX, Python 3.10.12, OpenCV 4.12.0, 640×360. Overall frame p50/p95 in milliseconds was: perception base 0.0009/0.0014, cached 0.0010/0.0014; rule 0.0031/0.0087 vs. 0.0031/0.0077; decision 0.0040/0.0102 vs. 0.0041/0.0089; composition 0.2394/0.5293 vs. 0.1922/0.4522; image-ready 0.2450/0.5338 vs. 0.1972/0.4570. The acceptance comparison uses the median p95 composition time across the three batches: 0.3724 ms base vs. 0.2351 ms cached, a 36.9% reduction. Cache preparation was 4.096 ms. No normal measured frames exceeded 50 ms (0/900 in each mode); the separate 60 ms injected pause did.

## F10: reload configuration and replay recorded runs

Start the live F08 scene with the F10 session:

```bash
make f10
```

Edit `rule.confirmation_frames` in [`configs/f10.yaml`](configs/f10.yaml) while the viewer is open, then press **L**. A valid positive integer takes effect at frame 0 and resets the temporal rule; the viewer shows the active N and any reload error. An invalid value such as `0` leaves the current N, frame, and rule output unchanged. Press **R** to restart the active N, **Space** to pause, **N** to advance while paused, and **Q** or **Esc** to close. Every accepted configuration/restart writes an F10 and F08 effective-config snapshot, an event CSV, and a run manifest under `artifacts/f10_live_runs/`.

Run the reproducible A/B/A sequence and validation without a window:

```bash
make f10-export
```

The command calls the existing F08 replay entry point with each saved effective F08 config. It records clip ID, frame-zero time base, frame rate, effective N, event output, and metrics per run. The expected confirmations are N=2 at frames 11 and 33, N=3 at frame 12, and repeated N=2 at frames 11 and 33 (0.55 s and 1.65 s). It writes `artifacts/f10_run_summary.csv`, `artifacts/f10_event_comparison.csv`, `artifacts/f10_comparison.png`, `artifacts/f10_invalid_reload.json`, and `artifacts/f10_validation.json`. Validation checks both event signatures and the complete repeated N=2 state-stream CSV. The N=0 check reloads a real invalid YAML candidate while positioned at frame 17, then verifies N=2 and frame 17 remain active.

Try the manual N=1 case separately:

```bash
python3 scripts/run_f10.py --headless --manual-n 1 --output-dir /tmp/f10-manual-n1
```

N=1 confirms the two isolated false indications at frames 4 and 25, as well as the two annotated crossings at frames 10 and 32. The replay state comes from the deterministic F08 synthetic fixture; F10 tests configuration and event replay behavior, not a learned detector.

`f10_session.py` validates and resets the state machine; `f10_viewer.py` provides the live reload controls and comparison visual; `f10.py` persists effective settings and invokes F08 replay with saved configurations. `configs/f10.yaml` controls the clip metadata and active confirmation threshold.

## Components

- `frame_source.py` renders the synthetic scene with OpenCV.
- `detector.py` returns the fixed-ID simulated person hypothesis and optional dropout.
- `geometry.py` implements the inclusive image-pixel point-in-polygon rule.
- `visualizer.py` draws the grid, polygon, detection evidence, state, and measured-stage panel; it also hosts interactive controls through `demo.py`.
- `replay.py` composes the stages and reloads configuration when reset.
- `exporter.py` writes MP4 and CSV after the measured stages finish.
- `transforms.py`, `f02.py`, and `f02_viewer.py` implement the letterbox geometry, per-frame comparison, and F02 viewer/export.
- `homography.py`, `f04.py`, and `f04_viewer.py` implement the image-to-ground transform, metric comparison, CSV/PNG export, and synchronized F04 viewer.
- `f05_source.py` generates raw scenes and separate simulator annotations; `f05_detector.py` proposes HSV components and applies the shape rule; `f05_evaluation.py` implements IoU and one-to-one matching; `f05.py` tunes on development, evaluates the other clips, exports artifacts, and launches the viewer.
- `f06_source.py` renders hidden-crossing scenarios and separate references; `f06_tracker.py` implements one-to-one association with last-position and constant-velocity motion models; `f06_evaluation.py` scores ID continuity and visible coverage without passing references into the tracker; `f06_viewer.py` renders observed and predicted tracks in sync.
- `f07_source.py` produces deterministic PCG64 measurement streams; `f07_rules.py` defines the shared zone state and uncertainty-band decisions; `f07_evaluation.py` exports replay/metric CSVs; `f07_viewer.py` renders synchronized measurements, confidence bands, and state traces; `f07.py` provides interactive and headless entry points.
- `f08_source.py` generates independent reference annotations, rule-input states, and synthetic evidence frames; `f08_evaluation.py` confirms alerts and scores temporal intervals; `f08_viewer.py` synchronizes the scene, reference, and policy timelines; `f08.py` writes metrics, plots, and event evidence clips.
- `f09_overlay.py` draws or caches the fixed grid/polygon layer; `f09_profiling.py` records monotonic stage times and batch statistics; `f09_viewer.py` builds the profiled comparison/replay; `f09.py` runs warmups, alternating repeated batches, equivalence checks, and the isolated injected-delay replay.
- `f10_session.py` validates live settings and resets replay state; `f10_viewer.py` handles reload controls and the A/B/A comparison; `f10.py` saves effective config/event manifests and replays F08 with each saved configuration.

Suggested commit: `feat: bootstrap visual mine safety perception lab`
