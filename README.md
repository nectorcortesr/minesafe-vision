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

## Components

- `frame_source.py` renders the synthetic scene with OpenCV.
- `detector.py` returns the fixed-ID simulated person hypothesis and optional dropout.
- `geometry.py` implements the inclusive image-pixel point-in-polygon rule.
- `visualizer.py` draws the grid, polygon, detection evidence, state, and measured-stage panel; it also hosts interactive controls through `demo.py`.
- `replay.py` composes the stages and reloads configuration when reset.
- `exporter.py` writes MP4 and CSV after the measured stages finish.
- `transforms.py`, `f02.py`, and `f02_viewer.py` implement the letterbox geometry, per-frame comparison, and F02 viewer/export.
- `homography.py`, `f04.py`, and `f04_viewer.py` implement the image-to-ground transform, metric comparison, CSV/PNG export, and synchronized F04 viewer.

Suggested commit: `feat: bootstrap visual mine safety perception lab`
