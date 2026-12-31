# MineSafe Vision

CPU-first computer-vision experiments for pedestrian safety around mine-haul routes. The repository turns a synthetic image sequence into inspectable geometry, temporal decisions, and evaluation evidence. Every generated scene and annotation is labeled as synthetic; nothing here is validated for operational use.

## Quick start

```bash
python3 -m pip install -e '.[dev]'
make demo
```

The interactive replay uses a deterministic 640×360 OpenCV scene at 20 FPS. Press **Space** to pause, **N** to advance one frame, **R** to restart and reload the YAML configuration, and **Q** or **Esc** to close. The pedestrian and haul truck are simulated, and the viewer is marked `SIMULATION`.

While the replay is open, press **K** to switch the same window to the fixed camera-reprojection sample. Press **A/B/C** to compare models, **R** to reload camera parameters, and **K** to return to the paused video frame.

Export the replay and per-frame measurements without a display:

```bash
make demo-export
```

The export is grouped under `artifacts/replay/demo/`. Frame 25 deliberately has no pedestrian detection and is recorded as `UNKNOWN`. The default exclusion polygon is configured in `configs/replay/synthetic_demo.yaml`; polygon edges count as inside. Change the vertices and press **R** to reload them.

## Camera reprojection diagnostic

Open the fixed camera sample:

```bash
make camera-reprojection
```

The same view is also available from the existing scene replay with **K**.

The viewer compares a raw distorted image with an ideal undistorted image. It displays 35 stable grid-point IDs, measured references, model predictions, residual arrows, and RMSE/p95 in pixels for each panel. The sample is held on the same synthetic observation while changing models: **A** selects a pinhole model (`k1=0`), **B** selects `model.k1` from YAML, **C** selects the configured mismatch, **R** reloads YAML, and **Q** closes the viewer.

Create the PNG, point-level CSV, and JSON run record without opening a window:

```bash
make camera-reprojection-export
```

The evidence is written to `artifacts/camera/reprojection/`. The CSV has one row per point and model, with XYZ in meters, ideal and observed pixels, predictions, and residuals for both image coordinate systems. The JSON records the OpenCV version, effective camera matrix, distortion coefficients, synthetic origin, commands, and per-panel metrics.

### Camera model and evaluation

The camera frame uses X right, Y down, and Z forward. For a point with positive depth, normalized coordinates are `x=X/Z` and `y=Y/Z`; pinhole pixels are `u=fx*x+cx`, `v=fy*y+cy`. This sample uses `K=[[400,0,320],[0,400,180],[0,0,1]]`, a 640×360 image, and 35 points on a regular grid at Z=2 m. The scene observations are generated analytically with a fixed true radial coefficient `k1=-0.20`. That value is deliberately fixed in code; `model.k1` in [`configs/camera/reprojection.yaml`](configs/camera/reprojection.yaml) controls only the candidate model.

The raw-image panel compares `cv2.projectPoints` predictions against the distorted observations. The ideal-image panel compares `cv2.undistortPoints(..., P=K)` against the ideal reference pixels. The evaluator computes a Euclidean residual per point in each panel's own pixel frame, then `RMSE=sqrt(mean(error²))` and the 95th percentile. It does not mix raw and corrected coordinates.

Measured baseline run on the 35-point sample:

| Model | k1 | Raw image RMSE / p95 | Ideal image RMSE / p95 |
|---|---:|---:|---:|
| A · pinhole | 0.00 | 17.522 / 37.078 px | 17.522 / 37.078 px |
| B · configured model | -0.20 | 0.000 / 0.000 px | 0.017 / 0.049 px |
| C · deliberate mismatch | -0.10 | 8.761 / 18.539 px | 10.229 / 22.258 px |

These are deterministic synthetic measurements, not a calibration of a physical camera. To inspect the deliberate mismatch, change only `model.k1` to `-0.10` and rerun the export. The sample stays fixed; the residuals grow toward the image periphery while the principal-point sample remains unchanged.

## Engineering layout

```text
src/minesafe/
  camera/          pinhole projection, distortion, reprojection diagnostics
  datasets/        manifests, annotation readers, synthetic sequence generation
  domain/          shared typed records and states
  evaluation/      detection, tracking, temporal-event, uncertainty, and profiling metrics
  geometry/        image transforms, polygons, homography, ground projection
  intrusion/       frame/annotation alignment and pixel-space zone rules
  perception/      detector interfaces, synthetic observations, tracking
  replay/          frame sources, configuration, processing pipeline, export
  visualization/   OpenCV overlays and diagnostic viewers
configs/           YAML grouped by capability
data/              synthetic clips, annotations, and manifests
scripts/           runnable entry points grouped by capability
tests/             tests grouped by camera, geometry, perception, evaluation, and replay
artifacts/          ignored local exports grouped by capability
```

The package names describe engineering responsibilities. Configuration stays separate from algorithms, simulation references stay separate from perception inputs, and generated evidence is kept out of source control by `.gitignore`.

## Available workflows

| Workflow | Command | Output family |
|---|---|---|
| Synthetic scene replay | `make demo` / `make demo-export` | `artifacts/replay/demo/` |
| Camera reprojection | `make camera-reprojection` / `make camera-reprojection-export` | `artifacts/camera/reprojection/` |
| Radial distortion replay | `make camera-distortion-replay` | `artifacts/camera/distortion/` |
| Image resize diagnostic | `make resize-diagnostic` / `make resize-export` | `artifacts/geometry/resize/` |
| Ground-plane homography | `make ground-projection` / `make ground-projection-export` | `artifacts/geometry/ground_projection/` |
| Detection evaluation | `make detection-benchmark` / `make detection-export` | `artifacts/perception/detection/` |
| Temporal association | `make tracking-benchmark` / `make tracking-export` | `artifacts/perception/tracking/` |
| Uncertainty analysis | `make uncertainty-analysis` / `make uncertainty-export` | `artifacts/evaluation/uncertainty/` |
| Zone-event evaluation | `make event-benchmark` / `make event-export` | `artifacts/evaluation/events/` |
| Replay profiling | `make replay-profile` | `artifacts/evaluation/profiling/` |
| Configuration replay | `make configuration-replay` / `make configuration-export` | `artifacts/replay/configuration/` |
| Dataset readiness | `make dataset-readiness` | `artifacts/datasets/readiness/` |
| Annotation alignment | `make annotation-alignment` / `make annotation-export` | `artifacts/intrusion/annotation_alignment/` |
| Visibility diagnostics | `make visibility-diagnostics` / `make visibility-export` | `artifacts/intrusion/visibility/` |
| Pixel-space intrusion baseline | `make pixel-intrusion` / `make intrusion-export` | `artifacts/intrusion/pixel_baseline/` |

## Tests and synthetic data

```bash
make test
```

The target generates the deterministic development and evaluation clips, then runs the same CPU/headless pytest suite used for local checks. The suite covers polygon boundaries, image transforms, camera distortion and reprojection, keyed annotation alignment, missing observations, event matching, tracking association, configuration reload, and repeatable replay output.

Available source sequences and their split, provenance, timing, and annotation paths are recorded in [`data/manifests/sequence_manifest.yaml`](data/manifests/sequence_manifest.yaml). The current samples are locally generated with OpenCV. Controlled-site capture and external JRDB sample access remain pending; no external data is bundled.

## Scope and limitations

- A `VISIBLE` box or point and simulator reference are synthetic evidence. A missing observation is `UNKNOWN`/`NOT_OBSERVED`, not proof that a person left the area.
- The radial-distortion exercise evaluates a known analytic camera model; it does not estimate camera parameters from calibration images.
- Detection and tracking examples use simulated or classical baselines, not a deployed neural detector.
- These visualizations and metrics are engineering exercises, not a mine-site safety case or a control system.

## Suggested commit

```text
feat: add camera reprojection diagnostics and organize perception modules
```

## Ground-plane footpoint diagnostic

Run `make ground-footpoint` for the interactive diagnostic, or `make ground-footpoint-export` to export both panels to `artifacts/geometry/footpoint_projection/`. In the main replay press **G** to open the diagnostic, then **A** for box center, **B** for footpoint, and **G** to return. The configured pedestrian height is in `configs/geometry/footpoint_projection.yaml`; the view reloads it on the same sample. The estimated homography maps ideal image pixels to ground coordinates in meters, using four fit marks only. Four separate reserved points evaluate position RMSE and distance MAE. The data and camera are synthetic.

## Ground-plane pose sensitivity

Run `make pose-sensitivity` or export with `make pose-sensitivity-export`. In the main replay press **H**, then **A/B** to compare the previous and recalibrated homography. **R** reloads `configs/geometry/pose_sensitivity.yaml` on the fixed sample; **H** returns to the paused replay. The colored camera panel identifies where a vertical pixel perturbation exceeds the configured ground-distance tolerance. Samples that touch or cross the horizon are marked `NO PROJECTION`. Exports under `artifacts/geometry/pose_sensitivity/` contain images, per-point CSV and both matrices. The scenario is synthetic.

## HOG pedestrian detection evaluation

Run `python3 -B scripts/perception/run_hog_evaluation.py` to evaluate the built-in OpenCV HOG + SVM pedestrian detector on the synthetic development sequence, and export a separate exploratory generated-image example. Outputs are stored under `artifacts/perception/hog_evaluation/`. The SVM margin is not a probability, and both thresholds filter the same grouped predictions. See [the evaluation notes](docs/engineering-notes/hog-pedestrian-evaluation.md) for provenance, matching, timing, occlusions and limitations.
