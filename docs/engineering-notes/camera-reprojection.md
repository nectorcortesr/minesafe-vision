# Camera reprojection diagnostic

## Verification record

The fixed 35-point synthetic grid is evaluated with OpenCV 4.12.0. Scene observations use an analytic radial model with fixed true `k1=-0.20`. The candidate coefficient is configured separately in `configs/camera/reprojection.yaml`.

```bash
make test
make camera-reprojection-export
make demo-export
python3 scripts/intrusion/run_pixel_baseline.py --headless
```

The test suite passed 86 tests. The scene replay exported 60 frames at 20 FPS; its first `INSIDE` result was frame 20 (1.00 s), and the missing detection at frame 25 remained `UNKNOWN`.

## Reprojection measurements

| Model | k1 | Raw image RMSE / p95 | Ideal image RMSE / p95 |
|---|---:|---:|---:|
| Pinhole baseline | 0.00 | 17.5223 / 37.0784 px | 17.5223 / 37.0784 px |
| Configured model | -0.20 | 0.0000 / 0.0000 px | 0.0169 / 0.0490 px |
| Deliberate mismatch | -0.10 | 8.7612 / 18.5392 px | 10.2291 / 22.2578 px |

Changing only `model.k1` from `-0.20` to `-0.10` in a temporary YAML and exporting again produced 10.985 px raw and 12.494 px ideal residual at the right-center grid point. The principal-point residual stayed at 0 px. This is consistent with radial distortion growing away from the optical center.

## Local evidence

- `artifacts/camera/reprojection/camera_reprojection_comparison.png`
- `artifacts/camera/reprojection/point_reprojection_residuals.csv`
- `artifacts/camera/reprojection/run_metadata.json`
- `artifacts/camera/reprojection/model_k1_minus_010/` contains the manual coefficient-change export.
- `artifacts/replay/demo/synthetic_mine.mp4` and `per_frame_metrics.csv` contain the headless scene replay.

The interactive OpenCV window was attempted, but this execution environment could not connect to `DISPLAY=:1` (`qt.qpa.xcb: could not connect to display`). The PNG/CSV/JSON export and headless replay both completed. All measurements use synthetic geometry; this is not calibration evidence from a physical camera.

Suggested commit: `feat: add camera reprojection diagnostics`
