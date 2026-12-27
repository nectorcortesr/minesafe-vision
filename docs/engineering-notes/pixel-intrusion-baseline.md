# Pixel-space exclusion-zone baseline

The intrusion baseline uses the center-bottom of a valid, visible pedestrian box as its support point. Calculations use original-image pixels and an inclusive polygon boundary. Missing or invalid support evidence remains `UNKNOWN`.

## Reproduction

```bash
make intrusion-export
make test
```

In the six-frame controlled fixture, the unknown-preserving rule reports entry at frame 1 and exit at frame 5, matching the manual reference. Treating unknown frames as outside adds two false events. The unknown interval is frames 2–3 (2 frames, 0.10 s). The same configuration is then replayed against separate development and evaluation synthetic sequences.

The comparison CSV, PNG, and annotated clip are grouped under `artifacts/intrusion/pixel_baseline/`. This baseline evaluates deterministic geometry and annotation handling; it is not detector output or field validation.
