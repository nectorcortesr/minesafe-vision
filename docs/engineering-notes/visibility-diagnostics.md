# Frame-level visibility diagnostics

The visibility viewer uses the synthetic west haul-road sequence (60 frames, 20 FPS). Video and simulator-reference labels are separate inputs joined by `(sequence_id, frame_id)`.

## Reproduction

```bash
make annotation-export
make test
make visibility-export
```

The recorded sample has its first `VISIBLE → NOT_OBSERVED` transition at frame 20 (1.00 s) and first recovery at frame 25 (1.25 s). Reordering complete annotation rows leaves the keyed timeline unchanged. Removing a frame row is rejected before overlay rendering. An isolated label edit at frame 12 removes its reference box while leaving the original video pixels untouched.

Evidence is grouped under `artifacts/intrusion/visibility/`. These values describe a locally generated synthetic replay, not real-camera visibility.
