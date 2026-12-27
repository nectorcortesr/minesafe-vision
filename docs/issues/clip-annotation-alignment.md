# Draft issue: validate clip-to-annotation alignment

**Status:** local draft only; no issue has been opened.

## Goal

Before evaluating perception performance, open a readable sample and connect a decoded video frame to its annotation. Record source, access terms, sequence identity, sensor fields, and time base.

## Available and planned sources

- **Synthetic baseline:** deterministic OpenCV sequences with simulator annotations stored separately from image inputs.
- **Controlled capture:** planned for an access-approved space with measured ground marks and no operating vehicles. Record camera setup, timestamps, participant authorization, and annotation provenance.
- **JRDB external evaluation:** the [official dataset page](https://jrdb.erc.monash.edu/dataset/) requires account access for downloads and publishes CC BY-NC-SA 3.0 terms. Local download, archive size, and sample readability remain unverified. JRDB boxes and tracks do not define mine-specific zone-crossing events.

## Acceptance criteria

- Verify access and applicable terms for the selected source.
- Record archive size, session/sequence ID, sensors, and time base when available.
- Open one sample frame and its annotation file locally.
- Link a frame ID and timestamp to the matching annotation key.
- Keep complete sessions within a single dataset split and validate the manifest.
- If access or terms prevent use, continue with synthetic sequences or an authorized controlled capture.

## Local reproduction

```bash
make annotation-export
make test
```

The synthetic development frame 12 and occluded frame 22 are aligned by `(sequence_id, frame_id)`. Swapping the two complete CSV rows causes two mismatches with the deliberately position-based experiment and zero with keyed lookup. No external sample is currently available locally.
