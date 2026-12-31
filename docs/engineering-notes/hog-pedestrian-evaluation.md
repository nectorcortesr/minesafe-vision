# Synthetic pedestrian detector evaluation

This CPU-first experiment evaluates OpenCV's built-in HOG + linear SVM person detector on one project-owned synthetic video. It is a diagnostic, not evidence of detector performance in a real mine.

## Run

```bash
python3 -B scripts/perception/run_hog_evaluation.py
PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src python3 -m pytest -p no:cacheprovider tests/perception/test_hog_evaluation.py -q
```

The runner uses `data/clips/annotation_alignment_development.mp4` and its matching annotation CSV if both files are present. When working from the earlier local checkout, it falls back to the copies under `artifacts/perception/hog_diagnostic/`. A partial pair is rejected. The runner verifies each pair against the dataset manifest or against the hashes of the previously generated fixture. The visual positive case is `data/synthetic/hog_generated_pedestrian.png` with its separate manual annotation in `hog_generated_reference.json`.

Outputs are written to `artifacts/perception/hog_evaluation/`: per-frame metrics, all detections, a `video_matches.csv` table linking the original proposal ID to its reference object ID and IoU, visual examples and a JSON manifest with configuration, software versions, hashes, metrics and timing. Generated artifacts are excluded from Git.

## Contracts and metrics

- References and detections use half-open `(x_min, y_min, x_max, y_max)` pixel coordinates. The generated image's manual reference is transformed with the image when resized.
- HOG is person-only; its predictions are labeled `pedestrian` to match the synthetic annotations. The SVM output is a margin, not a calibrated probability.
- For each frame and class, proposals are processed by descending margin. Each is assigned to the unmatched reference with the highest IoU; the threshold is inclusive at 0.50. A reference can be used only once.
- A visible unmatched reference is an FN; an unmatched proposal is an FP. On `NOT_OBSERVED` frames no position is inferred and no FN is counted. Unmatched proposals still count as FP by this benchmark convention and are also reported separately; this does not establish physical absence.
- Precision or recall is `null` when its denominator is zero.
- The 0.25 and 0.50 thresholds filter one identical set of proposals after OpenCV grouping. They are margins, not probabilities. Changing HOG's internal hit threshold may change the grouping and produce a different result.
- Initialization and three warmup frames are separate. Per-frame inference measures `detectMultiScale` including its internal pyramid and grouping, but excludes video decoding, initialization, overlays and disk writes. OpenCL is disabled and OpenCV uses one CPU thread. The same inference times apply to both post-filters.

## Interpretation

On the 60-frame development video, the recorded run has 55 visible references and five `NOT_OBSERVED` frames. HOG produced no matches at IoU >= 0.50. This result documents a failure on simple synthetic shapes; it is not a conclusion about field performance.

The generated image is a **separate exploratory positive case**: it was produced by OpenAI image generation and annotated manually from the visible figure. Several resize widths were tried before selecting 640 pixels, and HOG's grouping threshold is zero for this case. Its single positive match must not be combined with video metrics or treated as a held-out benchmark.

The installed OpenCV version, detector coefficient hash, image/reference hashes and exact command are saved in `summary.json`. OpenCV's [license](https://github.com/opencv/opencv/blob/4.12.0/LICENSE) and [HOG implementation notice](https://github.com/opencv/opencv/blob/4.12.0/modules/objdetect/src/hog.cpp) accompany the installed library. The provenance and terms of the data used to train the bundled coefficients have not been independently established; record them before making claims about that training data or redistributing separate model files.
