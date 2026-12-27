.PHONY: demo demo-export camera-reprojection camera-reprojection-export camera-distortion-replay \
	resize-diagnostic resize-export ground-projection ground-projection-export \
	detection-benchmark detection-export tracking-benchmark tracking-export \
	uncertainty-analysis uncertainty-export event-benchmark event-export replay-profile \
	configuration-replay configuration-export dataset-readiness annotation-alignment \
	annotation-export visibility-diagnostics visibility-export pixel-intrusion intrusion-export \
	prepare-synthetic-data test

demo:
	python3 scripts/replay/run_synthetic_demo.py

demo-export:
	python3 scripts/replay/run_synthetic_demo.py --headless --missing-frame 25

camera-reprojection:
	python3 scripts/camera/run_reprojection_diagnostic.py

camera-reprojection-export:
	python3 scripts/camera/run_reprojection_diagnostic.py --headless

camera-distortion-replay:
	python3 scripts/camera/run_distortion_replay.py

resize-diagnostic:
	python3 scripts/geometry/run_resize_diagnostic.py

resize-export:
	python3 scripts/geometry/run_resize_diagnostic.py --headless

ground-projection:
	python3 scripts/geometry/run_ground_projection.py

ground-projection-export:
	python3 scripts/geometry/run_ground_projection.py --headless

detection-benchmark:
	python3 scripts/perception/run_detection_benchmark.py

detection-export:
	python3 scripts/perception/run_detection_benchmark.py --headless

tracking-benchmark:
	python3 scripts/perception/run_tracking_benchmark.py

tracking-export:
	python3 scripts/perception/run_tracking_benchmark.py --headless

uncertainty-analysis:
	python3 scripts/evaluation/run_uncertainty_replay.py

uncertainty-export:
	python3 scripts/evaluation/run_uncertainty_replay.py --headless

event-benchmark:
	python3 scripts/evaluation/run_event_benchmark.py

event-export:
	python3 scripts/evaluation/run_event_benchmark.py --headless

replay-profile:
	python3 scripts/evaluation/run_profiling_benchmark.py

configuration-replay:
	python3 scripts/replay/run_configuration_replay.py

configuration-export:
	python3 scripts/replay/run_configuration_replay.py --headless

dataset-readiness:
	python3 scripts/datasets/run_readiness_check.py

annotation-alignment:
	python3 scripts/intrusion/run_annotation_alignment.py

annotation-export:
	python3 scripts/intrusion/run_annotation_alignment.py --headless

visibility-diagnostics:
	python3 scripts/intrusion/run_visibility_diagnostics.py

visibility-export:
	python3 scripts/intrusion/run_visibility_diagnostics.py --headless

pixel-intrusion:
	python3 scripts/intrusion/run_pixel_baseline.py

intrusion-export:
	python3 scripts/intrusion/run_pixel_baseline.py --headless

prepare-synthetic-data:
	python3 scripts/intrusion/run_annotation_alignment.py --generate-data-only

test: prepare-synthetic-data
	PYTHONPATH=src python3 -m pytest

ground-footpoint:
	python3 scripts/geometry/run_footpoint_projection.py

ground-footpoint-export:
	python3 scripts/geometry/run_footpoint_projection.py --headless

pose-sensitivity:
	python3 scripts/geometry/run_pose_sensitivity.py

pose-sensitivity-export:
	python3 scripts/geometry/run_pose_sensitivity.py --headless
