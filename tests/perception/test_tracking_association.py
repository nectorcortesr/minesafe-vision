from minesafe.perception.tracking_benchmark import DEFAULT_CONFIG, DEFAULT_DETECTION_CONFIG, _make_runs
from minesafe.perception.tracker import (
    Detection,
    TemporalAssociator,
    TrackerConfig,
    optimal_one_to_one_assignment,
)


def test_detection_boxes_have_native_pixel_coordinates_and_alternating_order() -> None:
    config, _, runs = _make_runs(DEFAULT_CONFIG, DEFAULT_DETECTION_CONFIG, None)
    nominal = runs[0]
    frame0, frame1, hidden = nominal.input_frames[0], nominal.input_frames[1], nominal.input_frames[9]

    assert config.fps == 20
    assert frame0.source.timestamp_s == 0.0
    assert frame0.detections_xyxy == ((90, 140, 110, 180), (250, 144, 270, 184))
    assert frame1.detections_xyxy == ((242, 144, 262, 184), (98, 140, 118, 180))
    assert hidden.detections_xyxy == ()
    assert all(not hasattr(detection, "identity") for detection in frame0.detections_xyxy)


def test_nominal_trackers_reassociate_after_three_missing_frames() -> None:
    _, _, runs = _make_runs(DEFAULT_CONFIG, DEFAULT_DETECTION_CONFIG, None)
    nominal = runs[0]
    last = nominal.metrics["last_position"]
    velocity = nominal.metrics["constant_velocity"]

    assert (last.associated_visible_observations, last.visible_reference_observations) == (34, 34)
    assert (velocity.associated_visible_observations, velocity.visible_reference_observations) == (34, 34)
    assert last.coverage == velocity.coverage == 1.0
    assert last.id_switches == 2
    assert velocity.id_switches == 0
    assert all(
        item.association_type == "reassociated"
        for item in last.tracking_frames[12].observations
    )
    assert all(
        item.association_type == "reassociated"
        for item in velocity.tracking_frames[12].observations
    )


def test_max_missing_two_expires_on_frame_eleven_and_rebirth_is_recorded() -> None:
    _, max_missing, runs = _make_runs(DEFAULT_CONFIG, DEFAULT_DETECTION_CONFIG, 2)
    nominal = runs[0]
    assert max_missing == 2
    for method in ("last_position", "constant_velocity"):
        result = nominal.metrics[method]
        assert result.expiration_events == ((11, 1), (11, 2))
        switch_rows = [record for record in result.records if record.id_switch]
        assert len(switch_rows) == 2
        assert {record.frame_index for record in switch_rows} == {12}
        assert {record.id_switch_reason for record in switch_rows} == {"new_track_after_expiry"}
        assert {record.observed_track_id for record in switch_rows} == {3, 4}


def test_default_lifecycle_expires_after_fourth_consecutive_missing_frame() -> None:
    tracker = TemporalAssociator(TrackerConfig("last_position", max_missing_frames=3))
    detection = Detection((90, 140, 110, 180), (100.0, 180.0))
    tracker.update(0, 0.0, [detection])
    tracker.update(0 + 1, 0.05, [])
    tracker.update(0 + 2, 0.10, [])
    third_missing = tracker.update(0 + 3, 0.15, [])
    fourth_missing = tracker.update(0 + 4, 0.20, [])

    assert third_missing.expired_track_ids == ()
    assert fourth_missing.expired_track_ids == (1,)
    assert fourth_missing.predictions[0].missing_frames == 4


def test_one_to_one_assignment_is_order_independent_and_respects_gate() -> None:
    targets = {1: (0.0, 0.0), 2: (10.0, 0.0)}
    gates = {1: 20.0, 2: 20.0}
    first_order = optimal_one_to_one_assignment([1, 2], [(9.0, 0.0), (1.0, 0.0)], targets, gates)
    reversed_order = optimal_one_to_one_assignment([1, 2], [(1.0, 0.0), (9.0, 0.0)], targets, gates)

    assert len(first_order) == len(reversed_order) == 2
    assigned_positions = lambda pairs, points: {
        track_id: points[detection_index] for track_id, detection_index, _ in pairs
    }
    assert assigned_positions(first_order, [(9.0, 0.0), (1.0, 0.0)]) == {
        1: (1.0, 0.0),
        2: (9.0, 0.0),
    }
    assert assigned_positions(reversed_order, [(1.0, 0.0), (9.0, 0.0)]) == {
        1: (1.0, 0.0),
        2: (9.0, 0.0),
    }
    assert optimal_one_to_one_assignment([1], [(40.0, 0.0)], targets, {1: 20.0}) == ()


def test_turnaround_during_occlusion_breaks_velocity_extrapolation() -> None:
    _, _, runs = _make_runs(DEFAULT_CONFIG, DEFAULT_DETECTION_CONFIG, None)
    turnaround = runs[1]
    assert turnaround.metrics["last_position"].id_switches == 0
    assert turnaround.metrics["constant_velocity"].id_switches == 2
    assert turnaround.metrics["last_position"].coverage == 1.0
    assert turnaround.metrics["constant_velocity"].coverage == 1.0
    assert all(
        not frame.source.references[0].visible
        for frame in turnaround.input_frames[9:12]
    )
