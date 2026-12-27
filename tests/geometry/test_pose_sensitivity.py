import numpy as np
from minesafe.geometry.pose_sensitivity import evaluate, ground_point, load_config, summary


def test_recalibration_and_distance_sensitivity():
    _, _, _, _, rows = evaluate(load_config())
    results = summary(rows)
    assert all(results[str(y)]['rmse_b_m'] < 0.01 for y in (5, 10, 20, 30))
    assert results['5']['rmse_a_m'] > 0.5
    assert results['10']['max_displacement_m'] < 0.25
    assert results['20']['max_displacement_m'] > 0.25
    assert results['30']['max_displacement_m'] > results['20']['max_displacement_m']
    assert all(row['status'] == 'OK' for row in rows)


def test_vertical_perturbation_crosses_horizon():
    _, H, horizon, sign, _ = evaluate(load_config())
    assert ground_point(H, (320, horizon + 1), horizon, sign) is not None
    assert ground_point(H, (320, horizon - 1), horizon, sign) is None
    assert ground_point(H, (320, horizon), horizon, sign) is None
