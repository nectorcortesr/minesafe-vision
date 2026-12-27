import numpy as np
import pytest
from minesafe.geometry.footpoint_projection import FIT, compute, estimate_homography, project


def test_projection_support_point_and_box_center():
    _, _, _, _, metrics = compute(1.7)
    assert metrics['B']['position_rmse_m'] < 0.01
    assert metrics['B']['distance_mae_m'] < 0.01
    assert metrics['A']['position_rmse_m'] > 2
    assert metrics['A']['distance_mae_m'] > 1


def test_collinear_calibration_is_rejected():
    with pytest.raises(ValueError, match='Invalid calibration'):
        estimate_homography([[0,0],[1,0],[2,0],[3,0]], FIT)


def test_ground_axis_polarity():
    h, *_ = compute(1.7)
    import cv2
    image = project(np.array([[-1,5],[1,5],[0,8]],dtype=float))
    ground = cv2.perspectiveTransform(image.reshape(-1,1,2), h).reshape(-1,2)
    assert ground[0,0] < ground[1,0]
    assert ground[2,1] > ground[0,1]
