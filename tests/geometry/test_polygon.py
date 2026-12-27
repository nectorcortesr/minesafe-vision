from minesafe.geometry.polygon import evaluate_detection, point_in_polygon_inclusive
from minesafe.domain.models import Detection, ZoneStatus


ZONE = ((200, 150), (320, 150), (320, 260), (200, 260))


def detection_at(point: tuple[int, int]) -> Detection:
    x, y = point
    return Detection(1, "person", 0.98, (x - 8, y - 42, x + 8, y), point)


def test_exterior_point_is_outside() -> None:
    assert evaluate_detection(detection_at((196, 220)), ZONE) is ZoneStatus.OUTSIDE


def test_boundary_point_is_inside() -> None:
    assert point_in_polygon_inclusive((200, 220), ZONE)
    assert evaluate_detection(detection_at((200, 220)), ZONE) is ZoneStatus.INSIDE


def test_interior_point_is_inside() -> None:
    assert evaluate_detection(detection_at((240, 220)), ZONE) is ZoneStatus.INSIDE


def test_missing_detection_is_unknown() -> None:
    assert evaluate_detection(None, ZONE) is ZoneStatus.UNKNOWN
