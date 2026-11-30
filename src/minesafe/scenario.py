"""Shared deterministic motion used to render and simulate perception."""


def pedestrian_footpoint(frame_index: int) -> tuple[int, int]:
    """Return the synthetic support-point trajectory in image pixels."""
    return 120 + 4 * frame_index, 220
