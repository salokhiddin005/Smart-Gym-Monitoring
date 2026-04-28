import math

from smart_gym.core.geometry import get_angle


def test_right_angle() -> None:
    assert math.isclose(get_angle((0, 1), (0, 0), (1, 0)), 90.0, abs_tol=1e-3)


def test_straight_line() -> None:
    assert math.isclose(get_angle((-1, 0), (0, 0), (1, 0)), 180.0, abs_tol=1e-3)


def test_zero_angle() -> None:
    assert math.isclose(get_angle((1, 0), (0, 0), (1, 0)), 0.0, abs_tol=1e-3)
