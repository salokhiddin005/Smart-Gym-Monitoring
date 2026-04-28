"""Tests for heuristic exercise classification. Skipped if mediapipe is partial."""

import pytest

try:
    from smart_gym._mp import PoseLandmark as PL
except (ImportError, AttributeError) as _exc:  # pragma: no cover
    pytest.skip(f"mediapipe pose unavailable: {_exc}", allow_module_level=True)

from smart_gym.exercises.detector import (  # noqa: E402
    ExerciseDetector,
    classify_frame,
)


class FakeLandmark:
    def __init__(self, x: float, y: float, visibility: float = 1.0) -> None:
        self.x = x
        self.y = y
        self.visibility = visibility


def _full_lms(overrides: dict) -> dict:
    """Build a landmarks dict, defaulting unspecified keys to invisible."""
    return {idx: overrides.get(idx, FakeLandmark(0.5, 0.5, visibility=0.0)) for idx in PL}


def _pushup_lms() -> dict:
    # Body lying horizontal: hip displaced from shoulder along x, similar y
    return _full_lms(
        {
            PL.LEFT_SHOULDER: FakeLandmark(0.3, 0.5),
            PL.LEFT_HIP: FakeLandmark(0.6, 0.5),
            PL.LEFT_KNEE: FakeLandmark(0.8, 0.5),
            PL.LEFT_ANKLE: FakeLandmark(0.9, 0.5),
            PL.LEFT_ELBOW: FakeLandmark(0.25, 0.5),
            PL.LEFT_WRIST: FakeLandmark(0.2, 0.55),
            PL.RIGHT_WRIST: FakeLandmark(0.2, 0.55),
        }
    )


def _pullup_lms() -> dict:
    # Vertical body, wrists clearly above shoulders
    return _full_lms(
        {
            PL.LEFT_SHOULDER: FakeLandmark(0.5, 0.4),
            PL.LEFT_HIP: FakeLandmark(0.5, 0.6),
            PL.LEFT_KNEE: FakeLandmark(0.5, 0.75),
            PL.LEFT_ANKLE: FakeLandmark(0.5, 0.9),
            PL.LEFT_ELBOW: FakeLandmark(0.5, 0.3),
            PL.LEFT_WRIST: FakeLandmark(0.5, 0.2),
            PL.RIGHT_WRIST: FakeLandmark(0.5, 0.2),
        }
    )


def _squat_lms() -> dict:
    # Vertical body, hands near hip, knee bent so hip-knee-ankle is acute
    return _full_lms(
        {
            PL.LEFT_SHOULDER: FakeLandmark(0.5, 0.3),
            PL.LEFT_HIP: FakeLandmark(0.5, 0.5),
            PL.LEFT_KNEE: FakeLandmark(0.45, 0.5),
            PL.LEFT_ANKLE: FakeLandmark(0.5, 0.8),
            PL.LEFT_ELBOW: FakeLandmark(0.5, 0.45),
            PL.LEFT_WRIST: FakeLandmark(0.5, 0.55),
            PL.RIGHT_WRIST: FakeLandmark(0.5, 0.55),
        }
    )


def _curl_lms() -> dict:
    # Vertical body, knees straight, wrists at hip height
    return _full_lms(
        {
            PL.LEFT_SHOULDER: FakeLandmark(0.5, 0.3),
            PL.LEFT_HIP: FakeLandmark(0.5, 0.5),
            PL.LEFT_KNEE: FakeLandmark(0.5, 0.7),
            PL.LEFT_ANKLE: FakeLandmark(0.5, 0.9),
            PL.LEFT_ELBOW: FakeLandmark(0.5, 0.45),
            PL.LEFT_WRIST: FakeLandmark(0.5, 0.55),
            PL.RIGHT_WRIST: FakeLandmark(0.5, 0.55),
        }
    )


def test_classifies_pushup_for_horizontal_body() -> None:
    assert classify_frame(_pushup_lms()) == "pushup"


def test_classifies_pullup_for_overhead_grip() -> None:
    assert classify_frame(_pullup_lms()) == "pullup"


def test_classifies_squat_for_bent_knees() -> None:
    assert classify_frame(_squat_lms()) == "squat"


def test_classifies_bicep_curl_for_standing_arms() -> None:
    assert classify_frame(_curl_lms()) == "bicep_curl"


def test_returns_none_when_landmarks_invisible() -> None:
    assert classify_frame(_full_lms({})) is None


def test_detector_requires_minimum_confidence() -> None:
    detector = ExerciseDetector(window_size=10, min_confidence=5)
    lms = _pushup_lms()
    for _ in range(4):
        assert detector.update(lms) is None
    assert detector.update(lms) == "pushup"


def test_detector_majority_vote_resists_outliers() -> None:
    detector = ExerciseDetector(window_size=10, min_confidence=6)
    pushup = _pushup_lms()
    squat = _squat_lms()
    # 6 push-ups in a row → committed
    for _ in range(6):
        last = detector.update(pushup)
    assert last == "pushup"
    # 2 stray squat frames don't flip the call
    for _ in range(2):
        last = detector.update(squat)
    assert last == "pushup"


def test_detector_reset_clears_window() -> None:
    detector = ExerciseDetector(window_size=10, min_confidence=5)
    for _ in range(5):
        detector.update(_pushup_lms())
    detector.reset()
    assert detector.update(_squat_lms()) is None  # window has 1 squat, below threshold
