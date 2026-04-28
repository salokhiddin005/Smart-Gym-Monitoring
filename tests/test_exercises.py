"""Cross-exercise invariant checks. Skipped if mediapipe isn't fully installed."""

import pytest

try:
    from smart_gym._mp import PoseLandmark as _  # noqa: F401
except (ImportError, AttributeError) as _exc:  # pragma: no cover
    pytest.skip(f"mediapipe pose unavailable: {_exc}", allow_module_level=True)

from smart_gym.exercises.base import Exercise  # noqa: E402
from smart_gym.exercises.bicep_curl import BicepCurl  # noqa: E402
from smart_gym.exercises.pullup import PullUp  # noqa: E402
from smart_gym.exercises.pushup import PushUp  # noqa: E402
from smart_gym.exercises.squat import Squat  # noqa: E402

ALL_EXERCISES: list[type[Exercise]] = [PushUp, PullUp, Squat, BicepCurl]


@pytest.mark.parametrize("cls", ALL_EXERCISES)
def test_exercise_invariants(cls: type[Exercise]) -> None:
    ex = cls()
    assert ex.name
    assert ex.label
    assert isinstance(ex.accent_color, tuple) and len(ex.accent_color) == 3
    assert ex.target_rom > 0
    lo, hi = ex.ideal_rep_s
    assert 0 < lo < hi
    assert ex.counter.up_thresh > ex.counter.down_thresh


@pytest.mark.parametrize("cls", ALL_EXERCISES)
def test_exercise_reset_clears_history(cls: type[Exercise]) -> None:
    ex = cls()
    ex.counter.update(ex.counter.up_thresh + 5, t=0.0)
    ex.counter.update(ex.counter.down_thresh - 5, t=1.0)
    ex.counter.update(ex.counter.up_thresh + 5, t=2.0)
    assert ex.counter.rep_count == 1
    ex.reset()
    assert ex.counter.rep_count == 0
    assert ex.counter.last_rep is None


def test_unique_names() -> None:
    names = [cls().name for cls in ALL_EXERCISES]
    assert len(names) == len(set(names))


def test_unique_keybind_initials() -> None:
    """Push-up=P, Pull-up=U, Squat=S, Bicep=B — first letter of each must be distinct."""
    initials = {cls.label[0] for cls in ALL_EXERCISES}
    assert len(initials) == len(ALL_EXERCISES)
