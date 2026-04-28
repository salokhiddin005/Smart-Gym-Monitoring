from smart_gym.core.smoothing import OneEuroFilter


def test_first_value_passes_through() -> None:
    f = OneEuroFilter()
    assert f(10.0, t=0.0) == 10.0


def test_smooths_step_input() -> None:
    f = OneEuroFilter(mincutoff=1.0, beta=0.0)
    f(0.0, t=0.0)
    y1 = f(100.0, t=1 / 30)
    y2 = f(100.0, t=2 / 30)
    y3 = f(100.0, t=3 / 30)
    # Each subsequent sample eases monotonically toward the target
    assert 0.0 < y1 < 100.0
    assert y1 < y2 < 100.0
    assert y2 < y3 < 100.0


def test_reset_clears_state() -> None:
    f = OneEuroFilter()
    f(10.0, t=0.0)
    f(20.0, t=0.1)
    f.reset()
    assert f(99.0, t=0.0) == 99.0


def test_high_velocity_reduces_smoothing() -> None:
    # With beta>0, fast motion should track the input more closely than slow motion does.
    fast = OneEuroFilter(mincutoff=0.5, beta=1.0)
    slow = OneEuroFilter(mincutoff=0.5, beta=1.0)
    fast(0.0, t=0.0)
    slow(0.0, t=0.0)
    fast_out = fast(100.0, t=1 / 30)
    slow_out = slow(1.0, t=1 / 30)
    # Fast input is closer (in fraction terms) to its target than slow input is to its.
    assert fast_out / 100.0 > slow_out / 1.0
