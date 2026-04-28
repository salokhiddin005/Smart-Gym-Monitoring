import math

from smart_gym.core.quality import quality_score
from smart_gym.core.rep_counter import Rep


def make_rep(rom: float, total_s: float) -> Rep:
    return Rep(
        index=1,
        started_at=0.0,
        bottomed_at=total_s / 2,
        completed_at=total_s,
        top_angle=170.0,
        bottom_angle=170.0 - rom,
    )


def test_perfect_rep_scores_100() -> None:
    rep = make_rep(rom=80, total_s=2.0)
    assert math.isclose(
        quality_score(rep, target_rom=80, ideal_rep_s=(1.5, 4.0)),
        100.0,
        abs_tol=1e-6,
    )


def test_shallow_rom_lowers_score() -> None:
    rep = make_rep(rom=40, total_s=2.0)  # half ROM, perfect tempo
    # rom_score = 50, tempo_score = 100 → 0.6*50 + 0.4*100 = 70
    assert math.isclose(
        quality_score(rep, target_rom=80, ideal_rep_s=(1.5, 4.0)),
        70.0,
        abs_tol=1e-6,
    )


def test_too_fast_penalized() -> None:
    rep = make_rep(rom=80, total_s=0.5)  # third of the lower bound
    score = quality_score(rep, target_rom=80, ideal_rep_s=(1.5, 4.0))
    # Full ROM but rushed tempo → must be lower than perfect
    assert score < 80


def test_overcomplete_rom_caps_at_100() -> None:
    rep = make_rep(rom=120, total_s=2.0)  # 150% of target
    assert math.isclose(
        quality_score(rep, target_rom=80, ideal_rep_s=(1.5, 4.0)),
        100.0,
        abs_tol=1e-6,
    )


def test_too_slow_floored_at_50_tempo() -> None:
    rep = make_rep(rom=80, total_s=20.0)  # paused mid-rep
    # tempo_score floored at 50, rom=100 → 0.6*100 + 0.4*50 = 80
    assert math.isclose(
        quality_score(rep, target_rom=80, ideal_rep_s=(1.5, 4.0)),
        80.0,
        abs_tol=1e-6,
    )
