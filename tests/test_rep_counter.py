from smart_gym.core.rep_counter import RepCounter


def test_rep_counts_only_after_returning_up() -> None:
    c = RepCounter(up_thresh=155, down_thresh=90)
    c.update(170, t=0.0)  # top
    c.update(80, t=1.0)  # entered down — not yet counted
    assert c.rep_count == 0
    c.update(170, t=2.0)  # back up → rep complete
    assert c.rep_count == 1
    assert c.stage == "up"


def test_no_double_count_while_down() -> None:
    c = RepCounter(up_thresh=155, down_thresh=90)
    c.update(170, t=0.0)
    c.update(80, t=1.0)
    c.update(75, t=1.5)
    assert c.rep_count == 0
    assert c.stage == "down"


def test_full_two_rep_cycle() -> None:
    c = RepCounter(up_thresh=155, down_thresh=90)
    for i, angle in enumerate((170, 80, 170, 80, 170)):
        c.update(angle, t=float(i))
    assert c.rep_count == 2


def test_rep_records_rom_and_timing() -> None:
    c = RepCounter(up_thresh=155, down_thresh=90)
    c.update(170, t=0.0)  # top
    c.update(80, t=1.0)  # entered down: descent_start = 1.0
    c.update(70, t=1.5)  # deepest point: bottom_t = 1.5
    c.update(170, t=3.0)  # back to top: completed at 3.0

    rep = c.last_rep
    assert rep is not None
    assert rep.bottom_angle == 70
    assert rep.top_angle == 170
    assert rep.rom_deg == 100
    assert rep.descent_s == 0.5
    assert rep.ascent_s == 1.5
    assert rep.total_s == 2.0


def test_subsequent_rep_does_not_inherit_previous_top() -> None:
    c = RepCounter(up_thresh=155, down_thresh=90)
    # Rep 1 peaks notably higher than rep 2 — proves we reset between reps
    c.update(180, t=0.0)
    c.update(80, t=1.0)
    c.update(170, t=2.0)  # rep 1 completes
    c.update(175, t=2.5)  # rep 2's distinct peak
    c.update(80, t=3.5)
    c.update(160, t=4.5)  # rep 2 completes
    assert c.history[0].top_angle == 180
    # Without per-rep reset this would be inherited as 180; correct value is 175.
    assert c.history[1].top_angle == 175


def test_reset_clears_history() -> None:
    c = RepCounter(up_thresh=155, down_thresh=90)
    c.update(170, t=0.0)
    c.update(80, t=1.0)
    c.update(170, t=2.0)
    c.reset()
    assert c.rep_count == 0
    assert c.last_rep is None
    assert c.stage == "up"
