import sqlite3

from smart_gym.core.rep_counter import Rep
from smart_gym.storage import db, stats


def insert_rep(conn: sqlite3.Connection, sid: int, exercise: str, quality: float) -> None:
    db.log_rep(
        conn,
        sid,
        exercise,
        Rep(
            index=1,
            started_at=0.0,
            bottomed_at=1.0,
            completed_at=2.0,
            top_angle=170.0,
            bottom_angle=90.0,
        ),
        quality=quality,
    )


def test_total_reps_overall_and_filtered() -> None:
    conn = db.connect(":memory:")
    sid = db.begin_session(conn, "test")
    for q in (80.0, 90.0, 70.0):
        insert_rep(conn, sid, "pushup", q)
    insert_rep(conn, sid, "pullup", 75.0)

    assert stats.total_reps(conn) == 4
    assert stats.total_reps(conn, exercise="pushup") == 3
    assert stats.total_reps(conn, exercise="pullup") == 1


def test_session_count() -> None:
    conn = db.connect(":memory:")
    db.begin_session(conn, "a")
    db.begin_session(conn, "b")
    assert stats.session_count(conn) == 2


def test_daily_totals_aggregates_by_exercise() -> None:
    conn = db.connect(":memory:")
    sid = db.begin_session(conn, "test")
    for q in (80.0, 100.0, 60.0):
        insert_rep(conn, sid, "pushup", q)
    insert_rep(conn, sid, "pullup", 90.0)

    rows = stats.daily_totals(conn, days=30)
    by_ex = {r.exercise: r for r in rows}
    assert by_ex["pushup"].rep_count == 3
    assert by_ex["pushup"].avg_quality == 80.0
    assert by_ex["pullup"].rep_count == 1
    assert by_ex["pullup"].avg_quality == 90.0


def test_daily_totals_respects_exercise_filter() -> None:
    conn = db.connect(":memory:")
    sid = db.begin_session(conn, "test")
    insert_rep(conn, sid, "pushup", 80.0)
    insert_rep(conn, sid, "pullup", 70.0)

    rows = stats.daily_totals(conn, days=30, exercise="pullup")
    assert len(rows) == 1
    assert rows[0].exercise == "pullup"


def test_render_summary_with_no_data() -> None:
    conn = db.connect(":memory:")
    text = stats.render_summary(conn, days=7)
    assert "0 reps" in text
    assert "No reps in the last 7 day(s)" in text


def test_render_summary_with_data_includes_totals() -> None:
    conn = db.connect(":memory:")
    sid = db.begin_session(conn, "test")
    for q in (80.0, 90.0):
        insert_rep(conn, sid, "pushup", q)

    text = stats.render_summary(conn, days=7)
    assert "2 reps" in text
    assert "pushup" in text
    assert "85.0" in text  # mean quality
