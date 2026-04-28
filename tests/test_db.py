from smart_gym.core.rep_counter import Rep
from smart_gym.storage import db


def make_rep() -> Rep:
    return Rep(
        index=1,
        started_at=0.0,
        bottomed_at=1.0,
        completed_at=2.0,
        top_angle=170.0,
        bottom_angle=90.0,
    )


def test_connect_creates_schema() -> None:
    conn = db.connect(":memory:")
    tables = {
        r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
    }
    assert "sessions" in tables
    assert "reps" in tables


def test_session_lifecycle() -> None:
    conn = db.connect(":memory:")
    sid = db.begin_session(conn, "webcam")
    assert sid >= 1

    started, ended = conn.execute(
        "SELECT started_at, ended_at FROM sessions WHERE id = ?", (sid,)
    ).fetchone()
    assert started is not None
    assert ended is None

    db.end_session(conn, sid)
    (ended,) = conn.execute("SELECT ended_at FROM sessions WHERE id = ?", (sid,)).fetchone()
    assert ended is not None


def test_log_rep_persists_metrics() -> None:
    conn = db.connect(":memory:")
    sid = db.begin_session(conn, "webcam")
    rep = make_rep()
    db.log_rep(conn, sid, "pushup", rep, quality=87.5)

    row = conn.execute(
        """
        SELECT exercise, top_angle, bottom_angle, rom_deg,
               descent_s, ascent_s, total_s, quality
        FROM reps WHERE session_id = ?
        """,
        (sid,),
    ).fetchone()

    assert row[0] == "pushup"
    assert row[1] == 170.0
    assert row[2] == 90.0
    assert row[3] == 80.0
    assert row[4] == 1.0
    assert row[5] == 1.0
    assert row[6] == 2.0
    assert row[7] == 87.5


def test_session_context_manager_marks_ended() -> None:
    conn = db.connect(":memory:")
    with db.session(conn, "webcam") as sid:
        assert sid >= 1
        db.log_rep(conn, sid, "pushup", make_rep(), quality=80.0)

    (ended,) = conn.execute("SELECT ended_at FROM sessions WHERE id = ?", (sid,)).fetchone()
    assert ended is not None


def test_session_context_manager_marks_ended_even_on_exception() -> None:
    conn = db.connect(":memory:")
    sid_holder: list[int] = []
    try:
        with db.session(conn, "webcam") as sid:
            sid_holder.append(sid)
            raise RuntimeError("boom")
    except RuntimeError:
        pass

    (ended,) = conn.execute(
        "SELECT ended_at FROM sessions WHERE id = ?", (sid_holder[0],)
    ).fetchone()
    assert ended is not None
