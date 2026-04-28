"""SQLite persistence for workout sessions and reps."""

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from smart_gym.core.rep_counter import Rep

DEFAULT_DB_PATH: Path = Path.home() / ".smart-gym" / "sessions.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    started_at TEXT NOT NULL,
    ended_at   TEXT,
    source     TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS reps (
    id            INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id    INTEGER NOT NULL REFERENCES sessions(id),
    exercise      TEXT NOT NULL,
    completed_at  TEXT NOT NULL,
    top_angle     REAL NOT NULL,
    bottom_angle  REAL NOT NULL,
    rom_deg       REAL NOT NULL,
    descent_s     REAL NOT NULL,
    ascent_s      REAL NOT NULL,
    total_s       REAL NOT NULL,
    quality       REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_reps_session      ON reps(session_id);
CREATE INDEX IF NOT EXISTS idx_reps_exercise     ON reps(exercise);
CREATE INDEX IF NOT EXISTS idx_reps_completed_at ON reps(completed_at);
"""


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def connect(path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Open the sessions DB, creating the file and parent dirs if needed."""
    if isinstance(path, Path):
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.executescript(SCHEMA)
    conn.commit()
    return conn


def begin_session(conn: sqlite3.Connection, source: str) -> int:
    cur = conn.execute(
        "INSERT INTO sessions (started_at, source) VALUES (?, ?)",
        (_now_iso(), source),
    )
    conn.commit()
    return int(cur.lastrowid or 0)


def end_session(conn: sqlite3.Connection, session_id: int) -> None:
    conn.execute(
        "UPDATE sessions SET ended_at = ? WHERE id = ?",
        (_now_iso(), session_id),
    )
    conn.commit()


def log_rep(
    conn: sqlite3.Connection,
    session_id: int,
    exercise: str,
    rep: Rep,
    quality: float,
) -> None:
    conn.execute(
        """
        INSERT INTO reps (
            session_id, exercise, completed_at,
            top_angle, bottom_angle, rom_deg,
            descent_s, ascent_s, total_s, quality
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            session_id,
            exercise,
            _now_iso(),
            rep.top_angle,
            rep.bottom_angle,
            rep.rom_deg,
            rep.descent_s,
            rep.ascent_s,
            rep.total_s,
            quality,
        ),
    )
    conn.commit()


@contextmanager
def session(conn: sqlite3.Connection, source: str) -> Iterator[int]:
    """Wraps a session row's begin/end around a workout."""
    sid = begin_session(conn, source)
    try:
        yield sid
    finally:
        try:
            end_session(conn, sid)
        except sqlite3.Error:
            pass
