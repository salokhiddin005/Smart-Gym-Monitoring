"""Read-side queries and rendering for workout history."""

import sqlite3
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path


@dataclass(frozen=True)
class DailyTotals:
    date: str  # YYYY-MM-DD (UTC)
    exercise: str
    rep_count: int
    avg_quality: float


def _cutoff_iso(days: int) -> str:
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    return cutoff.isoformat(timespec="seconds")


def total_reps(conn: sqlite3.Connection, exercise: str | None = None) -> int:
    if exercise:
        row = conn.execute("SELECT COUNT(*) FROM reps WHERE exercise = ?", (exercise,)).fetchone()
    else:
        row = conn.execute("SELECT COUNT(*) FROM reps").fetchone()
    return int(row[0] or 0)


def session_count(conn: sqlite3.Connection) -> int:
    row = conn.execute("SELECT COUNT(*) FROM sessions").fetchone()
    return int(row[0] or 0)


def daily_totals(
    conn: sqlite3.Connection,
    days: int = 7,
    exercise: str | None = None,
) -> list[DailyTotals]:
    where_exercise = "AND exercise = ?" if exercise else ""
    params: tuple[object, ...] = (_cutoff_iso(days),)
    if exercise:
        params = (*params, exercise)
    rows = conn.execute(
        f"""
        SELECT date(completed_at) AS day,
               exercise,
               COUNT(*)            AS reps,
               AVG(quality)        AS avg_q
        FROM reps
        WHERE completed_at >= ? {where_exercise}
        GROUP BY day, exercise
        ORDER BY day ASC, exercise ASC
        """,
        params,
    ).fetchall()
    return [
        DailyTotals(date=r[0], exercise=r[1], rep_count=r[2], avg_quality=float(r[3]))
        for r in rows
    ]


def render_summary(
    conn: sqlite3.Connection,
    days: int = 7,
    exercise: str | None = None,
) -> str:
    """ASCII summary suitable for the CLI."""
    lines = ["Smart Gym Monitoring — Stats", ""]

    total = total_reps(conn, exercise)
    sessions = session_count(conn)
    suffix = f" ({exercise} only)" if exercise else ""
    lines.append(f"Total: {total} reps across {sessions} session(s){suffix}")
    lines.append("")

    daily = daily_totals(conn, days=days, exercise=exercise)
    if not daily:
        lines.append(f"No reps in the last {days} day(s).")
        return "\n".join(lines)

    by_exercise: dict[str, int] = {}
    quality_by_ex: dict[str, list[float]] = {}
    for row in daily:
        by_exercise[row.exercise] = by_exercise.get(row.exercise, 0) + row.rep_count
        quality_by_ex.setdefault(row.exercise, []).append(row.avg_quality)

    max_count = max(by_exercise.values())
    bar_width = 20

    lines.append(f"Last {days} day(s):")
    for ex, count in sorted(by_exercise.items()):
        filled = int(bar_width * count / max_count)
        bar = "█" * filled + "░" * (bar_width - filled)
        lines.append(f"  {ex:<8} {bar}  {count}")

    lines.append("")
    lines.append(f"Avg quality (last {days} day(s)):")
    for ex, qs in sorted(quality_by_ex.items()):
        avg = sum(qs) / len(qs)
        lines.append(f"  {ex:<8} {avg:.1f}")

    return "\n".join(lines)


def render_plot(
    conn: sqlite3.Connection,
    out_path: Path | str,
    days: int = 30,
    exercise: str | None = None,
) -> None:
    """Render daily reps and avg quality to a PNG via matplotlib."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    daily = daily_totals(conn, days=days, exercise=exercise)
    if not daily:
        raise RuntimeError(f"No reps in the last {days} day(s) — nothing to plot.")

    by_ex: dict[str, list[DailyTotals]] = {}
    for row in daily:
        by_ex.setdefault(row.exercise, []).append(row)

    fig, (ax_count, ax_qual) = plt.subplots(2, 1, figsize=(10, 6), sharex=True)
    for ex, rows in sorted(by_ex.items()):
        ax_count.plot([r.date for r in rows], [r.rep_count for r in rows], marker="o", label=ex)
        ax_qual.plot([r.date for r in rows], [r.avg_quality for r in rows], marker="o", label=ex)

    ax_count.set_ylabel("Reps per day")
    ax_count.set_title(f"Smart Gym Monitoring — last {days} days")
    ax_count.legend()
    ax_count.grid(True, alpha=0.3)

    ax_qual.set_ylabel("Avg quality (0-100)")
    ax_qual.set_xlabel("Date (UTC)")
    ax_qual.set_ylim(0, 100)
    ax_qual.legend()
    ax_qual.grid(True, alpha=0.3)

    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close(fig)
