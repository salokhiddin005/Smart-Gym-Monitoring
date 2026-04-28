"""Command-line entry point.

Subcommands:
    run    (default) — live workout tracker
    stats           — summary or PNG chart of workout history
"""

import argparse
from pathlib import Path

from smart_gym.app import run
from smart_gym.storage import db, stats


def _build_parser() -> argparse.ArgumentParser:
    # Args shared by the implicit "run" command and the explicit `run` subcommand
    run_args = argparse.ArgumentParser(add_help=False)
    run_args.add_argument(
        "--video", type=str, default=None, help="Path to a video file (default: webcam)."
    )
    run_args.add_argument("--camera", type=int, default=0, help="Webcam device index.")
    run_args.add_argument(
        "--exercise",
        choices=["pushup", "pullup", "squat", "bicep_curl"],
        default=None,
        help="Lock to this exercise. Default: auto-detect from pose every frame.",
    )
    run_args.add_argument(
        "--record",
        type=str,
        default=None,
        help=(
            "Path for the annotated MP4 output. If omitted with --video, "
            "auto-saved next to the input as <name>_annotated.mp4."
        ),
    )
    run_args.add_argument(
        "--no-record",
        action="store_true",
        help="Disable auto-recording (only relevant with --video).",
    )
    run_args.add_argument(
        "--no-log",
        action="store_true",
        help="Don't persist reps to the SQLite session database.",
    )
    run_args.add_argument(
        "--db",
        type=str,
        default=None,
        help=f"Custom DB path (default: {db.DEFAULT_DB_PATH}).",
    )

    parser = argparse.ArgumentParser(
        prog="smart-gym",
        description="Real-time workout form checker and rep counter using MediaPipe pose.",
        parents=[run_args],
    )
    sub = parser.add_subparsers(dest="cmd")

    # Explicit `run` subcommand (same args as bare invocation)
    sub.add_parser("run", parents=[run_args], help="Run the live tracker (default).")

    stats_p = sub.add_parser("stats", help="Show workout history stats.")
    stats_p.add_argument("--days", type=int, default=7, help="Window in days (default: 7).")
    stats_p.add_argument(
        "--exercise",
        choices=["pushup", "pullup", "squat", "bicep_curl"],
        default=None,
        help="Filter by exercise.",
    )
    stats_p.add_argument("--plot", type=str, default=None, help="Save chart PNG to this path.")
    stats_p.add_argument(
        "--db",
        type=str,
        default=None,
        help=f"Custom DB path (default: {db.DEFAULT_DB_PATH}).",
    )

    return parser


def _cmd_run(args: argparse.Namespace) -> None:
    source: int | str = args.video if args.video else args.camera

    record = args.record
    if record is None and args.video and not args.no_record:
        # Auto-derive: <input_dir>/<input_stem>_annotated.mp4
        in_path = Path(args.video)
        record = str(in_path.with_name(f"{in_path.stem}_annotated.mp4"))

    db_path = None if args.no_log else (args.db or db.DEFAULT_DB_PATH)
    run(source=source, exercise=args.exercise, record=record, db_path=db_path)


def _cmd_stats(args: argparse.Namespace) -> None:
    conn = db.connect(args.db or db.DEFAULT_DB_PATH)
    try:
        if args.plot:
            stats.render_plot(conn, args.plot, days=args.days, exercise=args.exercise)
            print(f"Saved plot to {args.plot}")
        else:
            print(stats.render_summary(conn, days=args.days, exercise=args.exercise))
    finally:
        conn.close()


def main() -> None:
    parser = _build_parser()
    args = parser.parse_args()
    if args.cmd == "stats":
        _cmd_stats(args)
    else:
        _cmd_run(args)
