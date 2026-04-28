"""Camera capture loop, exercise dispatch, and per-rep persistence."""

import sqlite3
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import cv2

# Codecs preferred in order: H.264 (best quality/size) → mp4v (broad fallback)
_PREFERRED_CODECS = ("avc1", "H264", "mp4v")


def _open_writer(path: str, fps: float, w: int, h: int) -> tuple[Any, str]:
    """Open a VideoWriter trying H.264 first, falling back to mp4v.

    OpenCV's H.264 support depends on the FFmpeg backend the wheel was built
    against, so we probe each codec until one yields an opened writer.
    """
    for codec in _PREFERRED_CODECS:
        fourcc = cv2.VideoWriter_fourcc(*codec)
        writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
        if writer.isOpened():
            return writer, codec
    raise RuntimeError(f"Could not open any video codec for {path}")

from smart_gym._mp import POSE_CONNECTIONS, DrawingSpec, Pose, draw_landmarks
from smart_gym.config import (
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    MIN_DETECTION_CONFIDENCE,
    MIN_TRACKING_CONFIDENCE,
)
from smart_gym.exercises.base import Exercise
from smart_gym.exercises.bicep_curl import BicepCurl
from smart_gym.exercises.detector import ExerciseDetector
from smart_gym.exercises.pullup import PullUp
from smart_gym.exercises.pushup import PushUp
from smart_gym.exercises.squat import Squat
from smart_gym.storage import db
from smart_gym.ui.overlay import draw_arm_angles, draw_controls_hint, draw_ui


@contextmanager
def _maybe_session(
    db_path: Path | str | None, source_label: str
) -> Iterator[tuple[sqlite3.Connection | None, int]]:
    """Open + begin a session if a DB path was given; yield (conn, session_id) or (None, 0)."""
    if db_path is None:
        yield None, 0
        return
    try:
        conn = db.connect(db_path)
        sid = db.begin_session(conn, source_label)
    except sqlite3.Error as e:
        print(f"Warning: DB unavailable ({e}). Running without rep logging.", file=sys.stderr)
        yield None, 0
        return
    try:
        yield conn, sid
    finally:
        try:
            db.end_session(conn, sid)
        except sqlite3.Error:
            pass
        conn.close()


def run(
    source: int | str = 0,
    exercise: str | None = None,
    record: str | None = None,
    db_path: Path | str | None = None,
) -> None:
    """Run the capture loop.

    Args:
        source: webcam index (int) or path to a video file (str).
        exercise: lock to this mode (one of "pushup"/"pullup"/"squat"/"bicep_curl").
            If None (default), auto-detect from pose every frame.
        record: optional path; if set, annotated frames are written to MP4.
        db_path: optional path to the SQLite sessions DB. None disables logging.
    """
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        kind = "webcam" if isinstance(source, int) else "video file"
        raise RuntimeError(
            f"OpenCV could not open the {kind}: {source!r}. "
            "Check the path/device index, that the file exists, "
            "and that OpenCV has a codec for it."
        )
    is_webcam = isinstance(source, int)
    if is_webcam:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, CAMERA_WIDTH)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, CAMERA_HEIGHT)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if not is_webcam:
        print(f"Opened {source} ({total_frames} frames)", file=sys.stderr)

    exercises: dict[str, Exercise] = {
        "pushup": PushUp(),
        "pullup": PullUp(),
        "squat": Squat(),
        "bicep_curl": BicepCurl(),
    }
    if exercise is not None and exercise not in exercises:
        raise ValueError(f"unknown exercise: {exercise!r}")

    auto_mode = exercise is None
    mode = exercise or "pushup"  # arbitrary starting mode while detecting
    detector: ExerciseDetector | None = ExerciseDetector() if auto_mode else None

    writer: Any = None
    source_label = "webcam" if is_webcam else str(source)

    with _maybe_session(db_path, source_label) as (conn, session_id):
        with Pose(
            min_detection_confidence=MIN_DETECTION_CONFIDENCE,
            min_tracking_confidence=MIN_TRACKING_CONFIDENCE,
        ) as pose:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                # Mirror only the live webcam feed; recorded video keeps native orientation
                if is_webcam:
                    frame = cv2.flip(frame, 1)

                h, w = frame.shape[:2]
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                rgb.flags.writeable = False
                results = pose.process(rgb)
                rgb.flags.writeable = True

                current = exercises[mode]
                warnings: list[str] = []
                ready = False

                if results.pose_landmarks:
                    lms = results.pose_landmarks.landmark
                    draw_landmarks(
                        frame,
                        results.pose_landmarks,
                        POSE_CONNECTIONS,
                        landmark_drawing_spec=DrawingSpec(
                            color=(200, 200, 200), thickness=2, circle_radius=3
                        ),
                        connection_drawing_spec=DrawingSpec(
                            color=(100, 100, 100), thickness=2
                        ),
                    )

                    if auto_mode and detector is not None:
                        detected = detector.update(lms)
                        if detected is not None:
                            mode = detected

                    current = exercises[mode]
                    prev_count = current.counter.rep_count
                    ready, warnings = current.process(lms)
                    if conn is not None and current.counter.rep_count > prev_count:
                        new_rep = current.counter.last_rep
                        if new_rep is not None:
                            try:
                                db.log_rep(
                                    conn,
                                    session_id,
                                    current.name,
                                    new_rep,
                                    current.quality_for(new_rep),
                                )
                            except sqlite3.Error:
                                pass  # don't crash the workout if disk IO fails

                    draw_arm_angles(frame, lms, w, h, current.accent_color)

                draw_ui(frame, current, warnings, body_ready=ready, auto_mode=auto_mode)

                # Write the recorded frame BEFORE adding the keybind hint so the
                # saved video stays clean — the hint is for the live operator only.
                if record:
                    if writer is None:
                        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
                        writer, used_codec = _open_writer(record, fps, w, h)
                        print(f"Recording to {record} (codec: {used_codec})", file=sys.stderr)
                    writer.write(frame)

                draw_controls_hint(frame)
                cv2.imshow("Smart Gym Monitoring", frame)

                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    break
                elif key == ord("a"):
                    auto_mode = True
                    if detector is None:
                        detector = ExerciseDetector()
                    else:
                        detector.reset()
                elif key == ord("p"):
                    mode, auto_mode = "pushup", False
                elif key == ord("u"):
                    mode, auto_mode = "pullup", False
                elif key == ord("s"):
                    mode, auto_mode = "squat", False
                elif key == ord("b"):
                    mode, auto_mode = "bicep_curl", False
                elif key == ord("r"):
                    for ex in exercises.values():
                        ex.reset()

    cap.release()
    if writer is not None:
        writer.release()
        print(f"Saved annotated video to {record}", file=sys.stderr)
    cv2.destroyAllWindows()
