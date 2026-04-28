"""HUD overlays drawn onto the live frame."""

from typing import Any

import cv2
import numpy as np

from smart_gym._mp import PoseLandmark as PL
from smart_gym.config import COLORS
from smart_gym.core.geometry import get_angle, landmark_coord, landmark_xy
from smart_gym.exercises.base import Exercise
FONT = cv2.FONT_HERSHEY_SIMPLEX

Color = tuple[int, int, int]


def draw_rounded_rect(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    r: int,
    color: Color,
    alpha: float = 0.6,
) -> None:
    overlay = img.copy()
    cv2.rectangle(overlay, (x + r, y), (x + w - r, y + h), color, -1)
    cv2.rectangle(overlay, (x, y + r), (x + w, y + h - r), color, -1)
    for cx, cy in [
        (x + r, y + r),
        (x + w - r, y + r),
        (x + r, y + h - r),
        (x + w - r, y + h - r),
    ]:
        cv2.circle(overlay, (cx, cy), r, color, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)


def draw_arm_angles(
    frame: np.ndarray,
    landmarks: Any,
    w: int,
    h: int,
    color: Color,
) -> None:
    for shoulder, elbow, wrist in [
        (PL.LEFT_SHOULDER, PL.LEFT_ELBOW, PL.LEFT_WRIST),
        (PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST),
    ]:
        angle = get_angle(
            landmark_coord(landmarks, shoulder),
            landmark_coord(landmarks, elbow),
            landmark_coord(landmarks, wrist),
        )
        x, y = landmark_xy(landmarks, elbow, w, h)
        cv2.putText(
            frame,
            f"{int(angle)} deg",
            (x + 10, y - 10),
            FONT,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )


def _quality_color(score: float) -> Color:
    if score >= 80:
        return COLORS["good"]
    if score >= 60:
        return (0, 200, 220)  # amber
    return COLORS["warn"]


def _draw_last_rep_panel(frame: np.ndarray, exercise: Exercise, x: int, y: int) -> None:
    rep = exercise.counter.last_rep
    panel_w, panel_h = 220, 120
    draw_rounded_rect(frame, x, y, panel_w, panel_h, 12, COLORS["panel"], alpha=0.75)
    cv2.putText(frame, "LAST REP", (x + 14, y + 24), FONT, 0.55, (180, 180, 180), 1, cv2.LINE_AA)

    if rep is None:
        cv2.putText(
            frame, "—", (x + 14, y + 70), FONT, 1.2, (120, 120, 120), 2, cv2.LINE_AA
        )
        return

    score = exercise.quality_for(rep)
    cv2.putText(
        frame,
        f"ROM     {int(rep.rom_deg)} deg",
        (x + 14, y + 50),
        FONT,
        0.5,
        COLORS["white"],
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Tempo   {rep.descent_s:.1f} / {rep.ascent_s:.1f} s",
        (x + 14, y + 72),
        FONT,
        0.5,
        COLORS["white"],
        1,
        cv2.LINE_AA,
    )
    cv2.putText(
        frame,
        f"Quality {int(score)}",
        (x + 14, y + 100),
        FONT,
        0.65,
        _quality_color(score),
        2,
        cv2.LINE_AA,
    )


def draw_ui(
    frame: np.ndarray,
    exercise: Exercise,
    form_warnings: list[str],
    body_ready: bool = True,
    auto_mode: bool = False,
) -> None:
    h, w = frame.shape[:2]
    accent = exercise.accent_color
    counter = exercise.counter

    # Top-left: mode + reps + stage
    draw_rounded_rect(frame, 10, 10, 220, 110, 12, COLORS["panel"], alpha=0.75)
    cv2.putText(frame, exercise.label, (22, 40), FONT, 0.8, accent, 2, cv2.LINE_AA)
    if auto_mode:
        cv2.putText(frame, "AUTO", (185, 28), FONT, 0.4, (180, 220, 80), 1, cv2.LINE_AA)
    cv2.putText(frame, "REPS", (22, 68), FONT, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
    cv2.putText(
        frame, str(counter.rep_count), (22, 110), FONT, 1.8, COLORS["white"], 3, cv2.LINE_AA
    )

    stage_color = COLORS["warn"] if counter.stage == "down" else COLORS["good"]
    cv2.putText(frame, counter.stage.upper(), (120, 110), FONT, 0.9, stage_color, 2, cv2.LINE_AA)

    # Angle bar (left, below top panel)
    draw_rounded_rect(frame, 10, 130, 220, 50, 10, COLORS["panel"], alpha=0.75)
    angle_val = int(counter.last_angle)
    cv2.putText(
        frame,
        f"Elbow Angle: {angle_val} deg",
        (20, 162),
        FONT,
        0.55,
        COLORS["white"],
        1,
        cv2.LINE_AA,
    )
    bar_x, bar_y, bar_w, bar_h = 20, 168, 200, 6
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + bar_w, bar_y + bar_h), (80, 80, 80), -1)
    fill = int(bar_w * angle_val / 180)
    cv2.rectangle(frame, (bar_x, bar_y), (bar_x + fill, bar_y + bar_h), accent, -1)

    # Top-right: last rep tempo / ROM / quality
    _draw_last_rep_panel(frame, exercise, w - 230, 10)

    # Form feedback (left, below angle bar)
    feedback_y = 200
    all_warnings = list(form_warnings)
    if not body_ready:
        all_warnings.insert(0, "Get in position - not counting")

    if all_warnings:
        draw_rounded_rect(
            frame, 10, feedback_y, 320, 30 + 28 * len(all_warnings), 10, COLORS["panel"], 0.75
        )
        cv2.putText(
            frame, "FORM", (20, feedback_y + 22), FONT, 0.5, COLORS["warn"], 1, cv2.LINE_AA
        )
        for i, msg in enumerate(all_warnings):
            cv2.putText(
                frame,
                msg,
                (20, feedback_y + 46 + i * 28),
                FONT,
                0.5,
                COLORS["warn"],
                1,
                cv2.LINE_AA,
            )
    else:
        draw_rounded_rect(frame, 10, feedback_y, 220, 36, 10, COLORS["panel"], 0.75)
        cv2.putText(
            frame, "Good form!", (20, feedback_y + 24), FONT, 0.55, COLORS["good"], 1, cv2.LINE_AA
        )


def draw_controls_hint(frame: np.ndarray) -> None:
    """Keybind reminder shown only in the live window — never written to the recording."""
    h = frame.shape[0]
    cv2.putText(
        frame,
        "[A] Auto  [P] Push-up  [U] Pull-up  [S] Squat  [B] Bicep  [R] Reset  [Q] Quit",
        (10, h - 12),
        FONT,
        0.4,
        (140, 140, 140),
        1,
        cv2.LINE_AA,
    )
