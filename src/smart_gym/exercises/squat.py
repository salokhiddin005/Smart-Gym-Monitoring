"""Squat: side-on camera, knee-driven rep count."""

from typing import Any

from smart_gym._mp import PoseLandmark as PL
from smart_gym.config import COLORS, VISIBILITY_THRESHOLD
from smart_gym.core.geometry import get_angle, landmark_coord
from smart_gym.exercises.base import Exercise

DRIVE_LEFT = [PL.LEFT_HIP, PL.LEFT_KNEE, PL.LEFT_ANKLE]
DRIVE_RIGHT = [PL.RIGHT_HIP, PL.RIGHT_KNEE, PL.RIGHT_ANKLE]


def _all_visible(landmarks: Any, indices: list) -> bool:
    return all(landmarks[lm].visibility > VISIBILITY_THRESHOLD for lm in indices)


class Squat(Exercise):
    name = "squat"
    label = "SQUAT"
    accent_color = COLORS["squat"]
    target_rom = 70.0
    ideal_rep_s = (1.5, 4.0)

    def __init__(self) -> None:
        # Loosened from 160/100 — many users squat to ~110° (above parallel)
        # which previously didn't trigger; the quality score reflects depth.
        super().__init__(up_thresh=155, down_thresh=115)

    def is_body_visible(self, landmarks: Any) -> bool:
        # Just need one full leg visible to count knee bend
        return _all_visible(landmarks, DRIVE_LEFT) or _all_visible(landmarks, DRIVE_RIGHT)

    def compute_drive_angle(self, landmarks: Any) -> float:
        left_ok = _all_visible(landmarks, DRIVE_LEFT)
        right_ok = _all_visible(landmarks, DRIVE_RIGHT)

        l_angle = get_angle(
            landmark_coord(landmarks, PL.LEFT_HIP),
            landmark_coord(landmarks, PL.LEFT_KNEE),
            landmark_coord(landmarks, PL.LEFT_ANKLE),
        ) if left_ok else None
        r_angle = get_angle(
            landmark_coord(landmarks, PL.RIGHT_HIP),
            landmark_coord(landmarks, PL.RIGHT_KNEE),
            landmark_coord(landmarks, PL.RIGHT_ANKLE),
        ) if right_ok else None

        if l_angle is not None and r_angle is not None:
            l_vis = landmarks[PL.LEFT_KNEE].visibility
            r_vis = landmarks[PL.RIGHT_KNEE].visibility
            return l_angle if l_vis >= r_vis else r_angle
        return l_angle if l_angle is not None else (r_angle or 180.0)

    def analyze_form(self, landmarks: Any) -> list[str]:
        warnings: list[str] = []
        # Torso check needs shoulder + hip + knee on at least one side
        for shoulder, hip, knee in [
            (PL.LEFT_SHOULDER, PL.LEFT_HIP, PL.LEFT_KNEE),
            (PL.RIGHT_SHOULDER, PL.RIGHT_HIP, PL.RIGHT_KNEE),
        ]:
            if _all_visible(landmarks, [shoulder, hip, knee]):
                torso_angle = get_angle(
                    landmark_coord(landmarks, shoulder),
                    landmark_coord(landmarks, hip),
                    landmark_coord(landmarks, knee),
                )
                if torso_angle < 60:
                    warnings.append("Excessive forward lean - chest up")
                break  # one side suffices
        return warnings
