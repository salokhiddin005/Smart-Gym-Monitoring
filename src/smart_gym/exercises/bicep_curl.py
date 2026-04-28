"""Bicep curl: front-on camera, elbow-driven rep count."""

from typing import Any

from smart_gym._mp import PoseLandmark as PL
from smart_gym.config import COLORS, VISIBILITY_THRESHOLD
from smart_gym.core.geometry import get_angle, landmark_coord
from smart_gym.exercises.base import Exercise

DRIVE_LEFT = [PL.LEFT_SHOULDER, PL.LEFT_ELBOW, PL.LEFT_WRIST]
DRIVE_RIGHT = [PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST]


def _all_visible(landmarks: Any, indices: list) -> bool:
    return all(landmarks[lm].visibility > VISIBILITY_THRESHOLD for lm in indices)


class BicepCurl(Exercise):
    name = "bicep_curl"
    label = "BICEP CURL"
    accent_color = COLORS["bicep_curl"]
    target_rom = 100.0
    ideal_rep_s = (1.0, 3.0)

    def __init__(self) -> None:
        # Loosened from 150/60 — many people curl to ~80° rather than full ROM;
        # quality score still penalizes shallow reps.
        super().__init__(up_thresh=145, down_thresh=80)

    def is_body_visible(self, landmarks: Any) -> bool:
        # Either arm is enough — supports unilateral / alternating curls
        return _all_visible(landmarks, DRIVE_LEFT) or _all_visible(landmarks, DRIVE_RIGHT)

    def compute_drive_angle(self, landmarks: Any) -> float:
        left_ok = _all_visible(landmarks, DRIVE_LEFT)
        right_ok = _all_visible(landmarks, DRIVE_RIGHT)

        l_angle = get_angle(
            landmark_coord(landmarks, PL.LEFT_SHOULDER),
            landmark_coord(landmarks, PL.LEFT_ELBOW),
            landmark_coord(landmarks, PL.LEFT_WRIST),
        ) if left_ok else None
        r_angle = get_angle(
            landmark_coord(landmarks, PL.RIGHT_SHOULDER),
            landmark_coord(landmarks, PL.RIGHT_ELBOW),
            landmark_coord(landmarks, PL.RIGHT_WRIST),
        ) if right_ok else None

        if l_angle is not None and r_angle is not None:
            # Both arms visible — track whichever is moving more (smaller angle = curling)
            return min(l_angle, r_angle)
        return l_angle if l_angle is not None else (r_angle or 180.0)

    def analyze_form(self, landmarks: Any) -> list[str]:
        warnings: list[str] = []

        if not (_all_visible(landmarks, DRIVE_LEFT) and _all_visible(landmarks, DRIVE_RIGHT)):
            return warnings  # need both arms for symmetry / flare checks

        l_shoulder = landmark_coord(landmarks, PL.LEFT_SHOULDER)
        r_shoulder = landmark_coord(landmarks, PL.RIGHT_SHOULDER)
        l_elbow = landmark_coord(landmarks, PL.LEFT_ELBOW)
        r_elbow = landmark_coord(landmarks, PL.RIGHT_ELBOW)
        l_wrist = landmark_coord(landmarks, PL.LEFT_WRIST)
        r_wrist = landmark_coord(landmarks, PL.RIGHT_WRIST)

        # Elbow flare check (only if hips visible)
        hips = [PL.LEFT_HIP, PL.RIGHT_HIP]
        if _all_visible(landmarks, hips):
            l_hip = landmark_coord(landmarks, PL.LEFT_HIP)
            r_hip = landmark_coord(landmarks, PL.RIGHT_HIP)
            l_drift = abs(l_elbow[0] - l_hip[0])
            r_drift = abs(r_elbow[0] - r_hip[0])
            if l_drift > 0.10 or r_drift > 0.10:
                warnings.append("Keep elbows pinned to your sides")

        # Symmetry check (only relevant for bilateral curls — skip if angles differ
        # by a huge amount, which suggests user is doing alternating curls)
        l_angle = get_angle(l_shoulder, l_elbow, l_wrist)
        r_angle = get_angle(r_shoulder, r_elbow, r_wrist)
        if 25 < abs(l_angle - r_angle) < 60:
            warnings.append("Arms uneven - balance the curl")

        return warnings
