"""Pull-up: front-on camera, elbow-driven rep count."""

from typing import Any

from smart_gym._mp import PoseLandmark as PL
from smart_gym.config import COLORS, VISIBILITY_THRESHOLD
from smart_gym.core.geometry import get_angle, landmark_coord
from smart_gym.exercises.base import Exercise

DRIVE_LEFT = [PL.LEFT_SHOULDER, PL.LEFT_ELBOW, PL.LEFT_WRIST]
DRIVE_RIGHT = [PL.RIGHT_SHOULDER, PL.RIGHT_ELBOW, PL.RIGHT_WRIST]


def _all_visible(landmarks: Any, indices: list) -> bool:
    return all(landmarks[lm].visibility > VISIBILITY_THRESHOLD for lm in indices)


class PullUp(Exercise):
    name = "pullup"
    label = "PULL-UP"
    accent_color = COLORS["pullup"]
    # Hang ~165°, chin-over-bar ~70° → ~95° of motion
    target_rom = 90.0
    ideal_rep_s = (1.5, 5.0)

    def __init__(self) -> None:
        # Loosened from 150/70 so partial reps still count (quality score reflects depth)
        super().__init__(up_thresh=145, down_thresh=80)

    def is_body_visible(self, landmarks: Any) -> bool:
        # Either arm fully visible is enough — partial reps with one side occluded
        # by the body still count.
        return _all_visible(landmarks, DRIVE_LEFT) or _all_visible(landmarks, DRIVE_RIGHT)

    def compute_drive_angle(self, landmarks: Any) -> float:
        left_ok = _all_visible(landmarks, DRIVE_LEFT)
        right_ok = _all_visible(landmarks, DRIVE_RIGHT)

        if left_ok and right_ok:
            l = get_angle(
                landmark_coord(landmarks, PL.LEFT_SHOULDER),
                landmark_coord(landmarks, PL.LEFT_ELBOW),
                landmark_coord(landmarks, PL.LEFT_WRIST),
            )
            r = get_angle(
                landmark_coord(landmarks, PL.RIGHT_SHOULDER),
                landmark_coord(landmarks, PL.RIGHT_ELBOW),
                landmark_coord(landmarks, PL.RIGHT_WRIST),
            )
            return (l + r) / 2
        if left_ok:
            return get_angle(
                landmark_coord(landmarks, PL.LEFT_SHOULDER),
                landmark_coord(landmarks, PL.LEFT_ELBOW),
                landmark_coord(landmarks, PL.LEFT_WRIST),
            )
        return get_angle(
            landmark_coord(landmarks, PL.RIGHT_SHOULDER),
            landmark_coord(landmarks, PL.RIGHT_ELBOW),
            landmark_coord(landmarks, PL.RIGHT_WRIST),
        )

    def analyze_form(self, landmarks: Any) -> list[str]:
        # Form analysis is best-effort: skip cleanly when the supporting landmarks
        # aren't all visible rather than gating the rep count on them.
        warnings: list[str] = []
        if not (_all_visible(landmarks, DRIVE_LEFT) and _all_visible(landmarks, DRIVE_RIGHT)):
            return warnings

        l_shoulder = landmark_coord(landmarks, PL.LEFT_SHOULDER)
        r_shoulder = landmark_coord(landmarks, PL.RIGHT_SHOULDER)
        l_elbow = landmark_coord(landmarks, PL.LEFT_ELBOW)
        r_elbow = landmark_coord(landmarks, PL.RIGHT_ELBOW)
        l_wrist = landmark_coord(landmarks, PL.LEFT_WRIST)
        r_wrist = landmark_coord(landmarks, PL.RIGHT_WRIST)

        l_angle = get_angle(l_shoulder, l_elbow, l_wrist)
        r_angle = get_angle(r_shoulder, r_elbow, r_wrist)

        if abs(l_angle - r_angle) > 20:
            warnings.append("Arms uneven - balance your pull")

        # Shoulder shrug: only check if ears are visible
        ears = [PL.LEFT_EAR, PL.RIGHT_EAR]
        if _all_visible(landmarks, ears):
            l_ear = landmark_coord(landmarks, PL.LEFT_EAR)
            r_ear = landmark_coord(landmarks, PL.RIGHT_EAR)
            ear_y = (l_ear[1] + r_ear[1]) / 2
            shoulder_y = (l_shoulder[1] + r_shoulder[1]) / 2
            if abs(ear_y - shoulder_y) < 0.08:
                warnings.append("Shoulders shrugging - depress them")

        return warnings
