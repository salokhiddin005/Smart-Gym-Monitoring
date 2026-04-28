"""Push-up: side-on camera, elbow-driven rep count."""

from typing import Any

from smart_gym._mp import PoseLandmark as PL
from smart_gym.config import COLORS, VISIBILITY_THRESHOLD
from smart_gym.core.geometry import get_angle, landmark_coord
from smart_gym.exercises.base import Exercise

REQUIRED_LEFT = [
    PL.LEFT_SHOULDER,
    PL.LEFT_ELBOW,
    PL.LEFT_WRIST,
    PL.LEFT_HIP,
    PL.LEFT_ANKLE,
]
REQUIRED_RIGHT = [
    PL.RIGHT_SHOULDER,
    PL.RIGHT_ELBOW,
    PL.RIGHT_WRIST,
    PL.RIGHT_HIP,
    PL.RIGHT_ANKLE,
]


class PushUp(Exercise):
    name = "pushup"
    label = "PUSH-UP"
    accent_color = COLORS["pushup"]
    # Top ~170°, bottom ~90° → ~80° of motion
    target_rom = 80.0
    # Honest push-ups land in the 1-3 s range; faster usually means bouncing
    ideal_rep_s = (1.0, 3.0)

    def __init__(self) -> None:
        super().__init__(up_thresh=155, down_thresh=90)

    def is_body_visible(self, landmarks: Any) -> bool:
        # Side-on camera: only one full side needs to be visible
        left_ok = all(landmarks[lm].visibility > VISIBILITY_THRESHOLD for lm in REQUIRED_LEFT)
        right_ok = all(landmarks[lm].visibility > VISIBILITY_THRESHOLD for lm in REQUIRED_RIGHT)
        return left_ok or right_ok

    def compute_drive_angle(self, landmarks: Any) -> float:
        l_angle = get_angle(
            landmark_coord(landmarks, PL.LEFT_SHOULDER),
            landmark_coord(landmarks, PL.LEFT_ELBOW),
            landmark_coord(landmarks, PL.LEFT_WRIST),
        )
        r_angle = get_angle(
            landmark_coord(landmarks, PL.RIGHT_SHOULDER),
            landmark_coord(landmarks, PL.RIGHT_ELBOW),
            landmark_coord(landmarks, PL.RIGHT_WRIST),
        )
        # Pick whichever side is more visible (side-on camera)
        l_vis = landmarks[PL.LEFT_ELBOW].visibility
        r_vis = landmarks[PL.RIGHT_ELBOW].visibility
        return l_angle if l_vis >= r_vis else r_angle

    def analyze_form(self, landmarks: Any) -> list[str]:
        warnings: list[str] = []

        l_shoulder = landmark_coord(landmarks, PL.LEFT_SHOULDER)
        l_hip = landmark_coord(landmarks, PL.LEFT_HIP)
        l_ankle = landmark_coord(landmarks, PL.LEFT_ANKLE)
        r_shoulder = landmark_coord(landmarks, PL.RIGHT_SHOULDER)
        r_hip = landmark_coord(landmarks, PL.RIGHT_HIP)
        r_ankle = landmark_coord(landmarks, PL.RIGHT_ANKLE)

        back_angle = (
            get_angle(l_shoulder, l_hip, l_ankle) + get_angle(r_shoulder, r_hip, r_ankle)
        ) / 2

        if back_angle < 155:
            warnings.append("Hips too high - lower them")
        elif back_angle < 170:
            warnings.append("Slight hip sag - brace your core")

        nose = landmark_coord(landmarks, PL.NOSE)
        shoulder_mid_x = (l_shoulder[0] + r_shoulder[0]) / 2
        if abs(nose[0] - shoulder_mid_x) > 0.15:
            warnings.append("Keep head neutral - don't crane neck")

        return warnings
