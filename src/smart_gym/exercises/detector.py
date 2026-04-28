"""Heuristic exercise classifier.

Picks one of {pushup, pullup, squat, bicep_curl} from a single pose frame,
then debounces with a windowed majority vote so per-frame jitter doesn't
cause the live HUD to flicker between exercises.

The classifier is intentionally heuristic (not ML): three geometric
discriminators that are cheap to evaluate and easy to explain. Replacing
this with a learned model later is a drop-in change to ``classify_frame``.
"""

from collections import Counter, deque
from typing import Any

from smart_gym._mp import PoseLandmark as PL
from smart_gym.config import VISIBILITY_THRESHOLD
from smart_gym.core.geometry import get_angle, landmark_coord

REQUIRED_LANDMARKS = [
    PL.LEFT_SHOULDER,
    PL.LEFT_HIP,
    PL.LEFT_KNEE,
    PL.LEFT_ANKLE,
    PL.LEFT_WRIST,
    PL.RIGHT_WRIST,
    PL.LEFT_ELBOW,
]


def classify_frame(landmarks: Any) -> str | None:
    """Classify a single frame. Returns None if the pose is too uncertain to call."""
    if not all(landmarks[lm].visibility > VISIBILITY_THRESHOLD for lm in REQUIRED_LANDMARKS):
        return None

    shoulder = landmark_coord(landmarks, PL.LEFT_SHOULDER)
    hip = landmark_coord(landmarks, PL.LEFT_HIP)
    knee = landmark_coord(landmarks, PL.LEFT_KNEE)
    ankle = landmark_coord(landmarks, PL.LEFT_ANKLE)
    wrist_l = landmark_coord(landmarks, PL.LEFT_WRIST)
    wrist_r = landmark_coord(landmarks, PL.RIGHT_WRIST)

    # 1. Body orientation via the hip→shoulder vector. If horizontal span exceeds
    #    vertical span, the torso is prone — push-up.
    if abs(shoulder[0] - hip[0]) > abs(shoulder[1] - hip[1]):
        return "pushup"

    # 2. Vertical body. If both wrists are well above the shoulder line,
    #    user is hanging — pull-up. (image y grows downward)
    avg_wrist_y = (wrist_l[1] + wrist_r[1]) / 2
    if avg_wrist_y < shoulder[1] - 0.05:
        return "pullup"

    # 3. Vertical body, hands not overhead. If the knee angle is bent
    #    significantly below straight, the user is mid-squat.
    knee_angle = get_angle(hip, knee, ankle)
    if knee_angle < 150:
        return "squat"

    # 4. Vertical body, hands at/near hip-height, legs straight → curl.
    return "bicep_curl"


class ExerciseDetector:
    """Windowed majority vote over per-frame classifications.

    A guess is only committed once the same label appears at least
    ``min_confidence`` times within the trailing window. This trades a
    fraction of a second of detection latency for stability against the
    occasional misclassified frame mid-rep.
    """

    def __init__(self, window_size: int = 15, min_confidence: int = 10) -> None:
        self.window_size = window_size
        self.min_confidence = min_confidence
        self._window: deque[str] = deque(maxlen=window_size)

    def update(self, landmarks: Any) -> str | None:
        guess = classify_frame(landmarks)
        if guess is None:
            return None
        self._window.append(guess)
        most_common, count = Counter(self._window).most_common(1)[0]
        if count >= self.min_confidence:
            return most_common
        return None

    def reset(self) -> None:
        self._window.clear()
