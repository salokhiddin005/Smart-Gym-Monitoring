"""Tunable thresholds, capture settings, and color palette."""

VISIBILITY_THRESHOLD: float = 0.5

CAMERA_WIDTH: int = 1280
CAMERA_HEIGHT: int = 720
MIN_DETECTION_CONFIDENCE: float = 0.6
MIN_TRACKING_CONFIDENCE: float = 0.6

COLORS: dict[str, tuple[int, int, int]] = {
    "pushup":     (0, 200, 120),    # green
    "pullup":     (0, 150, 255),    # orange
    "squat":      (0, 200, 220),    # yellow
    "bicep_curl": (200, 100, 200),  # magenta
    "warn":       (0, 80, 255),
    "good":       (0, 220, 100),
    "white":      (255, 255, 255),
    "dark":       (20, 20, 20),
    "panel":      (30, 30, 30),
}
