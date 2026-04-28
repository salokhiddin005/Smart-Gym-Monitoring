"""Pose-landmark math helpers."""

from typing import Any

import numpy as np

Point = tuple[float, float] | list[float]


def get_angle(a: Point, b: Point, c: Point) -> float:
    """Angle at point B formed by A-B-C, in degrees."""
    a_arr, b_arr, c_arr = np.array(a), np.array(b), np.array(c)
    ba = a_arr - b_arr
    bc = c_arr - b_arr
    norm_ba = float(np.linalg.norm(ba))
    norm_bc = float(np.linalg.norm(bc))
    if norm_ba == 0.0 or norm_bc == 0.0:
        return 0.0
    cos_angle = float(np.dot(ba, bc)) / (norm_ba * norm_bc)
    return float(np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0))))


def landmark_xy(landmarks: Any, idx: int, w: int, h: int) -> tuple[int, int]:
    """Pixel coordinates (x, y) for a landmark."""
    lm = landmarks[idx]
    return (int(lm.x * w), int(lm.y * h))


def landmark_coord(landmarks: Any, idx: int) -> list[float]:
    """Normalized [x, y] for a landmark."""
    lm = landmarks[idx]
    return [lm.x, lm.y]
