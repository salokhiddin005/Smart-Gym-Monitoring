"""MediaPipe Pose imports, resilient to install quirks.

Some MediaPipe wheels don't auto-expose the ``mediapipe.solutions`` namespace
shortcut at top level (you get ``AttributeError: module 'mediapipe' has no
attribute 'solutions'`` even though the install is otherwise functional).
Importing through the explicit submodule path
(``mediapipe.python.solutions.pose``) is stable across the 0.10.x series, so
we route every consumer in this codebase through this single shim.
"""

_INSTALL_HINT = (
    "MediaPipe Pose solutions are unavailable. Your mediapipe install looks "
    "broken or unsupported. Try:\n"
    "    pip uninstall -y mediapipe\n"
    "    pip install --no-cache-dir 'mediapipe==0.10.14'\n"
    "Mediapipe wheels exist for Python 3.10-3.12 only — if you're on 3.13, "
    "create a 3.11 venv instead."
)

try:
    from mediapipe.python.solutions import drawing_utils as _draw_module
    from mediapipe.python.solutions import pose as _pose_module
except ImportError:  # pragma: no cover - fallback for unusual install layouts
    try:
        import mediapipe as _mediapipe

        _pose_module = _mediapipe.solutions.pose
        _draw_module = _mediapipe.solutions.drawing_utils
    except (ImportError, AttributeError) as _e:
        raise ImportError(f"{_INSTALL_HINT}\nUnderlying error: {_e}") from _e

PoseLandmark = _pose_module.PoseLandmark
POSE_CONNECTIONS = _pose_module.POSE_CONNECTIONS
Pose = _pose_module.Pose
DrawingSpec = _draw_module.DrawingSpec
draw_landmarks = _draw_module.draw_landmarks
