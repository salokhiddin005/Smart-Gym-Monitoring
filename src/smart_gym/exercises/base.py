"""Abstract base class for exercises."""

from abc import ABC, abstractmethod
from typing import Any

from smart_gym.core.quality import quality_score
from smart_gym.core.rep_counter import Rep, RepCounter
from smart_gym.core.smoothing import OneEuroFilter


class Exercise(ABC):
    name: str
    label: str
    accent_color: tuple[int, int, int]
    target_rom: float = 80.0
    ideal_rep_s: tuple[float, float] = (1.5, 4.0)

    def __init__(self, up_thresh: float, down_thresh: float) -> None:
        self.counter = RepCounter(up_thresh, down_thresh)
        # beta>0 keeps the smoother responsive during the fast phase of a rep
        self._smoother = OneEuroFilter(mincutoff=1.0, beta=0.05)

    @abstractmethod
    def is_body_visible(self, landmarks: Any) -> bool: ...

    @abstractmethod
    def compute_drive_angle(self, landmarks: Any) -> float:
        """Angle whose threshold crossings drive the rep counter."""

    @abstractmethod
    def analyze_form(self, landmarks: Any) -> list[str]:
        """Human-readable form warnings (empty list = good form)."""

    def process(self, landmarks: Any) -> tuple[bool, list[str]]:
        """Run a frame through the pipeline. Returns (body_ready, warnings)."""
        ready = self.is_body_visible(landmarks)
        if ready:
            angle = self._smoother(self.compute_drive_angle(landmarks))
            self.counter.update(angle)
        return ready, self.analyze_form(landmarks)

    def quality_for(self, rep: Rep) -> float:
        return quality_score(rep, self.target_rom, self.ideal_rep_s)

    def reset(self) -> None:
        self.counter.reset()
        self._smoother.reset()
