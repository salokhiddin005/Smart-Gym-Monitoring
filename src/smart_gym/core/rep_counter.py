"""Single-axis rep counter with per-rep tempo and range-of-motion tracking."""

import time
from dataclasses import dataclass


@dataclass(frozen=True)
class Rep:
    """A completed repetition with derived tempo and ROM properties."""

    index: int
    started_at: float  # monotonic seconds when descent (angle < down_thresh) began
    bottomed_at: float  # when the deepest angle of the rep was observed
    completed_at: float  # when angle crossed back above up_thresh
    top_angle: float  # peak angle observed at the top of this cycle
    bottom_angle: float  # deepest angle observed at the bottom

    @property
    def descent_s(self) -> float:
        return self.bottomed_at - self.started_at

    @property
    def ascent_s(self) -> float:
        return self.completed_at - self.bottomed_at

    @property
    def total_s(self) -> float:
        return self.completed_at - self.started_at

    @property
    def rom_deg(self) -> float:
        return self.top_angle - self.bottom_angle


class RepCounter:
    def __init__(self, up_thresh: float, down_thresh: float) -> None:
        self.up_thresh = up_thresh
        self.down_thresh = down_thresh
        self.stage: str = "up"
        self.last_angle: float = 0.0
        self.history: list[Rep] = []

        # Per-cycle state
        self._max_during_up: float = 0.0
        self._min_during_down: float | None = None
        self._descent_start_t: float | None = None
        self._bottom_t: float | None = None

    @property
    def rep_count(self) -> int:
        return len(self.history)

    @property
    def last_rep(self) -> Rep | None:
        return self.history[-1] if self.history else None

    def update(self, angle: float, t: float | None = None) -> None:
        if t is None:
            t = time.monotonic()
        self.last_angle = angle

        # Track extremes within the current stage
        if self.stage == "up":
            if angle > self._max_during_up:
                self._max_during_up = angle
        else:  # down
            if self._min_during_down is None or angle < self._min_during_down:
                self._min_during_down = angle
                self._bottom_t = t

        # Down → up: rep completes
        if angle > self.up_thresh and self.stage == "down":
            if (
                self._descent_start_t is not None
                and self._bottom_t is not None
                and self._min_during_down is not None
            ):
                self.history.append(
                    Rep(
                        index=len(self.history) + 1,
                        started_at=self._descent_start_t,
                        bottomed_at=self._bottom_t,
                        completed_at=t,
                        top_angle=self._max_during_up,
                        bottom_angle=self._min_during_down,
                    )
                )
            self.stage = "up"
            # Seed next cycle's "up" tracking with the current angle
            self._max_during_up = angle
            self._min_during_down = None
            self._descent_start_t = None
            self._bottom_t = None

        # Up → down: descent begins
        if angle < self.down_thresh and self.stage == "up":
            self.stage = "down"
            self._descent_start_t = t
            self._min_during_down = angle
            self._bottom_t = t

    def reset(self) -> None:
        self.history.clear()
        self.stage = "up"
        self.last_angle = 0.0
        self._max_during_up = 0.0
        self._min_during_down = None
        self._descent_start_t = None
        self._bottom_t = None
