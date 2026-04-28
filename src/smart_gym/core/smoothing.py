"""One-Euro filter for low-latency smoothing of noisy signals.

Reference: Casiez, Roussel & Vogel, "1€ Filter: A Simple Speed-Based Low-Pass
Filter for Noisy Input in Interactive Systems" (CHI 2012).
https://gery.casiez.net/1euro/

Why this filter (and not a plain low-pass / moving average): the cutoff
frequency adapts to signal velocity. Slow motion gets aggressive smoothing
(low jitter); fast motion gets mild smoothing (low lag). For rep-counting,
that means stable angle readings at the top/bottom of a rep without lagging
the threshold crossing during the concentric/eccentric phases.
"""

import math
import time


class OneEuroFilter:
    def __init__(
        self,
        freq: float = 30.0,
        mincutoff: float = 1.0,
        beta: float = 0.0,
        dcutoff: float = 1.0,
    ) -> None:
        self.freq = freq
        self.mincutoff = mincutoff
        self.beta = beta
        self.dcutoff = dcutoff
        self._x_prev: float | None = None
        self._dx_prev: float = 0.0
        self._t_prev: float | None = None

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float, t: float | None = None) -> float:
        if t is None:
            t = time.monotonic()
        if self._t_prev is None or self._x_prev is None:
            self._t_prev = t
            self._x_prev = x
            return x

        dt = t - self._t_prev
        if dt > 0:
            self.freq = 1.0 / dt

        dx = (x - self._x_prev) * self.freq
        a_d = self._alpha(self.dcutoff, self.freq)
        dx_smooth = a_d * dx + (1.0 - a_d) * self._dx_prev

        cutoff = self.mincutoff + self.beta * abs(dx_smooth)
        a = self._alpha(cutoff, self.freq)
        x_smooth = a * x + (1.0 - a) * self._x_prev

        self._x_prev = x_smooth
        self._dx_prev = dx_smooth
        self._t_prev = t
        return x_smooth

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = 0.0
        self._t_prev = None
