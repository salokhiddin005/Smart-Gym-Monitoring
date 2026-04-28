"""Per-rep quality scoring.

Combines two signals an interviewer would expect:

- **ROM completeness** — did the rep actually traverse the expected angle range,
  or did the user cut it short? Linear up to a cap of 100% of target.
- **Tempo plausibility** — reps faster than ``ideal_rep_s[0]`` are usually
  momentum-driven (cheating); reps slower than ``ideal_rep_s[1]`` typically mean
  the user paused or stalled mid-rep. Both directions are penalized.

The two signals are blended with configurable weights so each exercise can
choose its own emphasis (e.g. pull-ups care more about ROM, sprints about tempo).
"""

from smart_gym.core.rep_counter import Rep


def quality_score(
    rep: Rep,
    target_rom: float,
    ideal_rep_s: tuple[float, float] = (1.5, 4.0),
    rom_weight: float = 0.6,
    tempo_weight: float = 0.4,
) -> float:
    """Return a 0-100 quality score for ``rep``.

    Args:
        rep: completed repetition.
        target_rom: expected full ROM in degrees for this exercise.
        ideal_rep_s: (lower, upper) bounds on a "good" total rep duration.
        rom_weight: contribution of ROM completeness to the final score.
        tempo_weight: contribution of tempo plausibility.
    """
    rom_score = min(100.0, 100.0 * rep.rom_deg / target_rom) if target_rom > 0 else 0.0

    lo, hi = ideal_rep_s
    if rep.total_s < lo:
        # Too fast — proportional penalty toward 0
        tempo_score = max(0.0, 100.0 * rep.total_s / lo)
    elif rep.total_s > hi:
        # Too slow — linear penalty above hi, floored at 50
        tempo_score = max(50.0, 100.0 - (rep.total_s - hi) * 20.0)
    else:
        tempo_score = 100.0

    return rom_weight * rom_score + tempo_weight * tempo_score
