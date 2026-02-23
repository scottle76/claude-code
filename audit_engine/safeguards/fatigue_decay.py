"""Fatigue Decay Function

Lowers the probability of favorites coming off a "Max-Effort" performance:
  • 5-set tennis match
  • 2-OT / 3-OT NBA/CBB game
  • Bo5 LoL series going to 5 games

Uses an exponential decay model based on hours since the max-effort event
and the intensity of that event.
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass
from typing import Optional

from audit_engine.schema import Sport

logger = logging.getLogger(__name__)

# Half-life in hours: how quickly fatigue decays by sport
HALF_LIFE: dict[Sport, float] = {
    Sport.NBA: 36.0,
    Sport.CBB: 30.0,
    Sport.TENNIS: 28.0,
    Sport.LOL: 18.0,   # Esports fatigue is more mental, recovers faster
}

# Maximum penalty applied at t=0 for a max-effort game
MAX_PENALTY: dict[Sport, float] = {
    Sport.NBA: 0.06,
    Sport.CBB: 0.05,
    Sport.TENNIS: 0.08,   # 5-setters are extremely taxing
    Sport.LOL: 0.04,
}


@dataclass
class MaxEffortEvent:
    """Describes a recent max-effort performance."""
    participant_name: str
    sport: Sport
    hours_since: float           # hours since the event ended
    intensity: float = 1.0       # 1.0 = standard max-effort, >1 for extreme (e.g. 3OT)

    @property
    def decay_factor(self) -> float:
        """Exponential decay: penalty * 2^(-t / half_life) * intensity."""
        hl = HALF_LIFE.get(self.sport, 30.0)
        base = MAX_PENALTY.get(self.sport, 0.05)
        raw = base * math.pow(2, -self.hours_since / hl) * self.intensity
        return min(raw, 0.12)  # cap at 12 pp


def compute_fatigue_decay(
    events_a: list[MaxEffortEvent],
    events_b: list[MaxEffortEvent],
) -> tuple[float, float]:
    """Return (decay_a, decay_b) — probability penalties for each side.

    Multiple recent max-effort events stack (summed), but the total
    is capped at 0.15.
    """
    decay_a = min(sum(e.decay_factor for e in events_a), 0.15)
    decay_b = min(sum(e.decay_factor for e in events_b), 0.15)

    if decay_a > 0 or decay_b > 0:
        logger.info(
            "Fatigue decay: A=%.4f (%d events)  B=%.4f (%d events)",
            decay_a, len(events_a), decay_b, len(events_b),
        )
    return decay_a, decay_b
