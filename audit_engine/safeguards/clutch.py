"""Smite/Clutch Coefficient

For Esports and high-pressure sports, adds a variance buffer for
"Neutral Objective" failure:
  • LoL: failed smites on Baron/Dragon
  • NBA/CBB: late-game free throw misses, turnover rates in crunch time
  • Tennis: break point conversion / tie-break performance
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from audit_engine.schema import Sport

logger = logging.getLogger(__name__)


@dataclass
class ClutchProfile:
    """Per-participant clutch/neutral-objective performance."""
    participant_name: str
    sport: Sport

    # LoL fields
    smite_success_rate: float = 0.70       # Baron/Dragon secure %
    elder_contest_rate: float = 0.50       # contested elder drake %

    # Basketball fields
    ft_pct_crunch: float = 0.75            # FT% in last 2 min of close games
    turnover_rate_crunch: float = 0.12     # TO% in crunch time

    # Tennis fields
    bp_conversion_rate: float = 0.40       # break point conversion %
    tiebreak_win_rate: float = 0.50        # tie-break win %

    def variance_buffer(self) -> float:
        """Return a variance buffer (always ≥ 0) that widens confidence bands.

        Higher buffer → less certainty about this side's probability.
        This is used to widen the anchor threshold before declaring value.
        """
        if self.sport == Sport.LOL:
            # Smite failures add variance; below 65% is worrying
            smite_penalty = max(0, 0.70 - self.smite_success_rate) * 0.3
            elder_penalty = max(0, 0.50 - self.elder_contest_rate) * 0.15
            return smite_penalty + elder_penalty

        if self.sport in (Sport.NBA, Sport.CBB):
            ft_penalty = max(0, 0.72 - self.ft_pct_crunch) * 0.25
            to_penalty = max(0, self.turnover_rate_crunch - 0.14) * 0.3
            return ft_penalty + to_penalty

        if self.sport == Sport.TENNIS:
            bp_penalty = max(0, 0.38 - self.bp_conversion_rate) * 0.2
            tb_penalty = max(0, 0.48 - self.tiebreak_win_rate) * 0.15
            return bp_penalty + tb_penalty

        return 0.0


def compute_clutch_adjustment(
    sport: Sport,
    profile_a: Optional[ClutchProfile] = None,
    profile_b: Optional[ClutchProfile] = None,
) -> tuple[float, float]:
    """Return (buffer_a, buffer_b) — variance buffers to widen anchor thresholds.

    These are NOT direct probability adjustments.  Instead they raise the bar
    for declaring an anchor alert on the corresponding side.
    """
    buf_a = profile_a.variance_buffer() if profile_a else 0.0
    buf_b = profile_b.variance_buffer() if profile_b else 0.0

    logger.debug("Clutch buffers: A=%.4f  B=%.4f", buf_a, buf_b)
    return buf_a, buf_b
