"""Pillar 1 — Personnel (Biological Floor)

Adjusts base probability based on:
  • Fatigue Mana: sets/games played in last 72 hours.
  • Freshman Wall: declining FG% in late-season freshmen (CBB-specific).
"""

from __future__ import annotations

import logging
import math
from dataclasses import dataclass, field
from typing import Optional

from audit_engine.schema import MarketState, Sport

logger = logging.getLogger(__name__)

# ── Fatigue Mana ───────────────────────────────────────────────

# Thresholds: (games_in_72h, penalty_factor)
# Penalty is multiplicative on the base probability of the fatigued side.
FATIGUE_THRESHOLDS: dict[Sport, list[tuple[int, float]]] = {
    Sport.NBA: [
        (3, 0.06),   # back-to-back-to-back → 6% penalty
        (2, 0.03),   # back-to-back → 3% penalty
    ],
    Sport.CBB: [
        (3, 0.05),
        (2, 0.02),
    ],
    Sport.TENNIS: [
        # Sets played, not matches.  A 5-set match = 5 "units".
        (12, 0.08),
        (8, 0.05),
        (5, 0.02),
    ],
    Sport.LOL: [
        # Games (maps) played in 72h.  Bo5 = 5 units.
        (8, 0.06),
        (5, 0.03),
    ],
}


@dataclass
class FatigueMana:
    """Tracks recent workload for a participant."""
    participant_name: str
    games_or_sets_in_72h: int = 0
    minutes_played_72h: float = 0.0
    max_effort_flag: bool = False  # True if recent game went to OT / 5 sets / etc.

    def penalty(self, sport: Sport) -> float:
        """Return the probability penalty (0.0–0.15) for this workload."""
        thresholds = FATIGUE_THRESHOLDS.get(sport, [])
        for threshold, penalty in thresholds:
            if self.games_or_sets_in_72h >= threshold:
                extra = 0.02 if self.max_effort_flag else 0.0
                return min(penalty + extra, 0.15)
        return 0.0


# ── Freshman Wall ──────────────────────────────────────────────

@dataclass
class FreshmanProfile:
    """Late-season freshman performance tracker (CBB only)."""
    player_name: str
    is_freshman: bool = False
    fg_pct_first_half: float = 0.0   # FG% during first ~15 games
    fg_pct_recent_5: float = 0.0     # FG% over last 5 games
    games_played: int = 0

    @property
    def wall_detected(self) -> bool:
        """A 'wall' is a ≥5 pp drop in FG% after game 20."""
        if not self.is_freshman or self.games_played < 20:
            return False
        return (self.fg_pct_first_half - self.fg_pct_recent_5) >= 0.05

    @property
    def wall_severity(self) -> float:
        """Severity as a probability adjustment (0.0–0.08)."""
        if not self.wall_detected:
            return 0.0
        drop = self.fg_pct_first_half - self.fg_pct_recent_5
        # Scale: 5pp drop → 0.02, 10pp+ drop → 0.08
        return min(0.02 + (drop - 0.05) * 1.2, 0.08)


# ── Combined Personnel Adjustment ─────────────────────────────

@dataclass
class PersonnelInput:
    """All personnel data needed to compute the adjustment for one side."""
    fatigue: Optional[FatigueMana] = None
    freshmen: list[FreshmanProfile] = field(default_factory=list)
    key_player_out: bool = False          # star player injury/suspension
    key_player_penalty: float = 0.05      # flat penalty if key player is out


def compute_personnel_adjustment(
    market: MarketState,
    side_a: PersonnelInput,
    side_b: PersonnelInput,
) -> tuple[float, float]:
    """Return (adj_a, adj_b) — additive adjustments to each side's probability.

    A negative value means the side is weaker than the raw market implies.
    """
    adj_a = 0.0
    adj_b = 0.0

    # Fatigue
    if side_a.fatigue:
        adj_a -= side_a.fatigue.penalty(market.sport)
    if side_b.fatigue:
        adj_b -= side_b.fatigue.penalty(market.sport)

    # Freshman Wall (CBB only)
    if market.sport == Sport.CBB:
        for fp in side_a.freshmen:
            adj_a -= fp.wall_severity
        for fp in side_b.freshmen:
            adj_b -= fp.wall_severity

    # Key player absence
    if side_a.key_player_out:
        adj_a -= side_a.key_player_penalty
    if side_b.key_player_out:
        adj_b -= side_b.key_player_penalty

    logger.debug(
        "Personnel adj for '%s': A=%.3f  B=%.3f",
        market.event_title, adj_a, adj_b,
    )
    return adj_a, adj_b
