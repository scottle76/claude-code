"""Decision Engine

Outputs 3 picks per game:
  1. The Outcome (ML)  — moneyline / match winner
  2. The Margin (Spread) — point spread / handicap
  3. The Quantity (Total) — over/under
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional

from audit_engine.schema import BetType, MarketState, Sport
from audit_engine.audit.pipeline import AuditResult
from audit_engine.safeguards.clutch import ClutchProfile, compute_clutch_adjustment
from audit_engine.safeguards.fatigue_decay import MaxEffortEvent, compute_fatigue_decay

logger = logging.getLogger(__name__)


class PickDirection(Enum):
    SIDE_A = "side_a"
    SIDE_B = "side_b"
    OVER = "over"
    UNDER = "under"
    NO_PLAY = "no_play"


class Confidence(Enum):
    STRONG = "strong"
    LEAN = "lean"
    PASS = "pass"


@dataclass
class Pick:
    """A single pick recommendation."""
    bet_type: BetType
    direction: PickDirection
    confidence: Confidence
    edge: float                  # audited - market probability
    label: str = ""              # human-readable description
    line: Optional[float] = None
    reasoning: str = ""

    def __repr__(self) -> str:
        return (
            f"Pick({self.bet_type.value} | {self.direction.value} | "
            f"{self.confidence.value} | edge={self.edge:+.3f} | {self.label})"
        )


@dataclass
class GameDecision:
    """Full 3-pick decision for a single game."""
    event_id: str
    event_title: str
    sport: Sport
    picks: list[Pick] = field(default_factory=list)

    @property
    def moneyline_pick(self) -> Optional[Pick]:
        return next((p for p in self.picks if p.bet_type == BetType.MONEYLINE), None)

    @property
    def spread_pick(self) -> Optional[Pick]:
        return next((p for p in self.picks if p.bet_type == BetType.SPREAD), None)

    @property
    def total_pick(self) -> Optional[Pick]:
        return next((p for p in self.picks if p.bet_type == BetType.TOTAL), None)

    @property
    def actionable_picks(self) -> list[Pick]:
        return [p for p in self.picks if p.confidence != Confidence.PASS]


# ── Edge thresholds ────────────────────────────────────────────

STRONG_EDGE = 0.10   # 10 pp edge → strong play
LEAN_EDGE = 0.05     # 5 pp edge → lean play
MIN_EDGE = 0.03      # below 3 pp → pass


def _make_pick(
    bet_type: BetType,
    edge_a: float,
    label_a: str,
    label_b: str,
    variance_buffer_a: float = 0.0,
    variance_buffer_b: float = 0.0,
    line: Optional[float] = None,
) -> Pick:
    """Generate a pick based on the edge for side A.

    Positive edge_a = side A is undervalued.
    Negative edge_a = side B is undervalued.
    """
    abs_edge = abs(edge_a)
    # Apply clutch variance buffer — raises the bar for declaring a play
    effective_edge_a = abs_edge - variance_buffer_a if edge_a > 0 else abs_edge
    effective_edge_b = abs_edge - variance_buffer_b if edge_a < 0 else abs_edge
    effective_edge = effective_edge_a if edge_a > 0 else effective_edge_b

    if effective_edge >= STRONG_EDGE:
        confidence = Confidence.STRONG
    elif effective_edge >= LEAN_EDGE:
        confidence = Confidence.LEAN
    else:
        confidence = Confidence.PASS

    if edge_a > 0:
        direction = PickDirection.SIDE_A
        label = label_a
    elif edge_a < 0:
        direction = PickDirection.SIDE_B
        label = label_b
    else:
        direction = PickDirection.NO_PLAY
        label = "No edge"
        confidence = Confidence.PASS

    # For totals, translate side A/B into Over/Under
    if bet_type == BetType.TOTAL:
        direction = PickDirection.OVER if edge_a > 0 else PickDirection.UNDER

    return Pick(
        bet_type=bet_type,
        direction=direction,
        confidence=confidence,
        edge=edge_a,
        label=label,
        line=line,
        reasoning=f"Effective edge after buffers: {effective_edge:+.3f}",
    )


def generate_decision(
    audit: AuditResult,
    clutch_a: Optional[ClutchProfile] = None,
    clutch_b: Optional[ClutchProfile] = None,
    fatigue_events_a: Optional[list[MaxEffortEvent]] = None,
    fatigue_events_b: Optional[list[MaxEffortEvent]] = None,
    spread_market: Optional[AuditResult] = None,
    total_market: Optional[AuditResult] = None,
) -> GameDecision:
    """Produce the 3-pick decision for a single game.

    The primary `audit` should be the moneyline market.
    `spread_market` and `total_market` are optional separate audits
    for spread and total lines.
    """
    sport = audit.market.sport

    # Clutch variance buffers
    buf_a, buf_b = compute_clutch_adjustment(sport, clutch_a, clutch_b)

    # Fatigue decay
    decay_a, decay_b = compute_fatigue_decay(
        fatigue_events_a or [], fatigue_events_b or []
    )

    # Apply fatigue decay to audited probabilities
    adj_a = audit.audited_prob_a - decay_a
    adj_b = audit.audited_prob_b - decay_b

    # Renormalize
    total = adj_a + adj_b
    if total > 0:
        adj_a /= total
        adj_b /= total

    # Market implied probability (use best available)
    merged = audit.market.merged_legs()
    mkt_a = audit.raw_prob_a
    if merged:
        k, p = merged[0]
        best_leg = p or k
        if best_leg:
            mkt_a = best_leg.midpoint_probability

    # Labels
    participants = audit.market.participants
    label_a = participants[0].name if participants else "Side A"
    label_b = participants[1].name if len(participants) > 1 else "Side B"

    picks: list[Pick] = []

    # 1. Moneyline
    ml_edge = adj_a - mkt_a
    picks.append(_make_pick(
        BetType.MONEYLINE, ml_edge, label_a, label_b, buf_a, buf_b,
    ))

    # 2. Spread
    if spread_market:
        sp_edge = spread_market.audited_prob_a - spread_market.raw_prob_a
        picks.append(_make_pick(
            BetType.SPREAD, sp_edge, label_a, label_b, buf_a, buf_b,
            line=spread_market.market.line,
        ))
    else:
        # Derive spread opinion from ML edge magnitude
        spread_edge = ml_edge * 0.7  # conservative carry-over
        picks.append(_make_pick(
            BetType.SPREAD, spread_edge, label_a, label_b, buf_a, buf_b,
        ))

    # 3. Total
    if total_market:
        tot_edge = total_market.audited_prob_a - total_market.raw_prob_a
        picks.append(_make_pick(
            BetType.TOTAL, tot_edge, "Over", "Under", buf_a, buf_b,
            line=total_market.market.line,
        ))
    else:
        # Without a dedicated total market audit, pass
        picks.append(Pick(
            bet_type=BetType.TOTAL,
            direction=PickDirection.NO_PLAY,
            confidence=Confidence.PASS,
            edge=0.0,
            label="No total market data",
            reasoning="No dedicated total market available for audit.",
        ))

    decision = GameDecision(
        event_id=audit.market.event_id,
        event_title=audit.market.event_title,
        sport=sport,
        picks=picks,
    )

    logger.info(
        "Decision for '%s': %d actionable picks out of %d",
        decision.event_title, len(decision.actionable_picks), len(picks),
    )
    return decision
