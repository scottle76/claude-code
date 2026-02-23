"""Pillar 3 — Market Efficiency

Compares the internal "audited" probability P_b against the Polymarket/Kalshi
implied probability P_m.  Triggers an "Anchor Alert" when:
    |P_b - P_m| > 0.08  AND  liquidity is above threshold.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Optional

from audit_engine.schema import MarketState, ContractLeg

logger = logging.getLogger(__name__)

ANCHOR_THRESHOLD = 0.08          # 8 pp discrepancy
LIQUIDITY_FLOOR = 5_000.0        # minimum $ liquidity to trust the line
HIGH_LIQUIDITY = 50_000.0        # "high liquidity" qualifier


@dataclass
class AnchorAlert:
    """Fired when audited probability diverges from market implied probability."""
    event_id: str
    event_title: str
    side_label: str
    p_audited: float        # internal probability after personnel + structure
    p_market: float         # implied probability from the best available source
    delta: float            # p_audited - p_market (positive = market undervalues)
    liquidity: float
    source: str             # "kalshi", "polymarket", or "merged"
    confidence: str         # "high", "medium", "low"

    @property
    def is_value(self) -> bool:
        """True when our model says the market is under-pricing this outcome."""
        return self.delta > 0

    def __repr__(self) -> str:
        direction = "UNDERVALUED" if self.is_value else "OVERVALUED"
        return (
            f"AnchorAlert({direction} | {self.side_label} | "
            f"audit={self.p_audited:.3f} mkt={self.p_market:.3f} "
            f"Δ={self.delta:+.3f} liq=${self.liquidity:,.0f} [{self.confidence}])"
        )


def _confidence_level(liquidity: float, delta: float) -> str:
    if liquidity >= HIGH_LIQUIDITY and abs(delta) >= 0.12:
        return "high"
    if liquidity >= LIQUIDITY_FLOOR and abs(delta) >= ANCHOR_THRESHOLD:
        return "medium"
    return "low"


def _best_market_prob(leg: Optional[ContractLeg]) -> Optional[float]:
    if leg is None:
        return None
    return leg.midpoint_probability


def scan_for_anchors(
    market: MarketState,
    audited_prob_a: float,
    audited_prob_b: float,
    anchor_threshold: float = ANCHOR_THRESHOLD,
    liquidity_floor: float = LIQUIDITY_FLOOR,
) -> list[AnchorAlert]:
    """Compare audited probabilities against market prices and return alerts."""
    alerts: list[AnchorAlert] = []

    merged = market.merged_legs()
    if not merged:
        return alerts

    sides = [
        (audited_prob_a, 0, "A"),
        (audited_prob_b, 1 if len(merged) > 1 else 0, "B"),
    ]

    for p_audited, leg_idx, side_tag in sides:
        if leg_idx >= len(merged):
            continue

        kalshi_leg, poly_leg = merged[leg_idx]

        # Use Polymarket midpoint if available (richer order book), else Kalshi
        p_market = None
        source = "none"
        liquidity = 0.0

        if poly_leg:
            p_market = _best_market_prob(poly_leg)
            source = "polymarket"
            liquidity = poly_leg.order_book.total_liquidity if poly_leg.order_book else poly_leg.volume

        if kalshi_leg:
            kalshi_p = _best_market_prob(kalshi_leg)
            kalshi_liq = kalshi_leg.volume
            if p_market is None or kalshi_liq > liquidity:
                p_market = kalshi_p
                source = "kalshi"
                liquidity = kalshi_liq

        if p_market is None:
            continue

        # Combine liquidity from both sources if both exist
        total_liq = liquidity
        if poly_leg and kalshi_leg:
            poly_liq = poly_leg.order_book.total_liquidity if poly_leg.order_book else poly_leg.volume
            total_liq = poly_liq + kalshi_leg.volume
            source = "merged"

        delta = p_audited - p_market

        if abs(delta) >= anchor_threshold and total_liq >= liquidity_floor:
            label = kalshi_leg.label if kalshi_leg else (poly_leg.label if poly_leg else side_tag)
            alert = AnchorAlert(
                event_id=market.event_id,
                event_title=market.event_title,
                side_label=label,
                p_audited=p_audited,
                p_market=p_market,
                delta=delta,
                liquidity=total_liq,
                source=source,
                confidence=_confidence_level(total_liq, delta),
            )
            alerts.append(alert)
            logger.info("Anchor Alert: %s", alert)

    return alerts
