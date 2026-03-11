"""Unified audit pipeline — combines all three pillars into a single pass."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

from audit_engine.schema import MarketState
from audit_engine.audit.personnel import PersonnelInput, compute_personnel_adjustment
from audit_engine.audit.structure import StructuralInput, compute_structural_resistance
from audit_engine.audit.market import AnchorAlert, scan_for_anchors

logger = logging.getLogger(__name__)


@dataclass
class AuditResult:
    """Output of the full tri-pillar audit for a single market."""
    market: MarketState

    # Raw market implied probabilities
    raw_prob_a: float = 0.5
    raw_prob_b: float = 0.5

    # Adjustments
    personnel_adj_a: float = 0.0
    personnel_adj_b: float = 0.0
    structural_resistance: float = 0.0

    # Final audited probabilities
    audited_prob_a: float = 0.5
    audited_prob_b: float = 0.5

    # Market efficiency alerts
    anchor_alerts: list[AnchorAlert] = field(default_factory=list)

    @property
    def has_value(self) -> bool:
        return any(a.is_value for a in self.anchor_alerts)

    @property
    def best_alert(self) -> Optional[AnchorAlert]:
        value_alerts = [a for a in self.anchor_alerts if a.is_value]
        if not value_alerts:
            return None
        return max(value_alerts, key=lambda a: a.delta)


def _clamp(val: float, lo: float = 0.02, hi: float = 0.98) -> float:
    return max(lo, min(hi, val))


def run_audit(
    market: MarketState,
    personnel_a: Optional[PersonnelInput] = None,
    personnel_b: Optional[PersonnelInput] = None,
    structure: Optional[StructuralInput] = None,
) -> AuditResult:
    """Execute the full tri-pillar audit on a single MarketState."""
    # Step 1: Extract raw implied probabilities from market
    merged = market.merged_legs()
    if merged:
        k_leg_a, p_leg_a = merged[0]
        raw_a = (k_leg_a or p_leg_a).midpoint_probability if (k_leg_a or p_leg_a) else 0.5
        if len(merged) > 1:
            k_leg_b, p_leg_b = merged[1]
            raw_b = (k_leg_b or p_leg_b).midpoint_probability if (k_leg_b or p_leg_b) else 0.5
        else:
            raw_b = 1.0 - raw_a
    else:
        raw_a, raw_b = 0.5, 0.5

    # Step 2: Personnel adjustment
    pa = personnel_a or PersonnelInput()
    pb = personnel_b or PersonnelInput()
    pers_adj_a, pers_adj_b = compute_personnel_adjustment(market, pa, pb)

    # Step 3: Structural resistance
    sr = compute_structural_resistance(market, structure or StructuralInput())

    # Step 4: Compose audited probabilities
    audited_a = _clamp(raw_a + pers_adj_a + sr)
    audited_b = _clamp(raw_b + pers_adj_b - sr)

    # Renormalize so they sum to ~1.0
    total = audited_a + audited_b
    if total > 0:
        audited_a /= total
        audited_b /= total

    # Step 5: Market efficiency scan
    alerts = scan_for_anchors(market, audited_a, audited_b)

    result = AuditResult(
        market=market,
        raw_prob_a=raw_a,
        raw_prob_b=raw_b,
        personnel_adj_a=pers_adj_a,
        personnel_adj_b=pers_adj_b,
        structural_resistance=sr,
        audited_prob_a=audited_a,
        audited_prob_b=audited_b,
        anchor_alerts=alerts,
    )

    logger.info(
        "Audit '%s': raw=(%.3f, %.3f) → audited=(%.3f, %.3f) | %d alerts",
        market.event_title, raw_a, raw_b, audited_a, audited_b, len(alerts),
    )
    return result
