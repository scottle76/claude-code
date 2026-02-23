"""Merges Kalshi and Polymarket MarketStates by event matching."""

from __future__ import annotations

import logging
from difflib import SequenceMatcher
from datetime import timedelta

from audit_engine.schema import MarketState

logger = logging.getLogger(__name__)

SIMILARITY_THRESHOLD = 0.55
TIME_WINDOW = timedelta(hours=6)


def _similarity(a: str, b: str) -> float:
    return SequenceMatcher(None, a.lower(), b.lower()).ratio()


def merge_markets(
    kalshi_markets: list[MarketState],
    poly_markets: list[MarketState],
) -> list[MarketState]:
    """Match and merge MarketStates from both sources into unified objects.

    Matching is based on event title similarity + time proximity + sport.
    """
    merged: list[MarketState] = []
    used_poly: set[int] = set()

    for km in kalshi_markets:
        best_match: MarketState | None = None
        best_score = 0.0
        best_idx = -1

        for i, pm in enumerate(poly_markets):
            if i in used_poly:
                continue
            if km.sport != pm.sport or km.bet_type != pm.bet_type:
                continue
            time_diff = abs((km.start_time - pm.start_time).total_seconds())
            if time_diff > TIME_WINDOW.total_seconds():
                continue

            score = _similarity(km.event_title, pm.event_title)
            if score > best_score:
                best_score = score
                best_match = pm
                best_idx = i

        if best_match and best_score >= SIMILARITY_THRESHOLD:
            used_poly.add(best_idx)
            km.polymarket_legs = best_match.polymarket_legs
            km.raw_polymarket = best_match.raw_polymarket
            merged.append(km)
            logger.debug(
                "Merged: '%s' <-> '%s' (score=%.2f)",
                km.event_title, best_match.event_title, best_score,
            )
        else:
            merged.append(km)

    # Add unmatched Polymarket markets
    for i, pm in enumerate(poly_markets):
        if i not in used_poly:
            merged.append(pm)

    return merged
