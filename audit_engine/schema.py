"""Unified Data Schema — standardizes data from Kalshi and Polymarket into a single MarketState."""

from __future__ import annotations

import enum
from dataclasses import dataclass, field
from datetime import datetime
from typing import Optional


class Sport(enum.Enum):
    NBA = "nba"
    CBB = "cbb"
    TENNIS = "tennis"
    LOL = "lol"


class MarketSource(enum.Enum):
    KALSHI = "kalshi"
    POLYMARKET = "polymarket"


class BetType(enum.Enum):
    MONEYLINE = "moneyline"
    SPREAD = "spread"
    TOTAL = "total"


@dataclass
class OrderBookLevel:
    """Single price/size level in an order book."""
    price: float
    size: float


@dataclass
class OrderBook:
    """Order book depth from CLOB API."""
    bids: list[OrderBookLevel] = field(default_factory=list)
    asks: list[OrderBookLevel] = field(default_factory=list)
    timestamp: Optional[datetime] = None

    @property
    def midpoint(self) -> Optional[float]:
        if not self.bids or not self.asks:
            return None
        best_bid = max(self.bids, key=lambda l: l.price).price
        best_ask = min(self.asks, key=lambda l: l.price).price
        return (best_bid + best_ask) / 2.0

    @property
    def spread(self) -> Optional[float]:
        if not self.bids or not self.asks:
            return None
        best_bid = max(self.bids, key=lambda l: l.price).price
        best_ask = min(self.asks, key=lambda l: l.price).price
        return best_ask - best_bid

    @property
    def total_bid_liquidity(self) -> float:
        return sum(l.price * l.size for l in self.bids)

    @property
    def total_ask_liquidity(self) -> float:
        return sum(l.price * l.size for l in self.asks)

    @property
    def total_liquidity(self) -> float:
        return self.total_bid_liquidity + self.total_ask_liquidity


@dataclass
class Participant:
    """A team or player in the event."""
    name: str
    identifier: str = ""
    metadata: dict = field(default_factory=dict)


@dataclass
class ContractLeg:
    """Single contract/outcome within a market (e.g., 'Team A wins')."""
    label: str
    implied_probability: float
    source: MarketSource = MarketSource.KALSHI
    order_book: Optional[OrderBook] = None
    volume: float = 0.0
    last_price: Optional[float] = None

    @property
    def midpoint_probability(self) -> float:
        """Use order book midpoint if available, else implied probability."""
        if self.order_book and self.order_book.midpoint is not None:
            return self.order_book.midpoint
        return self.implied_probability


@dataclass
class MarketState:
    """Unified representation of a sports market across Kalshi and Polymarket.

    This is the single canonical object consumed by the audit pipeline.
    """
    event_id: str
    sport: Sport
    event_title: str
    participants: list[Participant]
    start_time: datetime
    bet_type: BetType = BetType.MONEYLINE

    # Contract legs keyed by source
    kalshi_legs: list[ContractLeg] = field(default_factory=list)
    polymarket_legs: list[ContractLeg] = field(default_factory=list)

    # Aggregated fields populated during normalization
    line: Optional[float] = None  # spread or total line
    fetched_at: Optional[datetime] = None
    raw_kalshi: Optional[dict] = None
    raw_polymarket: Optional[dict] = None

    @property
    def best_implied_yes(self) -> Optional[float]:
        """Best (lowest) implied probability for the first outcome across sources."""
        probs = []
        for leg in self.kalshi_legs[:1]:
            probs.append(leg.midpoint_probability)
        for leg in self.polymarket_legs[:1]:
            probs.append(leg.midpoint_probability)
        return min(probs) if probs else None

    @property
    def max_liquidity(self) -> float:
        """Maximum liquidity across all legs and sources."""
        liq = 0.0
        for leg in self.kalshi_legs + self.polymarket_legs:
            if leg.order_book:
                liq = max(liq, leg.order_book.total_liquidity)
            liq = max(liq, leg.volume)
        return liq

    def merged_legs(self) -> list[tuple[Optional[ContractLeg], Optional[ContractLeg]]]:
        """Pair up Kalshi and Polymarket legs by label for comparison."""
        kalshi_map = {leg.label.lower(): leg for leg in self.kalshi_legs}
        poly_map = {leg.label.lower(): leg for leg in self.polymarket_legs}
        all_labels = list(dict.fromkeys(
            [l.lower() for l in [leg.label for leg in self.kalshi_legs]]
            + [l.lower() for l in [leg.label for leg in self.polymarket_legs]]
        ))
        return [
            (kalshi_map.get(label), poly_map.get(label))
            for label in all_labels
        ]
