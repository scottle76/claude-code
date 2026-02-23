"""Polymarket client — Gamma API for metadata, CLOB API for order book depth and midpoints."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Optional

import aiohttp

from audit_engine.schema import (
    BetType,
    ContractLeg,
    MarketSource,
    MarketState,
    OrderBook,
    OrderBookLevel,
    Participant,
    Sport,
)

logger = logging.getLogger(__name__)

GAMMA_BASE_URL = "https://gamma-api.polymarket.com"
CLOB_BASE_URL = "https://clob.polymarket.com"

SPORT_KEYWORDS = {
    "nba": Sport.NBA,
    "basketball": Sport.NBA,
    "ncaa basketball": Sport.CBB,
    "college basketball": Sport.CBB,
    "cbb": Sport.CBB,
    "tennis": Sport.TENNIS,
    "atp": Sport.TENNIS,
    "wta": Sport.TENNIS,
    "league of legends": Sport.LOL,
    "lol": Sport.LOL,
    "esports": Sport.LOL,
}


def _detect_sport_from_text(text: str) -> Sport:
    text_lower = text.lower()
    for keyword, sport in SPORT_KEYWORDS.items():
        if keyword in text_lower:
            return sport
    return Sport.NBA


def _detect_bet_type(title: str) -> BetType:
    title_lower = title.lower()
    if "spread" in title_lower or "margin" in title_lower:
        return BetType.SPREAD
    if "total" in title_lower or "over/under" in title_lower:
        return BetType.TOTAL
    return BetType.MONEYLINE


class PolymarketClient:
    """Async client for Polymarket Gamma + CLOB APIs."""

    def __init__(self, rate_limit_delay: float = 0.25):
        self.rate_limit_delay = rate_limit_delay
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            self._session = aiohttp.ClientSession(
                headers={"Accept": "application/json"}
            )
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def _get(self, base: str, path: str, params: Optional[dict] = None) -> dict | list:
        session = await self._get_session()
        url = f"{base}{path}"
        await asyncio.sleep(self.rate_limit_delay)
        async with session.get(url, params=params) as resp:
            resp.raise_for_status()
            return await resp.json()

    # ── Gamma API ──────────────────────────────────────────────

    async def search_events(self, query: str, limit: int = 20) -> list[dict]:
        """Search Gamma API for events matching a query."""
        params = {"q": query, "limit": limit, "active": "true"}
        data = await self._get(GAMMA_BASE_URL, "/events", params=params)
        return data if isinstance(data, list) else data.get("data", [])

    async def get_event(self, event_slug: str) -> dict:
        """Fetch a single event by slug from Gamma API."""
        data = await self._get(GAMMA_BASE_URL, f"/events/{event_slug}")
        return data if isinstance(data, dict) else {}

    async def get_markets_for_event(self, event_id: str) -> list[dict]:
        """Fetch all markets (conditions) for an event from Gamma."""
        params = {"event_id": event_id}
        data = await self._get(GAMMA_BASE_URL, "/markets", params=params)
        return data if isinstance(data, list) else data.get("data", [])

    # ── CLOB API ───────────────────────────────────────────────

    async def get_order_book(self, token_id: str) -> OrderBook:
        """Fetch order book depth from CLOB for a given token."""
        try:
            data = await self._get(CLOB_BASE_URL, "/book", params={"token_id": token_id})
        except Exception as e:
            logger.warning("CLOB book fetch failed for %s: %s", token_id, e)
            return OrderBook()

        bids = [
            OrderBookLevel(price=float(b["price"]), size=float(b["size"]))
            for b in data.get("bids", [])
        ]
        asks = [
            OrderBookLevel(price=float(a["price"]), size=float(a["size"]))
            for a in data.get("asks", [])
        ]
        return OrderBook(bids=bids, asks=asks, timestamp=datetime.now(timezone.utc))

    async def get_midpoint(self, token_id: str) -> Optional[float]:
        """Get the midpoint price from the CLOB order book."""
        book = await self.get_order_book(token_id)
        return book.midpoint

    # ── Normalization ──────────────────────────────────────────

    async def normalize_market(
        self,
        gamma_event: dict,
        gamma_market: dict,
        fetch_books: bool = True,
    ) -> MarketState:
        """Convert Gamma event + market data into a MarketState with optional CLOB data."""
        title = gamma_event.get("title", gamma_market.get("question", ""))
        sport = _detect_sport_from_text(
            title + " " + gamma_event.get("description", "")
        )
        bet_type = _detect_bet_type(title)

        outcomes = gamma_market.get("outcomes", [])
        tokens = gamma_market.get("clobTokenIds", [])
        if isinstance(tokens, str):
            tokens = tokens.strip("[]").replace('"', "").split(",")
        outcome_prices = gamma_market.get("outcomePrices", [])
        if isinstance(outcome_prices, str):
            import json
            try:
                outcome_prices = json.loads(outcome_prices)
            except (json.JSONDecodeError, TypeError):
                outcome_prices = []

        legs: list[ContractLeg] = []
        for i, outcome in enumerate(outcomes):
            price = float(outcome_prices[i]) if i < len(outcome_prices) else 0.5
            token_id = tokens[i].strip() if i < len(tokens) else ""

            order_book = None
            if fetch_books and token_id:
                order_book = await self.get_order_book(token_id)

            legs.append(
                ContractLeg(
                    label=outcome,
                    implied_probability=price,
                    source=MarketSource.POLYMARKET,
                    order_book=order_book,
                    volume=float(gamma_market.get("volume", 0)),
                    last_price=price,
                )
            )

        participants = [Participant(name=o) for o in outcomes[:2]]

        end_date_str = gamma_market.get("endDate") or gamma_event.get("endDate")
        start_time = datetime.now(timezone.utc)
        if end_date_str:
            try:
                start_time = datetime.fromisoformat(end_date_str.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                pass

        return MarketState(
            event_id=gamma_market.get("id", gamma_event.get("id", "")),
            sport=sport,
            event_title=title,
            participants=participants,
            start_time=start_time,
            bet_type=bet_type,
            polymarket_legs=legs,
            fetched_at=datetime.now(timezone.utc),
            raw_polymarket={"event": gamma_event, "market": gamma_market},
        )

    async def get_sports_markets(self, queries: list[str], fetch_books: bool = True) -> list[MarketState]:
        """Search for and normalize sports markets from Polymarket."""
        results: list[MarketState] = []
        for query in queries:
            try:
                events = await self.search_events(query)
                for event in events:
                    event_id = event.get("id", "")
                    markets = event.get("markets", [])
                    if not markets and event_id:
                        markets = await self.get_markets_for_event(event_id)
                    for market in markets:
                        state = await self.normalize_market(event, market, fetch_books=fetch_books)
                        results.append(state)
            except Exception as e:
                logger.error("Failed to fetch Polymarket query '%s': %s", query, e)
        return results
