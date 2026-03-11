"""Kalshi API client — pulls sports event contracts via GET /series/{series_id}/markets."""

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
    Participant,
    Sport,
)

logger = logging.getLogger(__name__)

KALSHI_BASE_URL = "https://api.elections.kalshi.com/trade-api/v2"

# Map Kalshi series tags to our Sport enum
SPORT_TAG_MAP = {
    "nba": Sport.NBA,
    "ncaab": Sport.CBB,
    "cbb": Sport.CBB,
    "tennis": Sport.TENNIS,
    "lol": Sport.LOL,
    "esports": Sport.LOL,
}


def _parse_bet_type(ticker: str, title: str) -> BetType:
    title_lower = title.lower()
    if "spread" in title_lower or "margin" in title_lower:
        return BetType.SPREAD
    if "total" in title_lower or "over" in title_lower or "under" in title_lower:
        return BetType.TOTAL
    return BetType.MONEYLINE


def _extract_line(title: str) -> Optional[float]:
    """Try to pull a numeric line from the market title (e.g. 'Over 215.5')."""
    import re
    match = re.search(r"[+-]?\d+\.?\d*", title)
    if match:
        return float(match.group())
    return None


def _detect_sport(series_id: str, tags: list[str]) -> Sport:
    for tag in tags:
        tag_lower = tag.lower()
        if tag_lower in SPORT_TAG_MAP:
            return SPORT_TAG_MAP[tag_lower]
    series_lower = series_id.lower()
    for key, sport in SPORT_TAG_MAP.items():
        if key in series_lower:
            return sport
    return Sport.NBA  # default


class KalshiClient:
    """Async client for the Kalshi trading API."""

    def __init__(
        self,
        api_key: str = "",
        base_url: str = KALSHI_BASE_URL,
        rate_limit_delay: float = 0.25,
    ):
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.rate_limit_delay = rate_limit_delay
        self._session: Optional[aiohttp.ClientSession] = None

    async def _get_session(self) -> aiohttp.ClientSession:
        if self._session is None or self._session.closed:
            headers = {"Accept": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            self._session = aiohttp.ClientSession(headers=headers)
        return self._session

    async def close(self) -> None:
        if self._session and not self._session.closed:
            await self._session.close()

    async def _get(self, path: str, params: Optional[dict] = None) -> dict:
        session = await self._get_session()
        url = f"{self.base_url}{path}"
        await asyncio.sleep(self.rate_limit_delay)
        async with session.get(url, params=params) as resp:
            resp.raise_for_status()
            return await resp.json()

    async def fetch_series_markets(self, series_id: str) -> list[dict]:
        """GET /series/{series_id}/markets — returns raw market dicts."""
        data = await self._get(f"/series/{series_id}/markets")
        return data.get("markets", [])

    async def fetch_market(self, ticker: str) -> dict:
        """GET /markets/{ticker} — single market detail."""
        data = await self._get(f"/markets/{ticker}")
        return data.get("market", data)

    def normalize_market(self, raw: dict, sport_hint: Optional[Sport] = None) -> MarketState:
        """Convert a raw Kalshi market dict into a MarketState."""
        ticker = raw.get("ticker", "")
        title = raw.get("title", raw.get("subtitle", ""))
        tags = raw.get("tags", [])
        sport = sport_hint or _detect_sport(ticker, tags)
        bet_type = _parse_bet_type(ticker, title)

        yes_price = raw.get("yes_price", raw.get("last_price", 0.5))
        no_price = raw.get("no_price", 1.0 - yes_price)
        volume = raw.get("volume", 0)

        yes_label = raw.get("yes_sub_title", "Yes")
        no_label = raw.get("no_sub_title", "No")

        legs = [
            ContractLeg(
                label=yes_label,
                implied_probability=yes_price,
                source=MarketSource.KALSHI,
                volume=volume,
                last_price=raw.get("last_price"),
            ),
            ContractLeg(
                label=no_label,
                implied_probability=no_price,
                source=MarketSource.KALSHI,
                volume=volume,
            ),
        ]

        close_time_str = raw.get("close_time") or raw.get("expected_expiration_time")
        start_time = datetime.now(timezone.utc)
        if close_time_str:
            try:
                start_time = datetime.fromisoformat(close_time_str.replace("Z", "+00:00"))
            except (ValueError, AttributeError):
                pass

        participants = []
        if raw.get("yes_sub_title"):
            participants.append(Participant(name=raw["yes_sub_title"], identifier=ticker))
        if raw.get("no_sub_title"):
            participants.append(Participant(name=raw["no_sub_title"], identifier=ticker))

        return MarketState(
            event_id=ticker,
            sport=sport,
            event_title=title,
            participants=participants,
            start_time=start_time,
            bet_type=bet_type,
            kalshi_legs=legs,
            line=_extract_line(title) if bet_type != BetType.MONEYLINE else None,
            fetched_at=datetime.now(timezone.utc),
            raw_kalshi=raw,
        )

    async def get_sports_markets(self, series_ids: list[str]) -> list[MarketState]:
        """Fetch and normalize markets for multiple series IDs."""
        results: list[MarketState] = []
        for series_id in series_ids:
            try:
                raw_markets = await self.fetch_series_markets(series_id)
                sport_hint = _detect_sport(series_id, [])
                for raw in raw_markets:
                    results.append(self.normalize_market(raw, sport_hint=sport_hint))
            except Exception as e:
                logger.error("Failed to fetch Kalshi series %s: %s", series_id, e)
        return results
