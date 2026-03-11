"""Async runner — real-time polling loop that ties everything together."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Optional

from audit_engine.clients.kalshi import KalshiClient
from audit_engine.clients.polymarket import PolymarketClient
from audit_engine.clients.merger import merge_markets
from audit_engine.audit.pipeline import AuditResult, run_audit
from audit_engine.engine.decision import GameDecision, generate_decision
from audit_engine.schema import MarketState

logger = logging.getLogger(__name__)


@dataclass
class RunnerConfig:
    """Configuration for the polling runner."""
    kalshi_api_key: str = ""
    kalshi_series_ids: list[str] = field(default_factory=lambda: [
        "nba-games", "ncaab-games",
    ])
    polymarket_queries: list[str] = field(default_factory=lambda: [
        "NBA", "college basketball", "tennis ATP", "League of Legends",
    ])
    poll_interval_seconds: float = 60.0
    fetch_order_books: bool = True
    max_cycles: int = 0  # 0 = infinite


@dataclass
class CycleResult:
    """Result of a single polling cycle."""
    timestamp: datetime
    markets: list[MarketState]
    audits: list[AuditResult]
    decisions: list[GameDecision]
    errors: list[str] = field(default_factory=list)


class AuditRunner:
    """Main async runner that polls APIs and runs the audit pipeline."""

    def __init__(self, config: Optional[RunnerConfig] = None):
        self.config = config or RunnerConfig()
        self.kalshi = KalshiClient(api_key=self.config.kalshi_api_key)
        self.polymarket = PolymarketClient()
        self._running = False
        self.history: list[CycleResult] = []

    async def _fetch_all_markets(self) -> tuple[list[MarketState], list[str]]:
        """Fetch from both APIs concurrently and merge."""
        errors: list[str] = []

        kalshi_task = asyncio.create_task(
            self.kalshi.get_sports_markets(self.config.kalshi_series_ids)
        )
        poly_task = asyncio.create_task(
            self.polymarket.get_sports_markets(
                self.config.polymarket_queries,
                fetch_books=self.config.fetch_order_books,
            )
        )

        kalshi_markets: list[MarketState] = []
        poly_markets: list[MarketState] = []

        try:
            kalshi_markets = await kalshi_task
        except Exception as e:
            errors.append(f"Kalshi fetch error: {e}")
            logger.error("Kalshi fetch failed: %s", e)

        try:
            poly_markets = await poly_task
        except Exception as e:
            errors.append(f"Polymarket fetch error: {e}")
            logger.error("Polymarket fetch failed: %s", e)

        merged = merge_markets(kalshi_markets, poly_markets)
        logger.info(
            "Fetched %d Kalshi + %d Polymarket → %d merged markets",
            len(kalshi_markets), len(poly_markets), len(merged),
        )
        return merged, errors

    async def run_cycle(self) -> CycleResult:
        """Execute one polling cycle: fetch → audit → decide."""
        now = datetime.now(timezone.utc)
        markets, errors = await self._fetch_all_markets()

        audits: list[AuditResult] = []
        decisions: list[GameDecision] = []

        for market in markets:
            try:
                audit = run_audit(market)
                audits.append(audit)
                decision = generate_decision(audit)
                decisions.append(decision)
            except Exception as e:
                errors.append(f"Audit error for {market.event_id}: {e}")
                logger.error("Audit failed for %s: %s", market.event_id, e)

        result = CycleResult(
            timestamp=now,
            markets=markets,
            audits=audits,
            decisions=decisions,
            errors=errors,
        )
        self.history.append(result)

        actionable = sum(len(d.actionable_picks) for d in decisions)
        logger.info(
            "Cycle complete: %d markets, %d audits, %d decisions (%d actionable picks)",
            len(markets), len(audits), len(decisions), actionable,
        )
        return result

    async def run(self) -> None:
        """Start the polling loop."""
        self._running = True
        cycle = 0

        logger.info("Starting audit runner (interval=%.0fs)", self.config.poll_interval_seconds)

        try:
            while self._running:
                cycle += 1
                logger.info("=== Cycle %d ===", cycle)

                result = await self.run_cycle()
                self._print_summary(result)

                if 0 < self.config.max_cycles <= cycle:
                    logger.info("Reached max cycles (%d), stopping.", self.config.max_cycles)
                    break

                await asyncio.sleep(self.config.poll_interval_seconds)
        finally:
            await self.close()

    def stop(self) -> None:
        self._running = False

    async def close(self) -> None:
        await self.kalshi.close()
        await self.polymarket.close()

    @staticmethod
    def _print_summary(result: CycleResult) -> None:
        """Print a human-readable summary of the cycle."""
        print(f"\n{'='*70}")
        print(f"  Audit Cycle @ {result.timestamp.strftime('%Y-%m-%d %H:%M:%S UTC')}")
        print(f"  Markets: {len(result.markets)} | Audits: {len(result.audits)}")
        print(f"{'='*70}")

        for decision in result.decisions:
            actionable = decision.actionable_picks
            if not actionable:
                continue
            print(f"\n  {decision.event_title} ({decision.sport.value.upper()})")
            print(f"  {'-'*50}")
            for pick in actionable:
                print(
                    f"    {pick.bet_type.value:>10} | {pick.direction.value:<8} | "
                    f"{pick.confidence.value:<6} | edge={pick.edge:+.3f} | {pick.label}"
                )
                if pick.line is not None:
                    print(f"{'':>15} line: {pick.line}")

        if result.errors:
            print(f"\n  Errors ({len(result.errors)}):")
            for err in result.errors:
                print(f"    - {err}")

        print()
