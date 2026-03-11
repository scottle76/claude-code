"""Backtest Validator

Audits engine decisions against historical market closing prices to measure
accuracy, edge retention, and calibration.
"""

from __future__ import annotations

import csv
import json
import logging
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from audit_engine.engine.decision import Confidence, GameDecision, Pick, PickDirection
from audit_engine.schema import BetType, Sport

logger = logging.getLogger(__name__)


@dataclass
class HistoricalOutcome:
    """A resolved event with actual results."""
    event_id: str
    sport: Sport
    event_title: str
    timestamp: datetime

    # Actual outcomes
    winner: str = ""               # side that won (label)
    final_margin: Optional[float] = None   # actual margin
    final_total: Optional[float] = None    # actual total points/games

    # Closing market prices
    closing_prob_a: float = 0.5
    closing_prob_b: float = 0.5
    closing_spread_line: Optional[float] = None
    closing_total_line: Optional[float] = None


@dataclass
class PickResult:
    """Result of a single pick against the actual outcome."""
    pick: Pick
    outcome: HistoricalOutcome
    correct: bool
    edge_at_close: float     # our prob - closing prob (captures line movement)
    pnl: float               # +1 for correct, -1 for incorrect (unit bet model)


@dataclass
class BacktestReport:
    """Aggregate report across all backtested events."""
    total_picks: int = 0
    correct: int = 0
    incorrect: int = 0
    passed: int = 0           # picks we skipped (Confidence.PASS)

    strong_picks: int = 0
    strong_correct: int = 0
    lean_picks: int = 0
    lean_correct: int = 0

    total_edge: float = 0.0
    edges: list[float] = field(default_factory=list)
    pnl: float = 0.0
    results: list[PickResult] = field(default_factory=list)

    # Per-sport breakdown
    sport_records: dict[str, dict[str, int]] = field(default_factory=dict)

    # Per bet-type breakdown
    bet_type_records: dict[str, dict[str, int]] = field(default_factory=dict)

    @property
    def win_rate(self) -> float:
        acted = self.correct + self.incorrect
        return self.correct / acted if acted > 0 else 0.0

    @property
    def strong_win_rate(self) -> float:
        return self.strong_correct / self.strong_picks if self.strong_picks > 0 else 0.0

    @property
    def lean_win_rate(self) -> float:
        return self.lean_correct / self.lean_picks if self.lean_picks > 0 else 0.0

    @property
    def avg_edge(self) -> float:
        return statistics.mean(self.edges) if self.edges else 0.0

    @property
    def roi(self) -> float:
        acted = self.correct + self.incorrect
        return self.pnl / acted if acted > 0 else 0.0

    def summary(self) -> str:
        lines = [
            "=" * 60,
            "  BACKTEST REPORT",
            "=" * 60,
            f"  Total picks evaluated: {self.total_picks}",
            f"  Acted on: {self.correct + self.incorrect}  |  Passed: {self.passed}",
            f"  Record: {self.correct}W - {self.incorrect}L  ({self.win_rate:.1%})",
            f"  Strong plays: {self.strong_correct}/{self.strong_picks} ({self.strong_win_rate:.1%})",
            f"  Lean plays:   {self.lean_correct}/{self.lean_picks} ({self.lean_win_rate:.1%})",
            f"  Avg edge: {self.avg_edge:+.3f}",
            f"  Unit P&L: {self.pnl:+.1f}  |  ROI: {self.roi:+.1%}",
            "",
            "  By Sport:",
        ]
        for sport, rec in sorted(self.sport_records.items()):
            w, l = rec.get("w", 0), rec.get("l", 0)
            wr = w / (w + l) if (w + l) > 0 else 0
            lines.append(f"    {sport:>10}: {w}W-{l}L ({wr:.1%})")

        lines.append("")
        lines.append("  By Bet Type:")
        for bt, rec in sorted(self.bet_type_records.items()):
            w, l = rec.get("w", 0), rec.get("l", 0)
            wr = w / (w + l) if (w + l) > 0 else 0
            lines.append(f"    {bt:>10}: {w}W-{l}L ({wr:.1%})")

        lines.append("=" * 60)
        return "\n".join(lines)


def _evaluate_pick(pick: Pick, outcome: HistoricalOutcome) -> Optional[PickResult]:
    """Check a single pick against the historical outcome."""
    if pick.confidence == Confidence.PASS:
        return None

    correct = False

    if pick.bet_type == BetType.MONEYLINE:
        if pick.direction == PickDirection.SIDE_A:
            correct = outcome.winner.lower() in outcome.event_title.lower().split(" vs ")[0:1] or \
                      outcome.closing_prob_a > 0.5 and outcome.winner != ""
        elif pick.direction == PickDirection.SIDE_B:
            correct = outcome.winner.lower() in outcome.event_title.lower().split(" vs ")[1:2] or \
                      outcome.closing_prob_b > 0.5 and outcome.winner != ""
        # Simplified: if we can match winner text, use that
        if outcome.winner:
            if pick.direction == PickDirection.SIDE_A:
                correct = pick.label.lower() in outcome.winner.lower() or \
                          outcome.winner.lower() in pick.label.lower()
            else:
                correct = pick.label.lower() in outcome.winner.lower() or \
                          outcome.winner.lower() in pick.label.lower()

    elif pick.bet_type == BetType.SPREAD:
        if outcome.final_margin is not None and pick.line is not None:
            if pick.direction == PickDirection.SIDE_A:
                correct = outcome.final_margin > pick.line
            else:
                correct = outcome.final_margin < -pick.line

    elif pick.bet_type == BetType.TOTAL:
        if outcome.final_total is not None and pick.line is not None:
            if pick.direction == PickDirection.OVER:
                correct = outcome.final_total > pick.line
            else:
                correct = outcome.final_total < pick.line

    edge_at_close = pick.edge  # simplified — ideally compare vs closing line
    pnl = 1.0 if correct else -1.0

    return PickResult(
        pick=pick,
        outcome=outcome,
        correct=correct,
        edge_at_close=edge_at_close,
        pnl=pnl,
    )


def run_backtest(
    decisions: list[GameDecision],
    outcomes: list[HistoricalOutcome],
) -> BacktestReport:
    """Run the backtest: match decisions to outcomes and score."""
    report = BacktestReport()

    # Index outcomes by event_id
    outcome_map: dict[str, HistoricalOutcome] = {o.event_id: o for o in outcomes}

    for decision in decisions:
        outcome = outcome_map.get(decision.event_id)
        if outcome is None:
            logger.warning("No outcome found for event %s", decision.event_id)
            continue

        for pick in decision.picks:
            report.total_picks += 1

            if pick.confidence == Confidence.PASS:
                report.passed += 1
                continue

            result = _evaluate_pick(pick, outcome)
            if result is None:
                report.passed += 1
                continue

            report.results.append(result)
            report.edges.append(result.edge_at_close)
            report.total_edge += result.edge_at_close
            report.pnl += result.pnl

            if result.correct:
                report.correct += 1
            else:
                report.incorrect += 1

            if pick.confidence == Confidence.STRONG:
                report.strong_picks += 1
                if result.correct:
                    report.strong_correct += 1
            elif pick.confidence == Confidence.LEAN:
                report.lean_picks += 1
                if result.correct:
                    report.lean_correct += 1

            # Sport breakdown
            sport_key = decision.sport.value
            if sport_key not in report.sport_records:
                report.sport_records[sport_key] = {"w": 0, "l": 0}
            if result.correct:
                report.sport_records[sport_key]["w"] += 1
            else:
                report.sport_records[sport_key]["l"] += 1

            # Bet type breakdown
            bt_key = pick.bet_type.value
            if bt_key not in report.bet_type_records:
                report.bet_type_records[bt_key] = {"w": 0, "l": 0}
            if result.correct:
                report.bet_type_records[bt_key]["w"] += 1
            else:
                report.bet_type_records[bt_key]["l"] += 1

    return report


def load_outcomes_from_csv(path: str | Path) -> list[HistoricalOutcome]:
    """Load historical outcomes from a CSV file.

    Expected columns: event_id, sport, event_title, timestamp, winner,
                      final_margin, final_total, closing_prob_a, closing_prob_b,
                      closing_spread_line, closing_total_line
    """
    outcomes = []
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            sport_val = row.get("sport", "nba").lower()
            try:
                sport = Sport(sport_val)
            except ValueError:
                sport = Sport.NBA

            outcomes.append(HistoricalOutcome(
                event_id=row["event_id"],
                sport=sport,
                event_title=row.get("event_title", ""),
                timestamp=datetime.fromisoformat(row.get("timestamp", "2024-01-01")),
                winner=row.get("winner", ""),
                final_margin=float(row["final_margin"]) if row.get("final_margin") else None,
                final_total=float(row["final_total"]) if row.get("final_total") else None,
                closing_prob_a=float(row.get("closing_prob_a", 0.5)),
                closing_prob_b=float(row.get("closing_prob_b", 0.5)),
                closing_spread_line=float(row["closing_spread_line"]) if row.get("closing_spread_line") else None,
                closing_total_line=float(row["closing_total_line"]) if row.get("closing_total_line") else None,
            ))
    return outcomes


def load_outcomes_from_json(path: str | Path) -> list[HistoricalOutcome]:
    """Load historical outcomes from a JSON file (list of dicts)."""
    with open(path) as f:
        data = json.load(f)

    outcomes = []
    for item in data:
        sport_val = item.get("sport", "nba").lower()
        try:
            sport = Sport(sport_val)
        except ValueError:
            sport = Sport.NBA

        outcomes.append(HistoricalOutcome(
            event_id=item["event_id"],
            sport=sport,
            event_title=item.get("event_title", ""),
            timestamp=datetime.fromisoformat(item.get("timestamp", "2024-01-01")),
            winner=item.get("winner", ""),
            final_margin=item.get("final_margin"),
            final_total=item.get("final_total"),
            closing_prob_a=item.get("closing_prob_a", 0.5),
            closing_prob_b=item.get("closing_prob_b", 0.5),
            closing_spread_line=item.get("closing_spread_line"),
            closing_total_line=item.get("closing_total_line"),
        ))
    return outcomes
