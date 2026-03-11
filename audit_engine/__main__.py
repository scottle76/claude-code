"""CLI entry point for the Universal Multi-Sport Audit Engine.

Usage:
    python -m audit_engine run [--cycles N] [--interval SECS]
    python -m audit_engine backtest --outcomes PATH
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import sys
from pathlib import Path


def setup_logging(verbose: bool = False) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )


def cmd_run(args: argparse.Namespace) -> None:
    from audit_engine.engine.runner import AuditRunner, RunnerConfig

    config = RunnerConfig(
        kalshi_api_key=args.kalshi_key or "",
        poll_interval_seconds=args.interval,
        max_cycles=args.cycles,
        fetch_order_books=not args.no_books,
    )
    runner = AuditRunner(config)
    asyncio.run(runner.run())


def cmd_backtest(args: argparse.Namespace) -> None:
    from audit_engine.backtest.validator import (
        load_outcomes_from_csv,
        load_outcomes_from_json,
        run_backtest,
    )
    from audit_engine.engine.runner import AuditRunner, RunnerConfig

    # Load outcomes
    path = Path(args.outcomes)
    if path.suffix == ".json":
        outcomes = load_outcomes_from_json(path)
    elif path.suffix == ".csv":
        outcomes = load_outcomes_from_csv(path)
    else:
        print(f"Unsupported file format: {path.suffix} (use .json or .csv)")
        sys.exit(1)

    print(f"Loaded {len(outcomes)} historical outcomes from {path}")

    # Run a single cycle to get current decisions (for structure demonstration)
    config = RunnerConfig(
        kalshi_api_key=args.kalshi_key or "",
        max_cycles=1,
        fetch_order_books=False,
    )
    runner = AuditRunner(config)

    async def fetch_decisions():
        result = await runner.run_cycle()
        await runner.close()
        return result.decisions

    try:
        decisions = asyncio.run(fetch_decisions())
    except Exception as e:
        logging.warning("Could not fetch live markets for backtest demo: %s", e)
        decisions = []

    if decisions:
        report = run_backtest(decisions, outcomes)
        print(report.summary())
    else:
        print("No live decisions to backtest. Supply decisions via --decisions flag or run live first.")


def main() -> None:
    # Shared flags available in any position
    parent = argparse.ArgumentParser(add_help=False)
    parent.add_argument("-v", "--verbose", action="store_true", help="Enable debug logging")
    parent.add_argument("--kalshi-key", default="", help="Kalshi API key")

    parser = argparse.ArgumentParser(
        prog="audit_engine",
        description="Universal Multi-Sport Audit Engine (Protocol v10.0)",
        parents=[parent],
    )

    sub = parser.add_subparsers(dest="command")

    # Run command
    run_parser = sub.add_parser("run", help="Start the real-time polling loop", parents=[parent])
    run_parser.add_argument("--cycles", type=int, default=0, help="Max polling cycles (0=infinite)")
    run_parser.add_argument("--interval", type=float, default=60.0, help="Poll interval in seconds")
    run_parser.add_argument("--no-books", action="store_true", help="Skip CLOB order book fetches")

    # Backtest command
    bt_parser = sub.add_parser("backtest", help="Run backtest against historical outcomes", parents=[parent])
    bt_parser.add_argument("--outcomes", required=True, help="Path to outcomes file (.json or .csv)")

    args = parser.parse_args()
    setup_logging(args.verbose)

    if args.command == "run":
        cmd_run(args)
    elif args.command == "backtest":
        cmd_backtest(args)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
