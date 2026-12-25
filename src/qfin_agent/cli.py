"""Command line entry point. Results go to stdout as JSON; logs go to stderr."""

from __future__ import annotations

import argparse
import asyncio
import sys
from collections.abc import Sequence
from pathlib import Path

from qfin_agent.config import configure_logging, get_settings
from qfin_agent.policy import PortfolioSnapshot

COMMANDS = ("research",)


def _add_research(subparsers: argparse._SubParsersAction) -> None:
    parser = subparsers.add_parser(
        "research", help="Live news and price research (needs network)", description="Live research on one ticker."
    )
    parser.add_argument("ticker", type=str.upper)
    parser.add_argument("--period", default="6mo")
    parser.add_argument("--interval", default="1d", choices=["1d"])
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--backtest", action="store_true", help="Simulate the price-only heuristic.")
    mode.add_argument("--rolling", "--walk-forward", action="store_true", help="Rolling diagnostics. Fits nothing.")
    parser.add_argument("--portfolio", type=Path, help="JSON file with cash_weight, positions and current_drawdown.")
    parser.add_argument("--propose-weight", type=float, help="Total issuer weight to check against policy.")
    parser.add_argument("--target-weight", "--position-size", type=float, help="Weight a simulated BUY proposes.")
    parser.add_argument("--lookback-bars", type=int, default=60)
    parser.add_argument("--transaction-cost-bps", type=float, default=2.0)
    parser.add_argument("--warmup-bars", "--train-bars", type=int, default=126)
    parser.add_argument("--window-bars", "--test-bars", type=int, default=63)
    parser.add_argument("--step-bars", type=int, default=63)
    parser.set_defaults(handler=_research)


def _research(args: argparse.Namespace) -> int:
    import json

    from qfin_agent import live
    from qfin_agent.backtest import RollingConfig

    settings = get_settings()
    if args.rolling:
        config = RollingConfig(
            ticker=args.ticker,
            warmup_bars=args.warmup_bars,
            window_bars=args.window_bars,
            step_bars=args.step_bars,
            fee_bps=args.transaction_cost_bps,
        )
        job = live.run_rolling(settings, config, period=args.period, target_weight=args.target_weight)
        print(asyncio.run(job).model_dump_json(indent=2))
    elif args.backtest:
        backtest = live.run_backtest(
            args.ticker,
            settings,
            period=args.period,
            target_weight=args.target_weight,
            fee_bps=args.transaction_cost_bps,
            lookback_bars=args.lookback_bars,
        )
        print(asyncio.run(backtest).model_dump_json(indent=2))
    else:
        portfolio = PortfolioSnapshot.model_validate_json(args.portfolio.read_text()) if args.portfolio else None
        report = live.run_research(
            args.ticker, settings, period=args.period, portfolio=portfolio, proposed_weight=args.propose_weight
        )
        print(json.dumps(asyncio.run(report), indent=2))
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="qfin-agent", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_research(subparsers)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_logging()
    args = list(sys.argv[1:] if argv is None else argv)
    if args and not args[0].startswith("-") and args[0] not in COMMANDS:
        args.insert(0, "research")  # `qfin-agent AAPL --backtest` predates subcommands.
    parsed = build_parser().parse_args(args)
    try:
        return parsed.handler(parsed)
    except (ValueError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
