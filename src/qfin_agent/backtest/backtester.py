"""Single-asset daily simulation with next-open fills and a reconciled cash ledger."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from qfin_agent.agents.technical import MIN_BARS
from qfin_agent.backtest.engines import SignalEngine
from qfin_agent.data.sessions import validate_daily_bars
from qfin_agent.models.schemas import OHLCVBar, Recommendation
from qfin_agent.policy import (
    PolicyConfig,
    PolicyResult,
    PortfolioSnapshot,
    Position,
    ProposedTarget,
    TargetAction,
    evaluate_policy,
)

SESSIONS_PER_YEAR = 252
MIN_ANNUALIZATION_SESSIONS = 60


class BacktestConfig(BaseModel):
    """Simulation settings. Shares are fractional; cash earns nothing."""

    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    ticker: str
    lookback_bars: int = Field(default=MIN_BARS, ge=MIN_BARS)
    initial_capital: float = Field(default=100_000.0, gt=0)
    initial_weight: float = Field(default=0.0, ge=0, le=1, description="Weight already held before the first decision.")
    fee_bps: float = Field(default=2.0, ge=0, lt=10_000)
    slippage_bps: float = Field(default=0.0, ge=0, lt=10_000)


class LedgerEntry(BaseModel):
    """One session: the decision made at the previous close and what happened at this open."""

    model_config = ConfigDict(frozen=True)

    session: date
    decided_on: date
    recommendation: Recommendation
    decision: PolicyResult
    fill_check: PolicyResult | None
    filled_weight: float | None
    shares: float
    cash: float
    turnover: float
    fees: float
    slippage: float
    dividends: float
    equity_open: float
    equity_close: float
    weight_close: float
    daily_return: float
    market_return: float


class BacktestResult(BaseModel):
    """Simulated outcome. Annualized figures are omitted for samples under 60 sessions."""

    engine: str
    config: BacktestConfig
    policy_version: str
    total_return: float
    annualized_return: float | None
    annualized_volatility: float | None
    sharpe_ratio: float | None = Field(description="Uses a zero risk-free rate.")
    max_drawdown: float
    positive_day_rate: float | None = Field(description="Share of invested sessions with a positive return.")
    trades: int
    turnover: float
    fees: float
    slippage: float
    dividends: float
    entries: list[LedgerEntry]


@dataclass
class _Book:
    cash: float
    shares: float
    peak: float
    max_drawdown: float = 0.0

    def equity(self, price: float) -> float:
        return self.cash + self.shares * price

    def snapshot(self, ticker: str, price: float) -> PortfolioSnapshot:
        equity = self.equity(price)
        weight = min(1.0, self.shares * price / equity)
        drawdown = max(0.0, 1 - equity / max(self.peak, equity))
        return PortfolioSnapshot(
            cash_weight=1 - weight,
            positions=[Position(ticker=ticker, weight=weight)] if weight > 0 else [],
            current_drawdown=drawdown,
            max_drawdown=max(self.max_drawdown, drawdown),
        )

    def mark(self, price: float) -> None:
        equity = self.equity(price)
        self.peak = max(self.peak, equity)
        self.max_drawdown = max(self.max_drawdown, 1 - equity / self.peak)


def shares_for_weight(equity: float, held: float, price: float, weight: float, fee: float, slip: float) -> float:
    """Return the signed share change that lands exactly on `weight` of equity after costs.

    Each unit of notional traded at the open costs k: (1+slip)(1+fee)-1 to buy, 1-(1-slip)(1-fee)
    to sell. Solving (held + d) * price = weight * (equity - |d| * price * k) keeps a boundary fill
    from drifting over its cap because costs shrank the denominator.
    """
    gap = weight * equity - held * price
    if gap >= 0:
        k = (1 + slip) * (1 + fee) - 1
        return gap / (price * (1 + weight * k))
    k = 1 - (1 - slip) * (1 - fee)
    return max(-held, gap / (price * (1 - weight * k)))


class Backtester:
    """Replays decisions through the same policy the analyst service uses."""

    def __init__(self, policy: PolicyConfig):
        self._policy = policy

    def run(self, config: BacktestConfig, bars: Sequence[OHLCVBar], engine: SignalEngine) -> BacktestResult:
        validate_daily_bars(bars)
        if len(bars) <= config.lookback_bars:
            raise ValueError(f"Need more than {config.lookback_bars} bars, got {len(bars)}.")

        first_close = bars[config.lookback_bars - 1].close
        capital = config.initial_capital
        book = _Book(
            cash=capital * (1 - config.initial_weight),
            shares=capital * config.initial_weight / first_close,
            peak=capital,
        )
        entries = []
        for index in range(config.lookback_bars, len(bars)):
            window = bars[index - config.lookback_bars : index]
            entries.append(self._session(config, engine, window, bars[index], book))
        return _summarize(engine.name, config, self._policy.version, entries, book.max_drawdown)

    def _session(
        self, config: BacktestConfig, engine: SignalEngine, window: Sequence[OHLCVBar], bar: OHLCVBar, book: _Book
    ) -> LedgerEntry:
        ticker, prior = config.ticker, window[-1]
        equity_before = book.equity(prior.close)
        at_close = book.snapshot(ticker, prior.close)
        signal = engine.decide(ticker, window, at_close)
        decision = evaluate_policy(signal.proposal, at_close, self._policy)

        # Ex-date cash belongs to whoever held at the previous close.
        dividends = book.shares * bar.dividend
        book.cash += dividends
        equity_open = book.equity(bar.open)

        fill_check, filled, turnover, fees, slippage = None, None, 0.0, 0.0, 0.0
        if decision.authorizes_trade:
            approved = ProposedTarget(
                ticker=ticker,
                action=TargetAction.SET_WEIGHT,
                weight=decision.approved_weight,
                source=signal.proposal.source,
            )
            fill_check = evaluate_policy(approved, book.snapshot(ticker, bar.open), self._policy)
            if fill_check.approved_weight is not None:
                fee, slip = config.fee_bps / 10_000, config.slippage_bps / 10_000
                delta = shares_for_weight(equity_open, book.shares, bar.open, fill_check.approved_weight, fee, slip)
                price = bar.open * (1 + math.copysign(slip, delta))
                fees = abs(delta) * price * fee
                slippage = abs(delta) * bar.open * slip
                turnover = abs(delta) * bar.open / equity_open
                book.cash -= delta * price + fees
                book.shares += delta
                if abs(book.cash) < 1e-9 * equity_open:
                    book.cash = 0.0  # A 100% target leaves floating-point dust.
                filled = book.shares * bar.open / book.equity(bar.open)

        book.mark(bar.close)
        equity_close = book.equity(bar.close)
        return LedgerEntry(
            session=bar.timestamp.date(),
            decided_on=prior.timestamp.date(),
            recommendation=signal.recommendation,
            decision=decision,
            fill_check=fill_check,
            filled_weight=filled,
            shares=book.shares,
            cash=book.cash,
            turnover=turnover,
            fees=fees,
            slippage=slippage,
            dividends=dividends,
            equity_open=equity_open,
            equity_close=equity_close,
            weight_close=book.shares * bar.close / equity_close,
            daily_return=equity_close / equity_before - 1,
            market_return=(bar.close + bar.dividend) / prior.close - 1,
        )


def _summarize(
    name: str, config: BacktestConfig, policy_version: str, entries: list[LedgerEntry], max_drawdown: float
) -> BacktestResult:
    returns = np.asarray([e.daily_return for e in entries])
    total = entries[-1].equity_close / config.initial_capital - 1
    annual_return = annual_vol = sharpe = None
    if len(returns) >= MIN_ANNUALIZATION_SESSIONS:
        annual_return = float((1 + total) ** (SESSIONS_PER_YEAR / len(returns)) - 1)
        annual_vol = float(returns.std(ddof=1) * math.sqrt(SESSIONS_PER_YEAR))
        if annual_vol > 1e-12:
            sharpe = float(returns.mean() * SESSIONS_PER_YEAR / annual_vol)
    invested = [e.daily_return for e in entries if e.weight_close > 0 or e.turnover > 0]
    return BacktestResult(
        engine=name,
        config=config,
        policy_version=policy_version,
        total_return=total,
        annualized_return=annual_return,
        annualized_volatility=annual_vol,
        sharpe_ratio=sharpe,
        max_drawdown=max_drawdown,
        positive_day_rate=sum(r > 0 for r in invested) / len(invested) if invested else None,
        trades=sum(e.filled_weight is not None for e in entries),
        turnover=math.fsum(e.turnover for e in entries),
        fees=math.fsum(e.fees for e in entries),
        slippage=math.fsum(e.slippage for e in entries),
        dividends=math.fsum(e.dividends for e in entries),
        entries=entries,
    )
