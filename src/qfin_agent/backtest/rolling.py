"""Rolling diagnostics of a fixed heuristic. Nothing is fitted here.

There is one chronological ledger per strategy. Windows are slices of that ledger, so no window
resets cash, fees or holdings, and each date has exactly one decision: the one made from the
`lookback_bars` sessions that closed before it. Overlapping windows reuse dates and are labelled.
Model fitting lives in `qfin_agent.forecast`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import date

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from qfin_agent.agents.technical import MIN_BARS
from qfin_agent.backtest.backtester import BacktestConfig, Backtester, BacktestResult, LedgerEntry
from qfin_agent.backtest.engines import BuyAndHoldEngine, CashEngine, PriceOnlyEngine
from qfin_agent.models.schemas import OHLCVBar
from qfin_agent.policy import PolicyConfig


class RollingConfig(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)

    ticker: str
    warmup_bars: int = Field(default=MIN_BARS, ge=MIN_BARS, description="Sessions skipped before the first decision.")
    window_bars: int = Field(default=63, ge=2)
    step_bars: int = Field(default=63, ge=1)
    initial_capital: float = Field(default=100_000.0, gt=0)
    fee_bps: float = Field(default=2.0, ge=0, lt=10_000)
    slippage_bps: float = Field(default=0.0, ge=0, lt=10_000)


class RollingWindow(BaseModel):
    start: date
    end: date
    sessions: int
    overlaps_previous: bool
    hindsight_regime: str = Field(description="Labelled from the window's own prices, so not usable as a signal.")
    strategy_return: float
    buy_and_hold_return: float


class RollingResult(BaseModel):
    kind: str = "rolling_heuristic_diagnostic"
    fits_a_model: bool = False
    evidence_note: str = "Price-only rules. This says nothing about retrieval or filing analysis."
    config: RollingConfig
    unique_sessions: int
    window_observations: int
    strategy: BacktestResult
    buy_and_hold: BacktestResult
    cash: BacktestResult
    windows: list[RollingWindow]


class RollingEvaluator:
    def __init__(self, policy: PolicyConfig):
        self._backtester = Backtester(policy)

    def evaluate(self, config: RollingConfig, bars: Sequence[OHLCVBar], engine: PriceOnlyEngine) -> RollingResult:
        available = len(bars) - config.warmup_bars
        starts = list(range(0, available - config.window_bars + 1, config.step_bars))
        if not starts:
            raise ValueError("Not enough bars for one window after the warm-up.")
        used = bars[config.warmup_bars - MIN_BARS : config.warmup_bars + starts[-1] + config.window_bars]
        ledger = BacktestConfig(
            ticker=config.ticker,
            initial_capital=config.initial_capital,
            fee_bps=config.fee_bps,
            slippage_bps=config.slippage_bps,
        )
        strategy = self._backtester.run(ledger, used, engine)
        hold = self._backtester.run(ledger, used, BuyAndHoldEngine(engine.buy_weight))
        cash = self._backtester.run(ledger, used, CashEngine())

        windows = []
        for start in starts:
            stop = start + config.window_bars
            part = strategy.entries[start:stop]
            windows.append(
                RollingWindow(
                    start=part[0].session,
                    end=part[-1].session,
                    sessions=len(part),
                    overlaps_previous=start > 0 and config.step_bars < config.window_bars,
                    hindsight_regime=_regime(part),
                    strategy_return=_compound(part),
                    buy_and_hold_return=_compound(hold.entries[start:stop]),
                )
            )
        return RollingResult(
            config=config,
            unique_sessions=len({e.session for w in starts for e in strategy.entries[w : w + config.window_bars]}),
            window_observations=sum(w.sessions for w in windows),
            strategy=strategy,
            buy_and_hold=hold,
            cash=cash,
            windows=windows,
        )


def _compound(entries: Sequence[LedgerEntry]) -> float:
    return math.prod(1 + e.daily_return for e in entries) - 1


def _regime(entries: Sequence[LedgerEntry]) -> str:
    returns = np.asarray([e.market_return for e in entries])
    if returns.std(ddof=1) * math.sqrt(252) >= 0.35:
        return "high_volatility"
    total = float(np.prod(1 + returns) - 1)
    if abs(total) < 0.05:
        return "sideways"
    return "bull" if total > 0 else "bear"
