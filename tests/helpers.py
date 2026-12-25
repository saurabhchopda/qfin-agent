"""Builders shared by tests. Everything here is synthetic."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from datetime import UTC, date, datetime, timedelta

from qfin_agent.backtest import SignalDecision
from qfin_agent.models.schemas import OHLCVBar, Recommendation
from qfin_agent.policy import PolicyConfig, PortfolioSnapshot, Position, target_for


def session_dates(count: int, start: date = date(2024, 1, 1)) -> list[date]:
    """Return `count` weekdays starting at `start`."""
    days: list[date] = []
    current = start
    while len(days) < count:
        if current.weekday() < 5:
            days.append(current)
        current += timedelta(days=1)
    return days


def bar(day: date, open_: float, close: float, **extra: float) -> OHLCVBar:
    high, low = max(open_, close), min(open_, close)
    return OHLCVBar(
        timestamp=datetime(day.year, day.month, day.day, tzinfo=UTC),
        open=open_,
        high=extra.pop("high", high),
        low=extra.pop("low", low),
        close=close,
        volume=1_000_000,
        **extra,
    )


def flat_bars(count: int, price: float = 100.0) -> list[OHLCVBar]:
    return [bar(day, price, price) for day in session_dates(count)]


def bars_from(prices: Sequence[tuple[float, float]], warmup: int = 60, price: float = 100.0) -> list[OHLCVBar]:
    """`warmup` flat sessions at `price`, followed by explicit (open, close) sessions."""
    days = session_dates(warmup + len(prices))
    head = [bar(day, price, price) for day in days[:warmup]]
    return head + [bar(day, o, c) for day, (o, c) in zip(days[warmup:], prices, strict=True)]


def rising_bars(count: int, slope: float = 0.1, start: float = 100.0) -> list[OHLCVBar]:
    out = []
    for i, day in enumerate(session_dates(count)):
        close = start + slope * i
        out.append(bar(day, close - 0.2, close, high=close + 0.4, low=close - 0.5))
    return out


def path_bars(path: Callable[[int], float], count: int) -> list[OHLCVBar]:
    return [bar(day, path(i), path(i)) for i, day in enumerate(session_dates(count))]


class ScriptedEngine:
    """Emits a fixed sequence of recommendations and records the snapshots it was shown."""

    name = "scripted"

    def __init__(self, script: Sequence[Recommendation], weight: float = 0.10):
        self._script = list(script)
        self._weight = weight
        self.seen: list[PortfolioSnapshot] = []

    def decide(self, ticker: str, window: Sequence[OHLCVBar], portfolio: PortfolioSnapshot) -> SignalDecision:
        self.seen.append(portfolio)
        recommendation = self._script.pop(0) if self._script else Recommendation.HOLD
        return SignalDecision(
            recommendation=recommendation,
            proposal=target_for(ticker, recommendation, buy_weight=self._weight, source="heuristic"),
        )


def portfolio(
    issuer: float = 0.05, other: float = 0.60, ticker: str = "X", drawdown: float | None = 0.0, **extra: float
) -> PortfolioSnapshot:
    positions = [Position(ticker=ticker, weight=issuer)] if issuer else []
    if other:
        positions.append(Position(ticker="OTHER", weight=other))
    return PortfolioSnapshot(
        cash_weight=round(1 - issuer - other, 12), positions=positions, current_drawdown=drawdown, **extra
    )


OPEN_POLICY = PolicyConfig(max_position_weight=1.0, max_gross_exposure=1.0, max_drawdown_pct=0.99)
