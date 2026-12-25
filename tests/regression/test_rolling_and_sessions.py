"""Rolling evaluation honesty and daily-session validation."""

from __future__ import annotations

from datetime import UTC, date, datetime, timedelta

import pytest

from helpers import OPEN_POLICY, bar, flat_bars, path_bars, rising_bars
from qfin_agent.backtest import BacktestConfig, Backtester, PriceOnlyEngine, RollingConfig, RollingEvaluator
from qfin_agent.data.sessions import SessionDataError, validate_daily_bars


def test_d_overlapping_windows_share_one_ledger() -> None:
    """180 bars with 60/60/30 gave 180 observations over 120 dates and three silent resets."""
    bars = path_bars(lambda i: 100 + 0.1 * i + (3 if i % 7 < 3 else 0), 180)
    result = RollingEvaluator(OPEN_POLICY).evaluate(
        RollingConfig(ticker="X", warmup_bars=60, window_bars=60, step_bars=30), bars, PriceOnlyEngine(buy_weight=0.5)
    )
    assert result.unique_sessions == 120
    assert result.window_observations == 180
    assert [w.overlaps_previous for w in result.windows] == [False, True, True]
    dates = [e.session for e in result.strategy.entries]
    assert len(dates) == len(set(dates)) == 120
    full = Backtester(OPEN_POLICY).run(BacktestConfig(ticker="X"), bars, PriceOnlyEngine(buy_weight=0.5))
    assert result.strategy.total_return == full.total_return
    assert result.fits_a_model is False


def test_benchmarks_share_dates_costs_and_exposure() -> None:
    result = RollingEvaluator(OPEN_POLICY).evaluate(
        RollingConfig(ticker="X", window_bars=60, step_bars=60), rising_bars(180), PriceOnlyEngine(buy_weight=0.5)
    )
    assert result.cash.total_return == 0
    assert result.cash.trades == 0
    assert result.buy_and_hold.trades == 1
    assert result.buy_and_hold.entries[0].filled_weight == pytest.approx(0.5)
    sessions = {tuple(e.session for e in r.entries) for r in (result.strategy, result.cash, result.buy_and_hold)}
    assert len(sessions) == 1


def test_windows_never_change_a_decision() -> None:
    bars = path_bars(lambda i: 100 + 0.2 * i + (4 if i % 11 < 5 else 0), 240)
    outcomes = [
        RollingEvaluator(OPEN_POLICY)
        .evaluate(RollingConfig(ticker="X", window_bars=60, step_bars=s), bars, PriceOnlyEngine(buy_weight=0.5))
        .strategy.total_return
        for s in (20, 60)
    ]
    assert outcomes[0] == outcomes[1]


def test_lookback_below_the_technical_minimum_is_rejected_at_configuration() -> None:
    with pytest.raises(ValueError, match="60"):
        BacktestConfig(ticker="X", lookback_bars=30)


def _raises(bars, match: str, **kwargs) -> None:
    with pytest.raises(SessionDataError, match=match):
        validate_daily_bars(bars, **kwargs)


def test_bad_sessions_are_rejected() -> None:
    bars = flat_bars(10)
    _raises([*bars[:5], bars[4], *bars[5:]], "duplicate")
    _raises([bars[1], bars[0], *bars[2:]], "chronological")
    _raises([*bars[:5], bars[5].model_copy(update={"close": float("nan")}), *bars[6:]], "non-finite")
    _raises([bars[0].model_copy(update={"open": 0.0})], "positive")
    _raises([bars[0].model_copy(update={"high": 90.0})], "high/low")
    _raises([*bars[:2], bar(bars[1].timestamp.date() + timedelta(days=20), 100, 100)], "gap")
    _raises([bar(date(2024, 1, 6), 100, 100)], "weekend")
    _raises([bars[0].model_copy(update={"split_ratio": 2.0})], "split", price_basis="raw")
    validate_daily_bars([bars[0].model_copy(update={"split_ratio": 2.0})], price_basis="split_adjusted")


def test_incomplete_session_is_rejected() -> None:
    """09:30-16:00 New York. 20:30 UTC on 2024-01-02 is 15:30 New York."""
    bars = flat_bars(2)
    _raises(bars, "incomplete", as_of=datetime(2024, 1, 2, 20, 30, tzinfo=UTC))
    validate_daily_bars(bars, as_of=datetime(2024, 1, 2, 21, 0, tzinfo=UTC))


@pytest.mark.parametrize("interval", ["1h", "5m", "1wk"])
def test_intervals_other_than_daily_are_rejected(interval: str) -> None:
    from qfin_agent.models.schemas import MarketDataRequest

    with pytest.raises(ValueError):
        MarketDataRequest(ticker="X", interval=interval)
