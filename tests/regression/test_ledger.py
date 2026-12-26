"""Simulation defects from the review of be8cee0, plus hand-reconciled fills."""

from __future__ import annotations

import pytest

from helpers import OPEN_POLICY, ScriptedEngine, bar, bars_from, flat_bars, path_bars, rising_bars, session_dates
from qfin_agent.backtest import BacktestConfig, Backtester, PriceOnlyEngine
from qfin_agent.models.schemas import Recommendation as R
from qfin_agent.policy import PolicyConfig, PolicyDecision

FREE = {"fee_bps": 0.0, "slippage_bps": 0.0}


def test_d01_approved_size_reaches_the_fill() -> None:
    """63 rising bars: a 5% approval under a 15% cap used to be simulated at 50% or 100%."""
    policy = PolicyConfig(max_position_weight=0.15)
    result = Backtester(policy).run(BacktestConfig(ticker="X"), rising_bars(63), PriceOnlyEngine(buy_weight=0.05))
    first = result.entries[0]
    assert first.recommendation == R.BUY
    assert first.decision.decision == PolicyDecision.APPROVE
    assert first.decision.approved_weight == 0.05
    assert first.filled_weight == pytest.approx(0.05, abs=1e-12)
    assert result.trades == 1
    assert len({entry.shares for entry in result.entries}) == 1  # Later weight changes are price drift only.


def test_d01_oversized_target_is_blocked_not_filled() -> None:
    result = Backtester(PolicyConfig(max_position_weight=0.15)).run(
        BacktestConfig(ticker="X"), rising_bars(63), PriceOnlyEngine(buy_weight=0.50)
    )
    assert {e.decision.decision for e in result.entries} == {PolicyDecision.BLOCK}
    assert all(e.shares == 0 and e.filled_weight is None for e in result.entries)


def test_d05_buy_hold_sell_hold_is_long_only() -> None:
    """Weights used to be +10%, 0%, -10%, 0%, with the short reported as positive."""
    engine = ScriptedEngine([R.BUY, R.HOLD, R.SELL, R.HOLD], weight=0.10)
    result = Backtester(OPEN_POLICY).run(BacktestConfig(ticker="X", fee_bps=2), flat_bars(64), engine)
    weights = [e.weight_close for e in result.entries]
    assert weights == pytest.approx([0.10, 0.10, 0.0, 0.0], abs=1e-12)
    assert [s.weight_of("X") for s in engine.seen] == pytest.approx([0, 0.10, 0.10, 0], abs=1e-12)
    assert result.trades == 2
    # Buy 10% of post-cost equity, then sell it all: two fees of 2 bps on about 10,000.
    buy = 0.10 * 100_000 / (1 + 0.10 * 0.0002)
    assert result.fees == pytest.approx(buy * 0.0002 * 2, abs=1e-9)
    assert result.entries[-1].equity_close == pytest.approx(100_000 - result.fees, abs=1e-9)


def test_d03_new_buyer_does_not_earn_the_gap() -> None:
    bars = bars_from([(110, 110)])
    new = Backtester(OPEN_POLICY).run(BacktestConfig(ticker="X", **FREE), bars, ScriptedEngine([R.BUY], weight=1.0))
    assert new.total_return == 0.0
    assert new.entries[0].filled_weight == 1.0
    holder = Backtester(OPEN_POLICY).run(
        BacktestConfig(ticker="X", initial_weight=0.5, **FREE), bars, ScriptedEngine([R.HOLD])
    )
    assert holder.total_return == pytest.approx(0.05)
    assert holder.entries[0].shares == 500


def test_hand_reconciled_rebalance_and_exit() -> None:
    """100,000 cash. Fee 10 bps, slippage 20 bps.

    Buy 40% at open 50:  k = 1.002*1.001 - 1 = 0.003002
        notional = 40000 / (1 + 0.4*0.003002) = 39951.9258...
    Exit at open 60 receives 60*0.998 per share less 10 bps.
    """
    bars = bars_from([(50, 55), (60, 60)], price=50)
    result = Backtester(OPEN_POLICY).run(
        BacktestConfig(ticker="X", fee_bps=10, slippage_bps=20), bars, ScriptedEngine([R.BUY, R.SELL], weight=0.4)
    )
    buy, sell = result.entries
    notional = 40_000 / (1 + 0.4 * 0.003002)
    shares = notional / 50
    cash = 100_000 - shares * 50.1 * 1.001
    assert buy.shares == pytest.approx(shares, abs=1e-9)
    assert buy.fees == pytest.approx(shares * 50.1 * 0.001, abs=1e-9)
    assert buy.slippage == pytest.approx(shares * 0.1, abs=1e-9)
    assert buy.cash == pytest.approx(cash, abs=1e-9)
    assert buy.filled_weight == pytest.approx(0.4, abs=1e-12)
    assert buy.equity_close == pytest.approx(cash + shares * 55, abs=1e-9)
    assert sell.shares == 0
    assert sell.cash == pytest.approx(cash + shares * 60 * 0.998 * 0.999, abs=1e-9)
    assert sell.turnover == pytest.approx(shares * 60 / (cash + shares * 60), abs=1e-12)


def test_every_session_reconciles() -> None:
    script = [R.BUY, R.HOLD, R.SELL, R.BUY, R.HOLD, R.HOLD, R.SELL]
    prices = [(101, 103), (99, 98), (97, 101), (102, 100), (90, 95), (96, 99), (100, 100)]
    result = Backtester(OPEN_POLICY).run(
        BacktestConfig(ticker="X", fee_bps=7, slippage_bps=3), bars_from(prices), ScriptedEngine(script, weight=0.6)
    )
    shares, cash = 0.0, 100_000.0
    for entry, (open_, close) in zip(result.entries, prices, strict=True):
        delta = entry.shares - shares
        price = open_ * (1.0003 if delta > 0 else 0.9997)
        cash -= delta * price + abs(delta) * price * 0.0007
        shares = entry.shares
        assert entry.cash == pytest.approx(cash, abs=1e-6)
        assert entry.equity_close == pytest.approx(cash + shares * close, abs=1e-6)
    product = 1.0
    for entry in result.entries:
        product *= 1 + entry.daily_return
    assert product - 1 == pytest.approx(result.total_return, abs=1e-12)


def test_constraints_are_rechecked_at_the_open() -> None:
    """Approved at the close, blocked at the open: a gap pushes current drawdown past the limit."""
    policy = PolicyConfig(max_position_weight=1.0, max_drawdown_pct=0.20)
    result = Backtester(policy).run(
        BacktestConfig(ticker="X", initial_weight=0.5, **FREE),
        bars_from([(50, 50)]),
        ScriptedEngine([R.BUY], weight=0.9),
    )
    entry = result.entries[0]
    assert entry.decision.decision == PolicyDecision.APPROVE
    assert entry.fill_check is not None
    assert entry.fill_check.triggered_rules == ["DRAWDOWN_LIMIT"]
    assert entry.filled_weight is None
    assert entry.shares == 500


def test_d04_block_during_drawdown_keeps_shares_and_recovery_reopens() -> None:
    policy = PolicyConfig(max_position_weight=0.9, max_drawdown_pct=0.20)
    result = Backtester(policy).run(
        BacktestConfig(ticker="X", initial_weight=0.8, **FREE),
        bars_from([(60, 60), (60, 60), (130, 130), (130, 130)]),
        ScriptedEngine([R.HOLD, R.BUY, R.HOLD, R.BUY], weight=0.9),
    )
    assert result.entries[1].decision.triggered_rules == ["DRAWDOWN_LIMIT"]
    assert result.entries[1].shares == result.entries[0].shares == 800
    assert result.max_drawdown == pytest.approx(0.32)
    assert result.entries[3].decision.decision == PolicyDecision.APPROVE


def test_all_cash_after_a_breach_stays_blocked_until_a_reviewer_resets() -> None:
    """Documented trade-off: cash cannot recover a drawdown, so re-entry needs a person."""
    policy = PolicyConfig(max_position_weight=1.0, max_drawdown_pct=0.20)
    result = Backtester(policy).run(
        BacktestConfig(ticker="X", initial_weight=1.0, **FREE),
        bars_from([(70, 70), (70, 70), (200, 200)]),
        ScriptedEngine([R.HOLD, R.SELL, R.BUY], weight=0.5),
    )
    assert result.entries[1].shares == 0
    assert result.entries[2].decision.triggered_rules == ["DRAWDOWN_LIMIT"]


def test_dividend_is_credited_to_the_prior_holder_only() -> None:
    days = session_dates(61)
    bars = [bar(d, 100, 100) for d in days[:60]] + [bar(days[60], 98, 98, dividend=2.0)]
    config = BacktestConfig(ticker="X", initial_weight=0.5, **FREE)
    holder = Backtester(OPEN_POLICY).run(config, bars, ScriptedEngine([R.HOLD]))
    assert holder.total_return == pytest.approx(0.0, abs=1e-12)
    assert holder.dividends == pytest.approx(1000)
    buyer = Backtester(OPEN_POLICY).run(BacktestConfig(ticker="X", **FREE), bars, ScriptedEngine([R.BUY], weight=0.5))
    assert buyer.dividends == 0


def test_short_samples_are_not_annualized() -> None:
    result = Backtester(OPEN_POLICY).run(BacktestConfig(ticker="X"), flat_bars(70), ScriptedEngine([]))
    assert result.annualized_return is None
    assert result.sharpe_ratio is None


def test_long_sample_annualization_uses_252_sessions() -> None:
    result = Backtester(OPEN_POLICY).run(
        BacktestConfig(ticker="X", initial_weight=1.0, **FREE),
        path_bars(lambda i: 100 * 1.001**i, 60 + 126),
        ScriptedEngine([]),
    )
    assert result.annualized_return == pytest.approx(1.001**252 - 1, rel=1e-9)
