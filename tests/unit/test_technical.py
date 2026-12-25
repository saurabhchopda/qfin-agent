from __future__ import annotations

import pytest

from helpers import flat_bars, rising_bars
from qfin_agent.agents.technical import TechnicalAnalyst
from qfin_agent.models.schemas import Recommendation, TechnicalAnalysisInput, TrendDirection


def analyze(bars):
    return TechnicalAnalyst().analyze(TechnicalAnalysisInput(ticker="X", ohlcv=bars))


def test_uptrend_is_a_buy_signal() -> None:
    out = analyze(rising_bars(80, slope=0.4))
    assert (out.trend, out.recommendation) == (TrendDirection.BULLISH, Recommendation.BUY)


def test_downtrend_is_an_exit_signal() -> None:
    assert analyze(rising_bars(80, slope=-0.4)).recommendation == Recommendation.SELL


def test_flat_prices_are_neutral_not_oversold() -> None:
    out = analyze(flat_bars(60))
    assert out.indicators.rsi_14 == 50
    assert out.recommendation == Recommendation.HOLD


def test_fewer_than_sixty_bars_is_an_error() -> None:
    with pytest.raises(ValueError, match="60"):
        analyze(flat_bars(59))
