"""Price-only features. Training and live forecasts call the same function on the same 67-session window.

Every feature is a log ratio to the asset's own recent volatility, so nothing carries the absolute
volatility level of the market the model was fitted on.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from qfin_agent.models.schemas import OHLCVBar

SESSIONS_PER_YEAR = 252
HORIZON = 5
RETURNS = 66
WINDOW = RETURNS + 1  # Sessions of prices behind each feature row.
DECAY = 0.94  # RiskMetrics daily decay.
FEATURES = ("ratio_5", "ratio_22", "ratio_66", "range_5", "range_22", "down_5")
# About 1% annualized. Keeps the log finite when prices do not move.
FLOOR = (0.01 / math.sqrt(SESSIONS_PER_YEAR)) ** 2
_EWMA = DECAY ** np.arange(RETURNS - 1, -1, -1)
_EWMA /= _EWMA.sum()

Array = np.ndarray


def price_arrays(bars: Sequence[OHLCVBar]) -> Array:
    """Return a (sessions, 3) array of high, low and close."""
    return np.array([(b.high, b.low, b.close) for b in bars], dtype=np.float64).reshape(-1, 3)


def squared_returns(prices: Array) -> Array:
    """Squared daily close-to-close log returns. One shorter than the input."""
    return np.diff(np.log(prices[:, 2])) ** 2


def annualized_pct(daily_variance: Array) -> Array:
    return 100 * np.sqrt(SESSIONS_PER_YEAR * daily_variance)


def feature_rows(prices: Array) -> tuple[Array, Array]:
    """Return (features, base daily variance). Row i uses only sessions i to i + 66 of the input."""
    if len(prices) < WINDOW:
        raise ValueError(f"{WINDOW} sessions are needed, got {len(prices)}")
    returns = np.diff(np.log(prices[:, 2]))
    windows = sliding_window_view(returns, RETURNS)
    square = windows**2
    base = np.maximum(square @ _EWMA, FLOOR)
    # Parkinson variance uses the daily high-low range, which measures one day better than one return can.
    parkinson = np.log(prices[1:, 0] / prices[1:, 1]) ** 2 / (4 * math.log(2))
    spans = sliding_window_view(parkinson, RETURNS)

    def ratio(daily: Array) -> Array:
        return np.log(np.maximum(daily.mean(axis=1), FLOOR) / base) / 2

    downside = np.minimum(windows[:, -5:], 0).sum(axis=1) / np.sqrt(5 * base)
    columns = (
        ratio(square[:, -5:]),
        ratio(square[:, -22:]),
        ratio(square),
        ratio(spans[:, -5:]),
        ratio(spans[:, -22:]),
        downside,
    )
    return np.column_stack(columns), base


def realized_variance(prices: Array) -> Array:
    """Mean squared return over the next five sessions, aligned with `feature_rows`. The last five are NaN."""
    square = squared_returns(prices)
    future = sliding_window_view(square, HORIZON).mean(axis=1)[RETURNS:]
    return np.concatenate([future, np.full(HORIZON, np.nan)])


def trailing_five_variance(prices: Array) -> Array:
    """Persistence baseline: the same formula over the last five sessions."""
    return sliding_window_view(squared_returns(prices), RETURNS)[:, -HORIZON:].mean(axis=1)
