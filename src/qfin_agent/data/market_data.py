"""Live daily prices from yfinance."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

import pandas as pd
import structlog

from qfin_agent.data.sessions import session_close, validate_daily_bars
from qfin_agent.models.schemas import MarketDataRequest, OHLCVBar

logger = structlog.get_logger(__name__)


class MarketDataClient:
    """Fetch split-adjusted prices with cash dividends reported separately."""

    async def fetch_ohlcv(self, request: MarketDataRequest, *, now: datetime | None = None) -> list[OHLCVBar]:
        """Return validated, completed sessions, oldest first."""
        frame = await asyncio.to_thread(self._download, request)
        return bars_from_frame(frame, now or datetime.now(UTC))

    @staticmethod
    def _download(request: MarketDataRequest) -> pd.DataFrame:
        import yfinance as yf

        return yf.Ticker(request.ticker).history(
            period=request.period, interval=request.interval, auto_adjust=False, actions=True, timeout=15
        )


def bars_from_frame(frame: pd.DataFrame, now: datetime) -> list[OHLCVBar]:
    """Convert a vendor frame. Today's unfinished session is dropped; any other bad row raises."""
    bars = [
        OHLCVBar(
            timestamp=pd.Timestamp(str(stamp)).to_pydatetime(),
            open=row["Open"],
            high=row["High"],
            low=row["Low"],
            close=row["Close"],
            volume=row["Volume"],
            dividend=row.get("Dividends", 0.0),
            split_ratio=row.get("Stock Splits", 0.0) or 1.0,
        )
        for stamp, row in frame.iterrows()
    ]
    if bars and session_close(bars[-1]) > now:
        logger.info("dropped_incomplete_session", session=str(bars[-1].timestamp.date()))
        bars.pop()
    validate_daily_bars(bars, as_of=now)
    return bars
