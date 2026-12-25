"""Daily-session validation shared by simulation, indicators and forecasting."""

from __future__ import annotations

import math
from collections.abc import Sequence
from datetime import datetime, time, timedelta
from typing import Literal
from zoneinfo import ZoneInfo

from qfin_agent.models.schemas import OHLCVBar

NEW_YORK = ZoneInfo("America/New_York")
SESSION_CLOSE = time(16, 0)
MAX_GAP = timedelta(days=7)  # The longest closure since 1999 was 10-17 September 2001.

PriceBasis = Literal["split_adjusted", "raw"]


class SessionDataError(ValueError):
    """Daily bars are unusable. The message names the first offending session."""


def session_close(bar: OHLCVBar) -> datetime:
    """Return the regular New York close for a bar's session date."""
    return datetime.combine(bar.timestamp.date(), SESSION_CLOSE, tzinfo=NEW_YORK)


def validate_daily_bars(
    bars: Sequence[OHLCVBar], *, as_of: datetime | None = None, price_basis: PriceBasis = "split_adjusted"
) -> None:
    """Reject anything that would make a daily return, fill or annualization wrong.

    A single missing weekday is not detectable without an exchange calendar, so only gaps longer
    than seven days are rejected. Early closes are treated as complete at 16:00.
    """
    previous = None
    for bar in bars:
        day = bar.timestamp.date()
        prices = (bar.open, bar.high, bar.low, bar.close)
        if not all(math.isfinite(v) for v in (*prices, bar.volume, bar.dividend, bar.split_ratio)):
            raise SessionDataError(f"non-finite value on {day}")
        if min(prices) <= 0:
            raise SessionDataError(f"prices must be positive on {day}")
        if bar.volume < 0 or bar.dividend < 0:
            raise SessionDataError(f"volume and dividend cannot be negative on {day}")
        slack = 1e-6 * bar.close  # Vendors round each field independently.
        if bar.high < max(bar.open, bar.close) - slack or bar.low > min(bar.open, bar.close) + slack:
            raise SessionDataError(f"high/low do not contain open/close on {day}")
        if day.weekday() >= 5:
            raise SessionDataError(f"weekend bar on {day}: only exchange-traded daily sessions are supported")
        if bar.split_ratio != 1 and price_basis == "raw":
            raise SessionDataError(f"unadjusted split on {day}: supply split-adjusted prices")
        if previous is not None:
            if day == previous:
                raise SessionDataError(f"duplicate session {day}")
            if day < previous:
                raise SessionDataError(f"sessions must be chronological: {day} follows {previous}")
            if day - previous > MAX_GAP:
                raise SessionDataError(f"gap of {(day - previous).days} days before {day}")
        if as_of is not None and session_close(bar) > as_of:
            raise SessionDataError(f"incomplete session {day} at {as_of.isoformat()}")
        previous = day
