"""Forecast output shared by the service, the API and the view."""

from __future__ import annotations

from datetime import date, datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class ExposureIllustration(BaseModel):
    """One stock plus cash with zero cash volatility: portfolio volatility is weight times stock volatility."""

    model_config = ConfigDict(frozen=True)

    stock_weight: float
    annualized_volatility_pct: float


class VolatilityEstimate(BaseModel):
    """Next-five-session realized volatility in annualized percent, or the reason there is none."""

    model_config = ConfigDict(frozen=True)

    status: Literal["available", "unavailable"]
    reason: str
    annualized_volatility_pct: float | None = None
    horizon_sessions: int = 5
    last_session: date | None = None
    price_sha256: str | None = None
    model_version: str | None = None
    model_available_at: datetime | None = None
    illustration: list[ExposureIllustration] = Field(default_factory=list)
    caveat: str = ""
