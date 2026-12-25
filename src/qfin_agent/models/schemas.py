"""Contracts for market data, indicators and the live research workflow."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class Recommendation(StrEnum):
    """A research signal, never an instruction to trade.

    BUY proposes a long weight, SELL proposes an exit to cash, HOLD and ABSTAIN propose nothing.
    ABSTAIN means the evidence was insufficient; HOLD means it was read and argues for no change.
    """

    BUY = "buy"
    SELL = "sell"
    HOLD = "hold"
    ABSTAIN = "abstain"


class TrendDirection(StrEnum):
    BULLISH = "bullish"
    BEARISH = "bearish"
    SIDEWAYS = "sideways"


class Momentum(StrEnum):
    POSITIVE = "positive"
    NEGATIVE = "negative"
    NEUTRAL = "neutral"


class VolatilityRegime(StrEnum):
    """Bucketed ATR-to-price ratio."""

    LOW = "low"
    NORMAL = "normal"
    HIGH = "high"


class OHLCVBar(BaseModel):
    """One daily session. `dividend` is cash per share on its ex-date."""

    model_config = ConfigDict(frozen=True)

    timestamp: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float
    dividend: float = 0.0
    split_ratio: float = 1.0


class MarketDataRequest(BaseModel):
    """Only daily bars are supported: fills and annualization assume one session per bar."""

    ticker: str = Field(min_length=1, max_length=15)
    period: str = Field(default="6mo", max_length=8)
    interval: Literal["1d"] = "1d"


class TechnicalAnalysisInput(BaseModel):
    ticker: str
    ohlcv: list[OHLCVBar]


class TechnicalIndicators(BaseModel):
    sma_fast: float
    sma_slow: float
    ema_fast: float
    ema_slow: float
    rsi_14: float
    macd: float
    macd_signal: float
    bb_upper: float
    bb_lower: float
    atr_14: float


class TechnicalAnalysisOutput(BaseModel):
    ticker: str
    recommendation: Recommendation
    trend: TrendDirection
    momentum: Momentum
    volatility_regime: VolatilityRegime
    indicators: TechnicalIndicators
    rationale: list[str] = Field(default_factory=list)


class Claim(BaseModel):
    """One statement tied to an exact quotation."""

    model_config = ConfigDict(extra="forbid")

    text: str = Field(min_length=1, max_length=600)
    passage_id: str = Field(max_length=200)
    quote: str = Field(min_length=1, max_length=1200)


class EvidenceSnippet(BaseModel):
    passage_id: str
    source: str
    title: str
    snippet: str
    published_at: datetime | None = None


class FundamentalStatus(StrEnum):
    """Why an evidence-based stance is or is not available."""

    OK = "ok"
    NO_EVIDENCE = "no_evidence"
    NO_MODEL = "no_model"
    PROVIDER_ERROR = "provider_error"
    INVALID_OUTPUT = "invalid_output"
    UNSUPPORTED = "unsupported"


class FundamentalAnalysisOutput(BaseModel):
    ticker: str
    status: FundamentalStatus
    recommendation: Recommendation
    claims: list[Claim] = Field(default_factory=list)
    rejected_claims: int = 0
    evidence: list[EvidenceSnippet] = Field(default_factory=list)
    detail: str
