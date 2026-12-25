"""Signal engines. They propose; the backtester applies policy and fills."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict

from qfin_agent.agents.technical import TechnicalAnalyst
from qfin_agent.models.schemas import OHLCVBar, Recommendation, TechnicalAnalysisInput
from qfin_agent.policy import PortfolioSnapshot, ProposedTarget, target_for


class SignalDecision(BaseModel):
    """One recommendation and the explicit target it implies."""

    model_config = ConfigDict(frozen=True)

    recommendation: Recommendation
    proposal: ProposedTarget


class SignalEngine(Protocol):
    name: str

    def decide(self, ticker: str, window: Sequence[OHLCVBar], portfolio: PortfolioSnapshot) -> SignalDecision:
        """Decide after the last bar in `window` closes, for execution at the next open."""
        ...


def _decision(
    ticker: str, recommendation: Recommendation, weight: float, portfolio: PortfolioSnapshot
) -> SignalDecision:
    # A standing BUY does not rebalance drift every day; the position is already on.
    held = portfolio.weight_of(ticker) > 0
    effective = Recommendation.HOLD if recommendation == Recommendation.BUY and held else recommendation
    return SignalDecision(
        recommendation=recommendation,
        proposal=target_for(ticker, effective, buy_weight=weight, source="heuristic"),
    )


class PriceOnlyEngine:
    """Trend and momentum rules on prices. Uses no filings, news or language model."""

    name = "price_only_heuristic"

    def __init__(self, buy_weight: float):
        self.buy_weight = buy_weight
        self._technical = TechnicalAnalyst()

    def decide(self, ticker: str, window: Sequence[OHLCVBar], portfolio: PortfolioSnapshot) -> SignalDecision:
        signal = self._technical.analyze(TechnicalAnalysisInput(ticker=ticker, ohlcv=list(window)))
        return _decision(ticker, signal.recommendation, self.buy_weight, portfolio)


class BuyAndHoldEngine:
    """Buys the target weight once and lets it drift."""

    name = "buy_and_hold"

    def __init__(self, buy_weight: float):
        self.buy_weight = buy_weight

    def decide(self, ticker: str, window: Sequence[OHLCVBar], portfolio: PortfolioSnapshot) -> SignalDecision:
        return _decision(ticker, Recommendation.BUY, self.buy_weight, portfolio)


class CashEngine:
    """Never invests. Cash is assumed to earn nothing."""

    name = "cash"

    def decide(self, ticker: str, window: Sequence[OHLCVBar], portfolio: PortfolioSnapshot) -> SignalDecision:
        return _decision(ticker, Recommendation.HOLD, 0.0, portfolio)
