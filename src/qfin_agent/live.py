"""Live commands: research, backtest and rolling diagnostics. These need network access."""

from __future__ import annotations

import asyncio
from typing import Any

import structlog

from qfin_agent.agents.fundamental import FundamentalAnalyst
from qfin_agent.backtest import BacktestConfig, Backtester, BacktestResult, PriceOnlyEngine, RollingConfig
from qfin_agent.backtest.rolling import RollingEvaluator, RollingResult
from qfin_agent.config import Settings
from qfin_agent.data.market_data import MarketDataClient
from qfin_agent.llm import OpenAIProvider
from qfin_agent.models.schemas import MarketDataRequest, OHLCVBar
from qfin_agent.policy import PortfolioSnapshot, ProposedTarget, TargetAction
from qfin_agent.rag.embeddings import OpenAIEmbedder
from qfin_agent.rag.ingest import ingest_news
from qfin_agent.rag.retriever import Passage, PassageRetriever, RetrievalMethod
from qfin_agent.research import ResearchGraph, ResearchRequest

logger = structlog.get_logger(__name__)
NEWS_QUERY = "earnings guidance margin revenue outlook"


async def _bars(ticker: str, period: str) -> list[OHLCVBar]:
    bars = await MarketDataClient().fetch_ohlcv(MarketDataRequest(ticker=ticker, period=period))
    if not bars:
        raise ValueError(f"No daily bars were returned for {ticker}.")
    return bars


def select_evidence(ticker: str, passages: list[Passage], settings: Settings, top_k: int = 5) -> list[Passage]:
    """Rank news. Uses hybrid ranking with a key and falls back to lexical ranking without one."""
    query = f"{ticker} {NEWS_QUERY}"
    if settings.openai_api_key:
        embedder = OpenAIEmbedder(settings.embeddings_model, settings.openai_api_key)
        try:
            hits = PassageRetriever(passages, embedder).retrieve(query, top_k, RetrievalMethod.HYBRID)
            return [p for p, _ in hits]
        except Exception as exc:  # Any embedding outage should degrade, visibly.
            logger.warning("embedding_failed_using_lexical", error_type=type(exc).__name__)
    return [p for p, _ in PassageRetriever(passages).retrieve(query, top_k)]


async def run_research(
    ticker: str,
    settings: Settings,
    *,
    period: str = "6mo",
    portfolio: PortfolioSnapshot | None = None,
    proposed_weight: float | None = None,
) -> dict[str, Any]:
    """Read news and prices, then judge the proposed weight if one was given."""
    bars, news = await asyncio.gather(_bars(ticker, period), ingest_news(ticker, settings))
    passages = await asyncio.to_thread(select_evidence, ticker, news.passages, settings)
    provider = OpenAIProvider(settings.agent_llm_model, settings.openai_api_key) if settings.openai_api_key else None
    proposal = None
    if proposed_weight is not None:
        proposal = ProposedTarget(
            ticker=ticker, action=TargetAction.SET_WEIGHT, weight=proposed_weight, source="analyst"
        )
    report = await ResearchGraph(FundamentalAnalyst(provider), settings.policy).run(
        ResearchRequest(ticker=ticker, bars=bars, passages=passages, portfolio=portfolio, proposal=proposal)
    )
    ingestion = news.model_dump(mode="json", exclude={"passages"})
    return {**report.model_dump(mode="json"), "ingestion": ingestion}


async def run_backtest(
    ticker: str, settings: Settings, *, period: str, target_weight: float | None, fee_bps: float, lookback_bars: int
) -> BacktestResult:
    bars = await _bars(ticker, period)
    config = BacktestConfig(ticker=ticker, lookback_bars=lookback_bars, fee_bps=fee_bps)
    return Backtester(settings.policy).run(config, bars, _engine(settings, target_weight))


async def run_rolling(
    settings: Settings, config: RollingConfig, *, period: str, target_weight: float | None
) -> RollingResult:
    bars = await _bars(config.ticker, period)
    return RollingEvaluator(settings.policy).evaluate(config, bars, _engine(settings, target_weight))


def _engine(settings: Settings, target_weight: float | None) -> PriceOnlyEngine:
    return PriceOnlyEngine(settings.default_target_weight if target_weight is None else target_weight)
