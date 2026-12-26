"""Live research workflow: two independent readings, one combination rule, then policy.

    news evidence -> fundamental --\\
                                    combine -> policy
    daily bars -----> technical ---/

The readings run in parallel and do not see each other. Policy is the last node and reads only
the analyst's explicit target and portfolio, so model text cannot influence it.
"""

from __future__ import annotations

from typing import TypedDict

from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from qfin_agent.agents.fundamental import FundamentalAnalyst
from qfin_agent.agents.technical import TechnicalAnalyst
from qfin_agent.models.schemas import (
    FundamentalAnalysisOutput,
    OHLCVBar,
    Recommendation,
    TechnicalAnalysisInput,
    TechnicalAnalysisOutput,
)
from qfin_agent.policy import (
    PolicyConfig,
    PolicyDecision,
    PolicyResult,
    PortfolioSnapshot,
    ProposedTarget,
    evaluate_policy,
)
from qfin_agent.rag.retriever import Passage


class ResearchRequest(BaseModel):
    ticker: str
    bars: list[OHLCVBar]
    passages: list[Passage] = Field(default_factory=list)
    portfolio: PortfolioSnapshot | None = None
    proposal: ProposedTarget | None = None


class ResearchReport(BaseModel):
    """`recommendation` is an opinion. Only `policy` speaks to exposure, and it places no order."""

    ticker: str
    recommendation: Recommendation
    rationale: str
    fundamental: FundamentalAnalysisOutput
    technical: TechnicalAnalysisOutput
    policy: PolicyResult | None


class _State(TypedDict, total=False):
    request: ResearchRequest
    fundamental: FundamentalAnalysisOutput
    technical: TechnicalAnalysisOutput
    recommendation: Recommendation
    policy: PolicyResult | None


def combine(fundamental: Recommendation, technical: Recommendation) -> Recommendation:
    """Agreeing directions stand, missing evidence abstains, and anything else holds."""
    if fundamental == Recommendation.ABSTAIN:
        return Recommendation.ABSTAIN
    return fundamental if fundamental == technical else Recommendation.HOLD


class ResearchGraph:
    def __init__(self, fundamental: FundamentalAnalyst, policy: PolicyConfig):
        self._fundamental_analyst = fundamental
        self._technical_analyst = TechnicalAnalyst()
        self._policy = policy
        graph = StateGraph(_State)
        graph.add_node("read_evidence", self._read_evidence)
        graph.add_node("read_prices", self._read_prices)
        graph.add_node("combine", self._combine)
        graph.add_node("apply_policy", self._apply_policy)
        graph.add_edge(START, "read_evidence")
        graph.add_edge(START, "read_prices")
        graph.add_edge(["read_evidence", "read_prices"], "combine")
        graph.add_edge("combine", "apply_policy")
        graph.add_edge("apply_policy", END)
        self._graph = graph.compile()

    async def run(self, request: ResearchRequest) -> ResearchReport:
        state = await self._graph.ainvoke({"request": request})
        fundamental, technical = state["fundamental"], state["technical"]
        return ResearchReport(
            ticker=request.ticker,
            recommendation=state["recommendation"],
            rationale=(
                f"Evidence reading: {fundamental.recommendation} ({fundamental.status}). "
                f"Price reading: {technical.recommendation}."
            ),
            fundamental=fundamental,
            technical=technical,
            policy=state["policy"],
        )

    async def _read_evidence(self, state: _State) -> _State:
        request = state["request"]
        return {"fundamental": await self._fundamental_analyst.analyze(request.ticker, request.passages)}

    async def _read_prices(self, state: _State) -> _State:
        request = state["request"]
        data = TechnicalAnalysisInput(ticker=request.ticker, ohlcv=request.bars)
        return {"technical": self._technical_analyst.analyze(data)}

    async def _combine(self, state: _State) -> _State:
        return {"recommendation": combine(state["fundamental"].recommendation, state["technical"].recommendation)}

    async def _apply_policy(self, state: _State) -> _State:
        request = state["request"]
        if request.proposal is None:
            return {"policy": None}
        # An opinion can require review, but cannot change a hard block or its recorded reasons.
        decision = evaluate_policy(request.proposal, request.portfolio, self._policy)
        if decision.decision != PolicyDecision.BLOCK and state["recommendation"] == Recommendation.ABSTAIN:
            decision = evaluate_policy(request.proposal, request.portfolio, self._policy, ("OPINION_ABSTAINED",))
        return {"policy": decision}
