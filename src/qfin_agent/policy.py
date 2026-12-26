"""Deterministic exposure policy: the only code that can authorize a change in weight.

A research opinion proposes nothing by itself. A `ProposedTarget` is explicit, `evaluate_policy`
judges it, and a fill may happen only when `PolicyResult.authorizes_trade` is true. No language
model output reaches this module.
"""

from __future__ import annotations

import hashlib
import math
from enum import StrEnum
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from qfin_agent.models.schemas import Recommendation

POLICY_LOGIC_VERSION = 1
WEIGHT_TOLERANCE = 1e-9


class _Strict(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid", allow_inf_nan=False)


class PolicyConfig(_Strict):
    """Long-only, unlevered limits. Weights are fractions of equity."""

    max_position_weight: float = Field(default=0.15, gt=0, le=1)
    max_gross_exposure: float = Field(default=1.0, gt=0, le=1)
    max_drawdown_pct: float = Field(default=0.20, gt=0, le=1)

    @property
    def version(self) -> str:
        """Identify the rule logic and every limit, so two runs are comparable at a glance."""
        digest = hashlib.sha256(self.model_dump_json().encode()).hexdigest()[:8]
        return f"policy-{POLICY_LOGIC_VERSION}-{digest}"


class Position(_Strict):
    ticker: str = Field(min_length=1)
    weight: float = Field(ge=0, le=1)


class PortfolioSnapshot(_Strict):
    """Weights at one instant. Gross exposure is derived so it cannot disagree with the positions."""

    cash_weight: float = Field(ge=0, le=1)
    positions: list[Position] = Field(default_factory=list, max_length=500)
    current_drawdown: float | None = Field(default=None, ge=0, le=1)
    max_drawdown: float | None = Field(default=None, ge=0, le=1)

    @model_validator(mode="after")
    def _balances(self) -> PortfolioSnapshot:
        tickers = [p.ticker for p in self.positions]
        if len(tickers) != len(set(tickers)):
            raise ValueError("each ticker may appear only once")
        total = self.cash_weight + self.gross
        if abs(total - 1) > 1e-6:
            raise ValueError(f"cash plus positions must equal 1, got {total:.6f}")
        return self

    @property
    def gross(self) -> float:
        return math.fsum(p.weight for p in self.positions)

    def weight_of(self, ticker: str) -> float:
        return next((p.weight for p in self.positions if p.ticker == ticker), 0.0)


class TargetAction(StrEnum):
    SET_WEIGHT = "set_weight"
    EXIT = "exit"
    NO_TRADE = "no_trade"


class ProposedTarget(_Strict):
    """An explicit request about one issuer's total weight after the trade."""

    ticker: str = Field(min_length=1)
    action: TargetAction
    weight: float | None = Field(default=None, ge=0, le=1)
    source: Literal["analyst", "heuristic"]

    @model_validator(mode="after")
    def _weight_matches_action(self) -> ProposedTarget:
        if (self.action == TargetAction.SET_WEIGHT) != (self.weight is not None):
            raise ValueError("weight is required for set_weight and forbidden otherwise")
        return self

    @property
    def target_weight(self) -> float | None:
        return 0.0 if self.action == TargetAction.EXIT else self.weight


def target_for(
    ticker: str, recommendation: Recommendation, *, buy_weight: float, source: Literal["analyst", "heuristic"]
) -> ProposedTarget:
    """Map a recommendation to a target. HOLD and ABSTAIN mean no trade; SELL means exit to cash."""
    if recommendation == Recommendation.BUY:
        return ProposedTarget(ticker=ticker, action=TargetAction.SET_WEIGHT, weight=buy_weight, source=source)
    action = TargetAction.EXIT if recommendation == Recommendation.SELL else TargetAction.NO_TRADE
    return ProposedTarget(ticker=ticker, action=action, source=source)


class PolicyDecision(StrEnum):
    APPROVE = "approve"
    BLOCK = "block"
    REVIEW = "review"
    NO_TRADE = "no_trade"


class RuleCheck(_Strict):
    rule_id: str
    status: Literal["pass", "fail", "review", "info"]
    observed: float | None = None
    limit: float | None = None
    message: str


class PolicyResult(_Strict):
    ticker: str
    decision: PolicyDecision
    proposed_weight: float | None
    current_weight: float | None
    approved_weight: float | None
    projected_gross: float | None
    checks: list[RuleCheck]
    triggered_rules: list[str]
    inputs: dict[str, float | None]
    policy: PolicyConfig
    policy_version: str

    @property
    def authorizes_trade(self) -> bool:
        return self.decision == PolicyDecision.APPROVE and self.approved_weight is not None


def _limit(rule_id: str, label: str, observed: float, limit: float) -> RuleCheck:
    ok = observed <= limit + WEIGHT_TOLERANCE
    verb = "is within" if ok else "exceeds"
    return RuleCheck(
        rule_id=rule_id,
        status="pass" if ok else "fail",
        observed=observed,
        limit=limit,
        message=f"{label} {observed:.2%} {verb} the {limit:.2%} limit.",
    )


def evaluate_policy(
    proposal: ProposedTarget,
    portfolio: PortfolioSnapshot | None,
    policy: PolicyConfig,
    review_flags: tuple[str, ...] = (),
) -> PolicyResult:
    """Judge one proposed target. Pure: same inputs, same result.

    Increases must pass every limit. Reductions are always allowed, including during a breach.
    Targets are never resized: an oversized request is blocked so the analyst sees the conflict.
    """
    ticker = proposal.ticker
    target = proposal.target_weight
    current = portfolio.weight_of(ticker) if portfolio else None
    gross = portfolio.gross if portfolio else None
    drawdown = portfolio.current_drawdown if portfolio else None
    projected = gross - current + target if None not in (gross, current, target) else None  # type: ignore[operator]

    def result(decision: PolicyDecision, checks: list[RuleCheck], approved: float | None = None) -> PolicyResult:
        finite_target = target if target is not None and math.isfinite(target) else None
        finite_projected = projected if projected is not None and math.isfinite(projected) else None
        return PolicyResult(
            ticker=ticker,
            decision=decision,
            proposed_weight=finite_target,
            current_weight=current,
            approved_weight=approved,
            projected_gross=finite_projected,
            checks=checks,
            triggered_rules=[c.rule_id for c in checks if c.status in ("fail", "review")],
            inputs={
                "current_weight": current,
                "gross_before": gross,
                "cash_weight": portfolio.cash_weight if portfolio else None,
                "current_drawdown": drawdown,
                "max_drawdown": portfolio.max_drawdown if portfolio else None,
            },
            policy=policy,
            policy_version=policy.version,
        )

    if proposal.action == TargetAction.NO_TRADE:
        info = []
        if current is not None and current > policy.max_position_weight + WEIGHT_TOLERANCE:
            info.append(
                RuleCheck(
                    rule_id="POSITION_CAP",
                    status="info",
                    observed=current,
                    limit=policy.max_position_weight,
                    message="Existing weight is above the cap. Drift alone never triggers a trade.",
                )
            )
        return result(PolicyDecision.NO_TRADE, info)

    if target is None or not math.isfinite(target) or not 0 <= target <= 1:
        bad = RuleCheck(rule_id="INPUT_INVALID", status="fail", message="Target weight must be a number from 0 to 1.")
        return result(PolicyDecision.BLOCK, [bad])

    if portfolio is None or current is None or gross is None or projected is None:
        missing = RuleCheck(rule_id="PORTFOLIO_MISSING", status="review", message="No portfolio was supplied.")
        return result(PolicyDecision.REVIEW, [missing])

    if abs(target - current) <= WEIGHT_TOLERANCE:
        return result(PolicyDecision.NO_TRADE, [])

    if target < current:
        note = RuleCheck(
            rule_id="REDUCTION", status="pass", observed=target, limit=current, message="Reductions are always allowed."
        )
        return result(PolicyDecision.APPROVE, [note], approved=target)

    checks = [
        _limit("POSITION_CAP", "Proposed position", target, policy.max_position_weight),
        _limit("GROSS_CAP", "Projected gross exposure", projected, policy.max_gross_exposure),
    ]
    if drawdown is None:
        checks.append(
            RuleCheck(rule_id="DRAWDOWN_UNKNOWN", status="review", message="Current drawdown was not supplied.")
        )
    else:
        checks.append(_limit("DRAWDOWN_LIMIT", "Current drawdown", drawdown, policy.max_drawdown_pct))
    checks.extend(
        RuleCheck(rule_id=flag, status="review", message="Raised upstream; a person must review this increase.")
        for flag in review_flags
    )
    statuses = {c.status for c in checks}
    if "fail" in statuses:
        return result(PolicyDecision.BLOCK, checks)
    if "review" in statuses:
        return result(PolicyDecision.REVIEW, checks)
    return result(PolicyDecision.APPROVE, checks, approved=target)
