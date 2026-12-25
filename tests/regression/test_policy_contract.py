"""Policy defects from the review of be8cee0. IDs match docs/DEFECTS.md."""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from helpers import portfolio
from qfin_agent.models.schemas import Recommendation
from qfin_agent.policy import (
    PolicyConfig,
    PolicyDecision,
    PortfolioSnapshot,
    Position,
    ProposedTarget,
    TargetAction,
    evaluate_policy,
    target_for,
)

POLICY = PolicyConfig(max_position_weight=0.15, max_gross_exposure=1.0, max_drawdown_pct=0.20)


def propose(weight: float) -> ProposedTarget:
    return ProposedTarget(ticker="X", action=TargetAction.SET_WEIGHT, weight=weight, source="analyst")


EXIT = ProposedTarget(ticker="X", action=TargetAction.EXIT, source="analyst")


@pytest.mark.parametrize(
    ("weight", "decision"),
    [(0.15, "approve"), (0.15 + 1e-6, "block"), (0.10, "approve"), (1.0, "block")],
)
def test_d06_position_cap_boundary_is_exact(weight: float, decision: str) -> None:
    result = evaluate_policy(propose(weight), portfolio(), POLICY)
    assert result.decision == decision
    assert result.approved_weight == (weight if decision == "approve" else None)


def test_d06_replacing_a_holding_subtracts_its_old_weight() -> None:
    policy = POLICY.model_copy(update={"max_gross_exposure": 0.75})
    # 5% issuer + 60% other. Moving the issuer to 15% projects 75%, not 80%.
    result = evaluate_policy(propose(0.15), portfolio(), policy)
    assert result.projected_gross == pytest.approx(0.75)
    assert result.decision == PolicyDecision.APPROVE
    over = evaluate_policy(propose(0.15), portfolio(other=0.601), policy)
    assert over.decision == PolicyDecision.BLOCK
    assert over.triggered_rules == ["GROSS_CAP"]


def test_d04_rejection_preserves_the_holding() -> None:
    result = evaluate_policy(propose(0.20), portfolio(), POLICY)
    assert result.decision == PolicyDecision.BLOCK
    assert result.triggered_rules == ["POSITION_CAP"]
    assert (result.proposed_weight, result.current_weight, result.approved_weight) == (0.20, 0.05, None)
    assert not result.authorizes_trade


@pytest.mark.parametrize("target", [propose(0.18), EXIT])
def test_reductions_are_allowed_during_every_breach(target: ProposedTarget) -> None:
    breached = portfolio(issuer=0.25, other=0.70, drawdown=0.35)
    result = evaluate_policy(target, breached, POLICY)
    assert result.decision == PolicyDecision.APPROVE
    assert result.approved_weight == target.target_weight


def test_passive_drift_is_reported_but_never_traded() -> None:
    drifted = portfolio(issuer=0.17, other=0.60)
    hold = target_for("X", Recommendation.HOLD, buy_weight=0.05, source="heuristic")
    result = evaluate_policy(hold, drifted, POLICY)
    assert result.decision == PolicyDecision.NO_TRADE
    assert result.approved_weight is None
    assert [c.rule_id for c in result.checks if c.status == "info"] == ["POSITION_CAP"]


def test_repeated_target_is_no_trade() -> None:
    result = evaluate_policy(propose(0.05), portfolio(), POLICY)
    assert result.decision == PolicyDecision.NO_TRADE


def test_d08_recovered_drawdown_does_not_block() -> None:
    recovered = portfolio(drawdown=0.0, max_drawdown=0.40)
    assert evaluate_policy(propose(0.10), recovered, POLICY).decision == PolicyDecision.APPROVE
    under_water = portfolio(drawdown=0.21, max_drawdown=0.40)
    result = evaluate_policy(propose(0.10), under_water, POLICY)
    assert result.decision == PolicyDecision.BLOCK
    assert result.triggered_rules == ["DRAWDOWN_LIMIT"]


def test_d07_d11_missing_inputs_require_review_and_authorize_nothing() -> None:
    no_portfolio = evaluate_policy(propose(0.10), None, POLICY)
    assert (no_portfolio.decision, no_portfolio.triggered_rules) == ("review", ["PORTFOLIO_MISSING"])
    no_drawdown = evaluate_policy(propose(0.10), portfolio(drawdown=None), POLICY)
    assert (no_drawdown.decision, no_drawdown.triggered_rules) == ("review", ["DRAWDOWN_UNKNOWN"])
    flagged = evaluate_policy(propose(0.10), portfolio(), POLICY, review_flags=("EVIDENCE_ABSTAINED",))
    assert (flagged.decision, flagged.triggered_rules) == ("review", ["EVIDENCE_ABSTAINED"])
    for result in (no_portfolio, no_drawdown, flagged):
        assert result.approved_weight is None
        assert not result.authorizes_trade


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -0.01, 1.01])
def test_d16_invalid_targets_are_rejected_at_both_layers(bad: float) -> None:
    with pytest.raises(ValidationError):
        propose(bad)
    smuggled = ProposedTarget.model_construct(ticker="X", action=TargetAction.SET_WEIGHT, weight=bad, source="analyst")
    result = evaluate_policy(smuggled, portfolio(), POLICY)
    assert (result.decision, result.triggered_rules) == ("block", ["INPUT_INVALID"])
    assert result.approved_weight is None


def test_d16_limits_cannot_be_disabled_by_bad_values() -> None:
    for update in ({"max_position_weight": -3}, {"max_gross_exposure": float("nan")}, {"max_drawdown_pct": 2}):
        with pytest.raises(ValidationError):
            PolicyConfig(**update)


def test_portfolio_must_balance_and_hold_each_ticker_once() -> None:
    with pytest.raises(ValidationError, match="must equal 1"):
        PortfolioSnapshot(cash_weight=0.35, positions=[])
    with pytest.raises(ValidationError, match="once"):
        PortfolioSnapshot(
            cash_weight=0.8, positions=[Position(ticker="X", weight=0.1), Position(ticker="X", weight=0.1)]
        )


def test_recommendation_semantics() -> None:
    def action(rec: Recommendation) -> tuple[str, float | None]:
        target = target_for("X", rec, buy_weight=0.05, source="heuristic")
        return target.action.value, target.target_weight

    assert action(Recommendation.BUY) == ("set_weight", 0.05)
    assert action(Recommendation.SELL) == ("exit", 0.0)
    assert action(Recommendation.HOLD) == ("no_trade", None)
    assert action(Recommendation.ABSTAIN) == ("no_trade", None)


def test_policy_version_changes_with_the_rules() -> None:
    assert POLICY.version == PolicyConfig(max_position_weight=0.15).version
    assert POLICY.version != PolicyConfig(max_position_weight=0.25).version
    result = evaluate_policy(propose(0.10), portfolio(), POLICY)
    assert result.policy_version == POLICY.version
    assert result.inputs["gross_before"] == pytest.approx(0.65)
