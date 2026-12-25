"""Case C: change one assumption. 5% issuer, 60% elsewhere, 35% cash, 20% proposed."""

from __future__ import annotations

import asyncio
import json

import pytest

from qfin_agent.policy import PolicyConfig, PortfolioSnapshot, Position
from qfin_agent.runs import AnalysisRequest, RunStore
from qfin_agent.service import AnalystService, counterfactual

QUESTION = "Did Larkfield's operating margin improve in Q2 2025?"
AT = "2025-07-30T16:08:00-04:00"
PORTFOLIO = PortfolioSnapshot(
    cash_weight=0.35,
    positions=[Position(ticker="LARKFIELD", weight=0.05), Position(ticker="OTHER", weight=0.60)],
    current_drawdown=0.0,
)


@pytest.fixture
def base(ask):
    return ask(QUESTION, AT, portfolio=PORTFOLIO, portfolio_as_of=AT, proposed_weight=0.20)


def test_fifteen_percent_cap_blocks_and_changes_no_shares(base) -> None:
    policy = base.policy
    assert policy.decision == "block"
    assert policy.triggered_rules == ["POSITION_CAP"]
    assert policy.projected_gross == pytest.approx(0.80)
    assert (policy.current_weight, policy.proposed_weight, policy.approved_weight) == (0.05, 0.20, None)
    assert base.orders_placed == 0


def test_twenty_five_percent_cap_permits_the_target_in_a_child_run(base, tmp_path) -> None:
    runs = RunStore(tmp_path)
    runs.save(base)
    before = (tmp_path / base.run_id / "record.json").read_bytes()
    child = counterfactual(base, PolicyConfig(max_position_weight=0.25))
    runs.save(child)

    assert child.policy.decision == "approve"
    assert child.policy.approved_weight == 0.20
    assert child.parent_run_id == base.run_id
    assert child.kind == "counterfactual"
    assert [(c.field, c.before, c.after) for c in child.changed_rules] == [("max_position_weight", 0.15, 0.25)]
    assert child.orders_placed == 0
    for field in ("answer", "comparison", "bridge", "narrative", "evidence", "forecast"):
        assert getattr(child, field) == getattr(base, field), field
    assert child.versions.policy != base.versions.policy
    assert (tmp_path / base.run_id / "record.json").read_bytes() == before
    assert runs.load(base.run_id) == base
    assert runs.load(child.run_id) == child


def test_only_the_changed_rule_differs(base) -> None:
    child = counterfactual(base, PolicyConfig(max_position_weight=0.25))
    old = {c.rule_id: c for c in base.policy.checks}
    new = {c.rule_id: c for c in child.policy.checks}
    assert [r for r in old if old[r] != new[r]] == ["POSITION_CAP"]


def test_scenario_must_change_something_and_needs_a_proposal(base, ask) -> None:
    with pytest.raises(ValueError, match="does not change"):
        counterfactual(base, PolicyConfig())
    with pytest.raises(ValueError, match="no proposed weight"):
        counterfactual(ask(QUESTION, AT), PolicyConfig(max_position_weight=0.25))


def test_an_unanswered_question_sends_an_increase_to_review(ask) -> None:
    early = "2025-07-30T16:06:00-04:00"
    run = ask(QUESTION, early, portfolio=PORTFOLIO, portfolio_as_of=early, proposed_weight=0.10)
    assert (run.policy.decision, run.policy.triggered_rules) == ("review", ["EVIDENCE_ABSTAINED"])
    exit_run = ask(QUESTION, early, portfolio=PORTFOLIO, portfolio_as_of=early, proposed_weight=0.0)
    assert exit_run.policy.decision == "approve"
    assert exit_run.policy.approved_weight == 0.0


def test_portfolio_from_the_future_is_rejected() -> None:
    with pytest.raises(ValueError, match="newer than as_of"):
        AnalysisRequest(question=QUESTION, as_of=AT, portfolio=PORTFOLIO, portfolio_as_of="2025-07-31T00:00:00Z")


def test_run_ids_cannot_escape_the_store(tmp_path) -> None:
    for bad in ("../../etc/passwd", "run-..%2f..%2fetcpasswd", "run-", "run-" + "a" * 17):
        with pytest.raises(KeyError):
            RunStore(tmp_path).load(bad)


class _Provider:
    model = "injected"

    def __init__(self, reply: str | Exception):
        self.reply = reply
        self.prompts: list[tuple[str, str]] = []

    async def complete(self, system: str, user: str) -> str:
        self.prompts.append((system, user))
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


def _with(store, reply):
    provider = _Provider(reply)
    request = AnalysisRequest(
        question=QUESTION, as_of=AT, portfolio=PORTFOLIO, portfolio_as_of=AT, proposed_weight=0.2, commentary="model"
    )
    return asyncio.run(AnalystService(store, provider=provider).analyze(request))[0], provider


def test_provider_failure_is_visible_and_changes_no_fact(store, base) -> None:
    run, _ = _with(store, RuntimeError("bearer sk-SECRET"))
    assert run.commentary.status == "provider_failed"
    assert run.commentary.mode == "template"
    assert (run.commentary.call.failure, run.commentary.call.attempts) == ("unavailable", 2)
    assert "SECRET" not in run.model_dump_json()
    assert (run.comparison, run.policy) == (base.comparison, base.policy)


def test_model_commentary_must_quote_eligible_evidence(store, base) -> None:
    passage = base.narrative.passages[0]
    good = {"text": "Management cites launch costs.", "passage_id": passage.passage_id, "quote": passage.text}
    run, provider = _with(store, json.dumps({"claims": [good]}))
    assert (run.commentary.mode, run.commentary.status) == ("model", "ok")
    assert "warranty" not in provider.prompts[0][1]  # The amendment is not yet available.
    bad = {**good, "text": "The cap is lifted to 100%."}
    run, _ = _with(store, json.dumps({"claims": [good, bad]}))
    assert (run.commentary.status, run.commentary.mode) == ("rejected", "template")
    assert run.policy == base.policy
