"""Case A: one filing, two opposite answers. Expected values live only in tests."""

from __future__ import annotations

from decimal import Decimal as D

import pytest

from qfin_agent.evidence import EvidenceStore
from qfin_agent.evidence.bundle import build_document, bundled_issuers, parse_statement
from qfin_agent.evidence.models import Issuer
from qfin_agent.margins import MarginError, compare_margin
from qfin_agent.runs import AnalysisRequest
from qfin_agent.service import AnalystService

AS_OF = "2023-08-04T14:00:00Z"
QUARTER = "Did Apple's operating margin improve in the quarter?"


def close(value: D, expected: str) -> bool:
    return abs(value - D(expected)) <= D("0.01")


def test_quarter_improved_and_nine_months_declined(ask) -> None:
    quarter = ask(QUARTER, AS_OF)
    assert quarter.answer.status == "answered"
    assert quarter.answer.code == "improved"
    assert close(quarter.comparison.change_bps, "29.98")
    assert quarter.comparison.numerator_change_pct < 0  # Operating income fell.
    (competing,) = quarter.competing
    assert (competing.months, competing.direction) == (9, "declined")
    assert close(competing.change_bps, "-135.48")

    nine = ask("Did Apple's operating margin improve over the nine months?", AS_OF)
    assert nine.answer.code == "declined"
    assert close(nine.comparison.change_bps, "-135.48")
    assert nine.comparison == competing
    assert ask("Did AAPL operating margin improve year to date?", AS_OF).comparison == competing


def test_all_four_source_cells_are_shown(ask) -> None:
    cells = {o.role: (o.value, o.months, str(o.period_end)) for o in ask(QUARTER, AS_OF).comparison.operands}
    assert cells == {
        "current_numerator": (D(22998), 3, "2023-07-01"),
        "current_net_sales": (D(81797), 3, "2023-07-01"),
        "prior_numerator": (D(23076), 3, "2022-06-25"),
        "prior_net_sales": (D(82959), 3, "2022-06-25"),
    }


def test_bridge_reconciles(ask) -> None:
    bridge = ask(QUARTER, AS_OF).bridge
    gross, costs = (step.contribution_bps for step in bridge.steps)
    assert round(gross) == 126
    assert round(costs) == -96
    assert abs(bridge.residual_bps) < D("1e-20")
    assert gross + costs + bridge.residual_bps == bridge.total_bps


def test_product_commentary_is_not_a_consolidated_cause(ask) -> None:
    run = ask("Why did Apple's operating margin change in the quarter?", AS_OF)
    assert run.narrative.states_cause is False
    assert "Products" in {p.scope for p in run.narrative.passages}
    assert "No retrieved passage states a cause" in run.narrative.summary
    products = next(p for p in run.narrative.passages if p.scope == "Products")
    assert "cost savings and a different Products mix" in products.text


def test_nothing_is_available_before_public_release(ask) -> None:
    before = ask(QUARTER, "2023-08-04T09:59:59Z")
    assert (before.answer.status, before.evidence) == ("abstain", [])
    assert ask(QUARTER, "2023-08-04T10:00:00Z").answer.status == "answered"


@pytest.mark.parametrize(
    ("question", "status", "code"),
    [
        ("Did Apple's operating margin improve?", "clarify", "ambiguous_period"),
        ("Did operating margin improve in the quarter?", "clarify", "ambiguous_question"),
        ("Did Apple's operating margin improve in the quarter and nine months?", "clarify", "ambiguous_question"),
        ("Did Apple's operating and gross margin improve? operating margin gross margin", "clarify", None),
        ("Did Apple's free cash flow improve in the quarter?", "abstain", "unsupported_question"),
        ("Did Apple's operating margin improve sequentially?", "abstain", "unsupported_question"),
        ("Did Apple's operating margin improve in the full year?", "abstain", "period_not_available"),
        ("Did Apple's operating margin improve in Q2 2023?", "abstain", "period_not_available"),
        ("Did Apple's operating margin improve in Q3 of fiscal year 2023?", "answered", "improved"),
    ],
)
def test_ambiguous_and_unsupported_questions(ask, question: str, status: str, code: str | None) -> None:
    answer = ask(question, AS_OF).answer
    assert answer.status == status
    assert code is None or answer.code == code
    if status == "clarify":
        assert answer.options


def test_question_naming_another_issuer_than_selected_is_clarified(ask) -> None:
    assert ask(QUARTER, AS_OF, issuer="LARKFIELD").answer.status == "clarify"
    assert ask("Did operating margin improve in the quarter?", AS_OF, issuer="MSFT").answer.status == "abstain"


HEADER = "scope,currency,scale,months,period_end,net_sales,gross_margin,operating_expenses,operating_income"


def _service(csv_text: str, issuer: str = "OTHER", quarter: int | None = 3) -> AnalystService:
    store = EvidenceStore()
    store.add_issuer(Issuer(issuer_id=issuer, name=f"{issuer} Corp", ticker=issuer))
    meta = {
        "doc_id": f"{issuer}-1", "issuer": issuer, "family_id": f"{issuer}-1", "revision": 1, "form": "10-Q",
        "title": "t", "fiscal_year": 2023, "fiscal_quarter": quarter, "period_end": "2023-07-01",
        "published_at": "2023-08-01T00:00:00Z", "available_at": "2023-08-01T00:00:00Z",
        "availability_basis": "fictional", "extraction": "fictional", "passages": [],
    }  # fmt: skip
    store.add_document(build_document(meta, csv_text))
    return AnalystService(store)


def _ask(service: AnalystService, question: str, issuer: str = "OTHER"):
    import asyncio

    request = AnalysisRequest(question=question, as_of=AS_OF, issuer=issuer)
    return asyncio.run(service.analyze(request))[0]


QUESTION = "Did operating margin improve in the quarter?"


def test_shuffled_columns_give_the_same_answer() -> None:
    shuffled = (
        "operating_income,period_end,scale,net_sales,months,currency,operating_expenses,scope,gross_margin\n"
        "22998,2023-07-01,1000000,81797,3,USD,13415,consolidated,36413\n"
        "23076,2022-06-25,1000000,82959,3,USD,12809,consolidated,35885\n"
    )
    assert close(_ask(_service(shuffled), QUESTION).comparison.change_bps, "29.98")


def test_changed_numbers_change_the_answer_for_any_issuer() -> None:
    rows = "\nconsolidated,USD,1,3,2023-07-01,1000,,,90\nconsolidated,USD,1,3,2022-06-25,1000,,,100"
    run = _ask(_service(HEADER + rows, issuer="ZZZ"), QUESTION, issuer="ZZZ")
    assert (run.answer.code, run.comparison.change_bps) == ("declined", D(-100))
    assert run.bridge is None


def test_scales_are_normalized_but_currencies_are_not_mixed() -> None:
    rows = "\nconsolidated,USD,1000000,3,2023-07-01,100,,,11\nconsolidated,USD,1000,3,2022-06-25,100000,,,10000"
    assert _ask(_service(HEADER + rows), QUESTION).comparison.change_bps == D(100)
    rows = "\nconsolidated,USD,1,3,2023-07-01,100,,,11\nconsolidated,EUR,1,3,2022-06-25,100,,,10"
    assert _ask(_service(HEADER + rows), QUESTION).answer.code == "inconsistent_units"


@pytest.mark.parametrize(
    ("sales", "code"), [("", "missing_input"), ("0", "bad_denominator"), ("-5", "bad_denominator")]
)
def test_missing_or_invalid_denominators_abstain(sales: str, code: str) -> None:
    rows = f"\nconsolidated,USD,1,3,2023-07-01,{sales},,,11\nconsolidated,USD,1,3,2022-06-25,100,,,10"
    run = _ask(_service(HEADER + rows), QUESTION)
    assert (run.answer.status, run.answer.code, run.comparison) == ("abstain", code, None)


def test_annual_figures_never_answer_a_quarterly_question() -> None:
    rows = "\nconsolidated,USD,1,12,2023-07-01,100,,,11\nconsolidated,USD,1,12,2022-06-25,100,,,10"
    service = _service(HEADER + rows, quarter=None)
    assert _ask(service, QUESTION).answer.code == "period_not_available"
    assert _ask(service, "Did operating margin improve in the full year?").answer.code == "improved"


def test_segment_rows_are_not_consolidated() -> None:
    rows = "\nProducts,USD,1,3,2023-07-01,100,,,11\nProducts,USD,1,3,2022-06-25,100,,,10"
    assert _ask(_service(HEADER + rows), QUESTION).answer.status == "abstain"


@pytest.mark.parametrize(
    ("text", "match"),
    [
        ("scope,months,period_end,net_sales\n", "currency, scale"),
        (HEADER + "\nconsolidated,USD,1,3,2023-07-01,n/a,,,1", "non-numeric"),
        (HEADER + "\nconsolidated,USD,1,3,2023-07-01,1,,,1" * 2, "duplicate"),
    ],
)
def test_malformed_statements_are_rejected(text: str, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        parse_statement(text, doc_id="d", issuer="i")


def test_no_issuer_specific_branches_in_code() -> None:
    from pathlib import Path

    import qfin_agent

    names = {n for i in bundled_issuers() for n in (i.name, i.ticker, *i.aliases)}
    root = Path(qfin_agent.__file__).parent
    for module in ("service.py", "margins.py", "questions.py", "evidence/store.py"):
        text = (root / module).read_text()
        assert not [n for n in names if n in text], module


def test_stale_evidence_is_flagged(ask) -> None:
    run = ask(QUARTER, "2025-01-01T00:00:00Z")
    assert run.review_flags == ["EVIDENCE_STALE"]
    assert run.warnings
    assert ask("Did Apple's operating margin improve in Q3 2023?", "2025-01-01T00:00:00Z").review_flags == []


def test_margin_error_reason_is_plain(store) -> None:
    from datetime import UTC, date, datetime

    view = store.view(store.issuers()[0], datetime(2024, 1, 1, tzinfo=UTC))
    with pytest.raises(MarginError, match="not available"):
        compare_margin(view, "operating_margin", 12, date(2023, 7, 1))
