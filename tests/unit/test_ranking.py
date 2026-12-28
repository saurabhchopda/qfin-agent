from datetime import date
from decimal import Decimal

import pytest

from qfin_agent.comparison.contracts import Condition
from qfin_agent.comparison.ranking import display, rank
from qfin_agent.financials.contracts import Cell

CAPEX = Condition(metric_id="capital_expenditure", direction="up")


def cell(issuer, value, metric="operating_margin", basis="change"):
    return Cell(
        cell_id=f"{issuer}.{metric}.{basis}.2021-12-31",
        issuer_id=issuer,
        metric_id=metric,
        basis=basis,
        start=date(2021, 1, 1),
        end=date(2021, 12, 31),
        status="available",
        value=Decimal(value),
        unit="bps" if metric == "operating_margin" else "fraction",
        node_id="demo",
        gap=None,
    )


def test_conditions_and_ties():
    cells = [cell("A", "45"), cell("B", "45.6"), cell("C", "98"), cell("D", "108")]
    cells.extend(cell(k, v, "capital_expenditure") for k, v in [("A", "0.04"), ("B", "0.02"), ("C", "0")])
    result = rank(cells, "operating_margin", [CAPEX], "max")
    assert result.leader is None
    assert [(r.issuer_id, r.position, r.qualifies) for r in result.rows] == [
        ("B", 1, True),
        ("A", 1, True),
        ("C", None, False),
        ("D", None, None),
    ]
    assert rank(cells, "operating_margin", [], "max").leader == "D"
    assert rank(cells[:1], "operating_margin", [], "max", issuers=["A", "E"]).leader is None


@pytest.mark.parametrize(("diff", "leader"), [("0.000999", None), ("0.001", "B")])
def test_growth_tie(diff, leader):
    values = [cell("A", "0", "revenue"), cell("B", diff, "revenue")]
    assert rank(values, "revenue", [], "max").leader == leader


def test_thresholds_are_applied_before_display():
    values = [cell("A", "4.01"), cell("B", "5")]
    assert rank(values, "operating_margin", [], "max").leader is None
    assert display(Decimal("0.15345"), "fraction") == "15.35%"
    assert display(Decimal("-4.05"), "bps", signed=True) == "-4.1 bps"


def test_decline_is_not_reported_as_a_gain():
    from qfin_agent.comparison.contracts import ComparisonIntent
    from qfin_agent.comparison.ranking import conclude, rankings_for

    cells = [cell("A", "-12"), cell("B", "-21")]
    intent = ComparisonIntent(
        status="ok",
        issuers=["A", "B"],
        goal="rank_change",
        objective="operating_margin",
        metrics=["operating_margin"],
        reading="Largest margin gain",
    )
    result = conclude(intent, rankings_for(intent, cells), cells, False)
    assert result.leader == "A"
    assert "No qualifying company gained" in result.headline


def test_partial_headline_limits_the_lead_to_comparable_companies():
    from qfin_agent.comparison.contracts import ComparisonIntent
    from qfin_agent.comparison.ranking import conclude, rankings_for

    cells = [cell("A", "12"), cell("B", "21")]
    intent = ComparisonIntent(
        status="ok",
        issuers=["A", "B", "C"],
        goal="rank_change",
        objective="operating_margin",
        metrics=["operating_margin"],
        reading="Largest gain",
    )
    result = conclude(intent, rankings_for(intent, cells), cells, True)
    assert result.leader == "B"
    assert "among comparable companies only" in result.headline
