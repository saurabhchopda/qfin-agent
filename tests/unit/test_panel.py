from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

from qfin_agent.financials.contracts import Entity, FactRow, Gap, fact_id
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import load_concepts

AT = datetime(2023, 1, 1, tzinfo=UTC)
END = date(2022, 12, 31)
ISSUER = Entity(
    cik=1, issuer_id="S", name="Sample", tickers=["S"], aliases=[], sic=None, fiscal_year_end="1231", template="general"
)


def row(tag, amount, days=91, lag=0, amended=False, form="10-Q", unit="USD"):
    end = END - timedelta(days=lag)
    start = end - timedelta(days=days - 1) if days else None
    accession = "amended" if amended else "first"
    when = AT + timedelta(days=int(amended))
    return FactRow(
        cik=1,
        accession=accession,
        tag=tag,
        start=start,
        end=end,
        unit=unit,
        value=amount,
        form="10-Q/A" if amended else form,
        available_at=when,
        filed_on=when.date(),
        fact_id=fact_id(accession, tag, unit, start, end, Decimal(amount)),
    )


def panel(rows, cutoff=AT):
    return FinancialPanel(ISSUER, cutoff, load_concepts(), rows, [])


def test_exact_instants_and_amendments():
    rows = [
        row("InventoryNet", 5, 0),
        row("InventoryNet", 7, 0, amended=True),
        row("Revenues", 20),
        row("Revenues", 30, amended=True),
    ]
    before = panel(rows)
    after = panel(rows, AT + timedelta(days=1))
    assert before.instant("inventory", END).value == 5
    assert after.instant("inventory", END).value == 7
    assert before.instant("inventory", END - timedelta(days=1)).code == "NOT_IN_SOURCE"
    assert before.instant("payables", END).code == "NOT_REPORTED"
    assert before.quarter("revenue", END).value == 20
    assert after.quarter("revenue", END).value == 30
    assert not before.restated_ids
    assert rows[-1].fact_id in after.restated_ids
    assert panel([row("InventoryNet", 1, 0), row("InventoryNet", 2, 0)]).instant("inventory", END).code == "CONFLICT"


def test_contiguous_windows_reject_overlap_transition_and_wrong_unit():
    rows = [row("Revenues", 10, lag=lag) for lag in [0, 91, 183, 274]]
    assert panel(rows).window("revenue", END, 4).code == "BROKEN_SERIES"
    assert panel([row("Revenues", 2, form="10-QT")]).quarter_ends() == []
    assert panel([row("Revenues", 2, unit="EUR")]).quarter("revenue", END).code == "NOT_IN_SOURCE"
    assert panel([row("OperatingIncomeLoss", 4)]).quarter_ends() == []


def test_single_route_when_quarters_missing():
    p = panel([row("Revenues", 12, 182), row("Revenues", 32, 364, 182), row("Revenues", 9, 182, 364)])
    assert isinstance(p.window("revenue", END, 4), Gap)
    assert p.trailing("revenue", END).value == 35
    assert p.trailing("revenue", END).flags == ["single_route"]


def test_definition_blocks_only_affected_revenue():
    rows = [
        row("Revenues", 30),
        row("SalesRevenueNet", 26),
        row("OperatingIncomeLoss", 3),
        row("CostsAndExpenses", 23),
        row("PreOpeningCosts", 2),
        row("OperatingIncomeLoss", 4, amended=True),
    ]
    p = panel(rows)
    assert p.quarter("revenue", END).code == "REVENUE_DEFINITION"
    assert p.quarter("operating_income", END).value == 3
    assert p.quarter("pre_opening", END).value == 2
    assert panel(rows, AT + timedelta(days=1)).quarter("pre_opening", END).code == "NOT_IN_SOURCE"
