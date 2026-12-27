"""Expected historical legs are identified by accession, with amounts read from the source bundle."""

from datetime import UTC, date, datetime, timedelta
from decimal import Decimal

import pytest

from qfin_agent.financials.bundle import load_snapshot
from qfin_agent.financials.contracts import FactRow, Gap, fact_id
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.periods import Quarter, quarters, roll_forward, vintages
from qfin_agent.financials.quality import quality_checks
from qfin_agent.financials.registry import load_concepts
from qfin_agent.financials.store import FinancialStore

BASE = date(2020, 1, 1)
MAP = load_concepts()


def row(amount, end, start=0, tag="Revenues", day=0, accession="original"):
    when = datetime(2022, 1, 1, tzinfo=UTC) + timedelta(days=day)
    start_on = BASE + timedelta(days=start)
    end_on = BASE + timedelta(days=end - 1)
    return FactRow(
        cik=1,
        accession=accession,
        tag=tag,
        start=start_on,
        end=end_on,
        unit="USD",
        value=amount,
        form="10-Q",
        available_at=when,
        filed_on=when.date(),
        fact_id=fact_id(accession, tag, "USD", start_on, end_on, Decimal(amount)),
    )


def test_ytd_differences_and_direct_precedence():
    tag = "NetCashProvidedByUsedInOperatingActivities"
    cash = [
        row(v, end, tag=tag, day=i, accession=str(i))
        for i, (v, end) in enumerate([(5, 84), (16, 168), (10, 252), (31, 371)])
    ]
    q = quarters(vintages(cash, MAP)["operating_cash_flow"])
    assert [q[r.end].value for r in cash] == [5, 11, -6, 21]
    assert [q[r.end].weeks for r in cash] == [12, 12, 12, 17]
    direct = row(30, 371, start=252, tag=tag)
    result = quarters(vintages([*cash, direct], MAP)["operating_cash_flow"])
    assert result[direct.end].facts == (direct,)
    assert "q4_agreement" in {f.code for f in quality_checks([*cash, direct], [], MAP)}


def test_priority_per_period_conflict_and_unmatched_vintage():
    rows = [row(3, 91, tag="SalesRevenueNet"), row(4, 91), row(5, 182, 91, tag="SalesRevenueNet")]
    series = quarters(vintages(rows, MAP)["revenue"])
    assert series[rows[0].end].value == 4
    assert series[rows[2].end].value == 5
    conflict = quarters(vintages([*rows, row(6, 91)], MAP)["revenue"])
    assert conflict[rows[0].end].code == "CONFLICT"
    mixed = quarters(vintages([row(5, 91, day=3, accession="later"), row(20, 182)], MAP)["revenue"])
    assert mixed[rows[2].end].code == "NO_COMMON_VINTAGE"


def test_annual_roll_forward_preserves_three_legs():
    rows = [row(9, 182), row(30, 364, day=1), row(11, 546, start=364, day=2)]
    series = vintages(rows, MAP)["revenue"]
    result = roll_forward(series, rows[-1].end)
    assert result.value == 32
    assert result.facts == (rows[1], rows[2], rows[0])
    assert result.flags == ["single_route"]
    assert result.start == rows[0].end + timedelta(days=1)


def test_span_and_internal_gap_findings():
    findings = quality_checks([row(4, 91), row(10, 273, start=182), row(13, 145)], [], MAP)
    assert {"series_gap", "span_unclassified"} <= {f.code for f in findings}


@pytest.fixture(scope="module")
def bundled():
    store = FinancialStore()
    load_snapshot(store)
    yield store
    store.close()


@pytest.mark.parametrize(
    ("issuer", "concept", "cutoff", "end", "long_id", "short_id"),
    [
        ("GOOGL", "operating_income", "2019-10-29", "2018-12-31", "0001652044-19-000004", "0001652044-18-000035"),
        ("GOOGL", "operating_income", "2020-02-04", "2018-12-31", "0001652044-20-000008", "0001652044-19-000032"),
        ("META", "capital_expenditure", "2025-01-30", "2022-12-31", "0001326801-24-000012", "0001326801-23-000103"),
        ("META", "capital_expenditure", "2022-04-28", "2021-06-30", "0001326801-21-000049", "0001326801-21-000033"),
    ],
)
def test_matched_filing_regressions(bundled, issuer, concept, cutoff, end, long_id, short_id):
    entity = next(e for e in bundled.entities() if e.issuer_id == issuer)
    panel = FinancialPanel.load(bundled, entity, datetime.fromisoformat(cutoff + "T23:59:59Z"), MAP)
    stop = date.fromisoformat(end)
    q = panel.quarter(concept, stop)
    assert isinstance(q, Quarter)
    assert [f.accession for f in q.facts] == [long_id, short_id]
    eligible = [r for r in panel.rows if r.tag in MAP.concepts[concept].tags and r.start == date(stop.year, 1, 1)]
    long = next(r for r in eligible if r.accession == long_id and r.end == stop)
    short = next(
        r
        for r in eligible
        if r.accession == short_id and r.end == date(stop.year, stop.month - 3, 30 if stop.month == 12 else 31)
    )
    assert q.value == long.value - short.value


def test_bundled_quarters_and_quality(bundled):
    for cutoff in ("2024-01-01", "2026-12-27"):
        for entity in bundled.entities():
            panel = FinancialPanel.load(bundled, entity, datetime.fromisoformat(cutoff + "T23:59:59Z"), MAP)
            ends = panel.quarter_ends()
            assert not {"span_unclassified", "q4_agreement"} & {f.code for f in panel.findings}
            assert panel.filing_for(ends[-1]) is not None
            if entity.issuer_id == "COST":
                assert {12, 16} <= {panel.quarter("revenue", end).weeks for end in ends}
                assert any("EXTRA_WEEK" in panel.trailing("revenue", end).flags for end in ends[3:])
            for key, spec in MAP.concepts.items():
                if spec.kind == "flow":
                    assert all(isinstance(panel.quarter(key, e), (Quarter, Gap)) for e in ends)
