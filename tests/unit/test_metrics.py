"""Run hand-worked synthetic vectors and compare the snapshot to independent SEC worksheets."""

import json
import random
from datetime import UTC, date, datetime, timedelta
from decimal import Decimal, localcontext
from pathlib import Path

import pytest

from qfin_agent.financials.bundle import load_snapshot
from qfin_agent.financials.contracts import Entity, FactRow, Gap, fact_id, node_id
from qfin_agent.financials.metrics import NodeBuilder, amount, compute
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import METRICS, load_concepts
from qfin_agent.financials.store import FinancialStore

DEV = Path(__file__).parents[2] / "evals/v04/dev"
VECTORS = json.loads((DEV / "vectors.json").read_text("utf-8"))
COMPANIES = json.loads((DEV / "reference.json").read_text("utf-8"))["companies"]
MAP = load_concepts()
ISSUER = Entity(
    cik=7,
    issuer_id="TEST",
    name="Synthetic",
    tickers=["TEST"],
    aliases=[],
    sic=None,
    fiscal_year_end="1231",
    template="general",
)
OPEN = date(2019, 12, 31)
AT = datetime(2023, 1, 1, tzinfo=UTC)
DAY = timedelta(days=1)


def fact(concept, start, end, value, order=1):
    tag = MAP.concepts[concept].tags[0]
    value = Decimal(value)
    accession = f"report-{end}-{order}"
    when = AT + order * DAY
    return FactRow(
        cik=ISSUER.cik,
        accession=accession,
        tag=tag,
        unit="USD",
        start=start,
        end=end,
        value=value,
        fact_id=fact_id(accession, tag, "USD", start, end, value),
        form="10-Q",
        available_at=when,
        filed_on=when.date(),
    )


def synthetic(inputs, weeks=(13, 13, 13, 13), superseded=None, scale=1):
    ends = [OPEN]
    for duration in weeks:
        ends.append(ends[-1] + timedelta(weeks=duration))
    rows = []
    for order, values in enumerate([superseded or {}, inputs]):
        for key, items in values.items():
            if not isinstance(items, list):
                rows.append(fact(key, None, ends[-1], Decimal(items) * scale, order))
                continue
            instant = MAP.concepts[key].kind == "instant"
            assert len(items) == len(weeks) + int(instant)
            for i, item in enumerate(items):
                if item is None:
                    continue
                start, end = (None, ends[i]) if instant else (ends[i] + DAY, ends[i + 1])
                rows.append(fact(key, start, end, Decimal(item) * scale, order))
    return FinancialPanel(ISSUER, AT + DAY, MAP, rows, []), ends[-1]


@pytest.mark.parametrize("vector", [v for v in VECTORS if v["kind"] == "metric"], ids=lambda v: v["id"])
def test_d1_metric(vector):
    panel, end = synthetic(vector["inputs"], vector["weeks"], vector.get("superseded"))
    graph = NodeBuilder()
    result = compute(
        METRICS[vector["metric"]], panel, vector["basis"], end, graph, two_point=vector.get("method") == "two_point"
    )
    expected = vector["expected"]
    if "gap" in expected:
        assert result.gap.code == expected["gap"]
        assert not graph.nodes
        assert not graph.rows
        return
    assert result.unit == expected["unit"]
    assert result.value == Decimal(expected["value"])
    assert result.value == graph.nodes[result.node_id].value
    if "superseded" in vector:
        assert "restated" in result.flags
        assert all(r.available_at == AT + DAY for r in graph.rows.values())
    if sum(vector["weeks"]) == 53:
        assert "EXTRA_WEEK" in result.flags
    for key, n in graph.nodes.items():
        assert key == node_id(n.op, n.inputs, n.value, n.unit, n.start, n.end, n.fact_id)
        if n.op == "fact":
            assert graph.rows[n.fact_id].value == n.value
        else:
            assert n.inputs
            assert all(i in graph.nodes for i in n.inputs)


@pytest.mark.parametrize("vector", [v for v in VECTORS if v["kind"] == "subtraction"], ids=lambda v: v["id"])
def test_d1_matched_subtraction(vector):
    rows = []
    end = OPEN + 182 * DAY
    for name, stop in (("short", OPEN + 91 * DAY), ("long", end)):
        rows.extend(fact("revenue", OPEN + DAY, stop, value, order) for order, value in vector["inputs"][name])
    graph = NodeBuilder()
    panel = FinancialPanel(ISSUER, AT + 10 * DAY, MAP, rows, [])
    result = amount("revenue", panel, end, graph, trailing=False)
    expected = vector["expected"]
    if "gap" in expected:
        assert isinstance(result, Gap)
        assert result.code == expected["gap"]
    else:
        node = graph.nodes[result]
        assert node.value == Decimal(expected["value"])
        assert node.unit == expected["unit"]
        assert node.op == "subtract"
        assert len(graph.rows) == 2


@pytest.fixture(scope="module")
def store():
    db = FinancialStore()
    load_snapshot(db)
    yield db
    db.close()


@pytest.mark.parametrize("company", COMPANIES, ids=lambda c: c["issuer"])
def test_worksheet_cells_and_gaps(store, company):
    issuer = next(e for e in store.entities() if e.issuer_id == company["issuer"])
    panel = FinancialPanel.load(store, issuer, datetime.fromisoformat(company["as_of"]), MAP)
    assert list(map(str, panel.quarter_ends()[-8:])) == company["quarter_ends"]
    graph = NodeBuilder()
    for expected in company["values"]:
        end = date.fromisoformat(expected["end"])
        result = compute(METRICS[expected["metric"]], panel, expected["basis"], end, graph)
        assert result.gap is None, expected["row"]
        assert result.unit == expected["unit"]
        assert abs(result.value - Decimal(expected["value"])) <= Decimal(expected["tolerance"]), expected["row"]
    for expected in company["gaps"]:
        result = compute(METRICS[expected["metric"]], panel, "ttm", panel.quarter_ends()[-1], graph)
        assert result.gap.code == expected["code"]
    assert store.facts_by_id(graph.rows.keys()) == graph.rows


def test_scaling_across_metrics():
    rng = random.Random(724)  # noqa: S311 - reproducible sample
    inputs = {
        "revenue": [31, 25, 27, 41],
        "operating_income": [12, 4, 7, 10],
        "net_income": [3, -4, 7, 8],
        "cost_of_revenue": [19, 18, 12, 25],
        "inventory": [9, 10, 7, 10, 8],
        "capital_expenditure": [2, 5, 9, 8],
        "operating_cash_flow": [13, 14, 17, 10],
        "research_development": [3, 4, 5, 6],
        "receivables": 8,
        "payables": 10,
        "current_assets": 24,
        "current_liabilities": 13,
    }
    panel, end = synthetic(inputs)
    for _ in range(20):
        factor = Decimal(rng.randint(1, 1_000_000)) / 100
        scaled, _ = synthetic(inputs, scale=factor)
        for spec in METRICS.values():
            original = compute(spec, panel, "ttm", end, NodeBuilder())
            actual = compute(spec, scaled, "ttm", end, NodeBuilder())
            assert original.value is not None
            assert actual.value == (original.value * factor if spec.unit == "USD" else original.value)


def test_weekly_growth_and_prior_window():
    panel, end = synthetic({"revenue": [13] * 7 + [14]}, weeks=[13] * 7 + [14])
    graph = NodeBuilder()
    result = compute(METRICS["revenue"], panel, "change", end, graph)
    with localcontext(prec=40):
        assert result.value == Decimal(53) / 52 - 1
    tag = next(flag for flag in result.flags if flag.startswith("per_week_growth:"))
    weekly = graph.nodes[tag.split(":")[1]]
    assert weekly.value == 0
    assert all(graph.nodes[i].op == "scale" for i in weekly.inputs)
    prior = compute(METRICS["revenue"], panel, "ttm_prior", end - 371 * DAY, graph)
    assert graph.nodes[result.node_id].inputs[1] == prior.node_id
    assert prior.value == 52
    assert len(graph.rows) == 8


def test_turnover_method_is_explicit_and_missing_points_are_not_filled():
    panel, end = synthetic({"revenue": [50] * 4, "cost_of_revenue": [32] * 4, "inventory": [8, 4, None, 10, 8]})
    graph = NodeBuilder()
    assert compute(METRICS["inventory_turnover"], panel, "ttm", end, graph).gap.code == "NOT_IN_SOURCE"
    cell = compute(METRICS["inventory_turnover"], panel, "ttm", end, graph, two_point=True)
    assert cell.value == 16
    assert "two_point" in cell.flags
    assert len(graph.nodes[graph.nodes[cell.node_id].inputs[1]].inputs) == 2


def test_fallback_roll_forward_is_traced():
    end = OPEN + 546 * DAY
    rows = [
        fact("revenue", OPEN + DAY, OPEN + 182 * DAY, 12),
        fact("revenue", OPEN + DAY, OPEN + 364 * DAY, 35),
        fact("revenue", OPEN + 365 * DAY, end, 14),
    ]
    graph = NodeBuilder()
    cell = compute(METRICS["revenue"], FinancialPanel(ISSUER, AT + DAY, MAP, rows, []), "ttm", end, graph)
    assert cell.value == 37
    assert cell.flags == ["single_route"]
    assert graph.nodes[cell.node_id].op == "subtract"
    assert len(graph.rows) == 3


def test_mixed_vintage_and_template():
    panel, end = synthetic({"revenue": [25] * 4, "operating_income": [4] * 4})
    rows = [*panel.rows, fact("operating_income", end - 90 * DAY, end, 8, 2)]
    amended = FinancialPanel(ISSUER, AT + 2 * DAY, MAP, rows, [])
    cell = compute(METRICS["operating_margin"], amended, "ttm", end, NodeBuilder())
    assert cell.value == Decimal("0.2")
    assert "mixed_vintage" in cell.flags
    bank = ISSUER.model_copy(update={"template": "financial"})
    rejected = FinancialPanel(bank, AT + 2 * DAY, MAP, rows, [])
    for spec in METRICS.values():
        assert compute(spec, rejected, "ttm", end, NodeBuilder()).gap.code == "NOT_APPLICABLE"


def test_quarter_end_inventory_and_working_capital_use_trailing_flows():
    inputs = {"revenue": [50] * 4, "cost_of_revenue": [32] * 4, "inventory": [1] * 5, "receivables": 12, "payables": 3}
    panel, end = synthetic(inputs)
    result = compute(METRICS["inventory_turnover"], panel, "quarter", end, NodeBuilder())
    assert result.gap.code == "NOT_MEANINGFUL"
    capital = compute(METRICS["operating_working_capital"], panel, "quarter", end, NodeBuilder())
    assert capital.value == Decimal("0.05")
    panel, end = synthetic(inputs | {"inventory": [4] * 5})
    turns = compute(METRICS["inventory_turnover"], panel, "quarter", end, NodeBuilder())
    assert turns.value == 32
    assert "five_point" in turns.flags


def test_gross_profit_amount_prefers_comparable_definition():
    panel, end = synthetic({"revenue": [8] * 4, "cost_of_revenue": [5] * 4, "gross_profit": [2] * 4})
    graph = NodeBuilder()
    key = amount("gross_profit", panel, end, graph)
    assert graph.nodes[key].value == 12
    assert graph.nodes[key].op == "subtract"
