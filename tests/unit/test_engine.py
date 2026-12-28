"""Exercise independent synthetic keys and compare both types of bridge to SEC worksheets."""

import json
from datetime import date, datetime
from decimal import Decimal
from pathlib import Path

import pytest

from qfin_agent.comparison.alignment import Coverage, align, plan
from qfin_agent.comparison.contracts import ComparisonIntent, Condition, Window
from qfin_agent.comparison.engine import BridgeInputs, build_draft, cost_bridge, issuer_result
from qfin_agent.comparison.ranking import conclude, rank
from qfin_agent.financials.bundle import load_snapshot
from qfin_agent.financials.contracts import Cell, Node
from qfin_agent.financials.metrics import NodeBuilder
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import load_concepts
from qfin_agent.financials.store import FinancialStore

DEV = Path("evals/v04/dev")
VECTORS = json.loads((DEV / "vectors.json").read_text())
REF = json.loads((DEV / "reference.json").read_text())


def check_bridge(b, expected):
    assert b.complete == expected["complete"]
    assert abs(b.total_bps - Decimal(expected["total_bps"])) < Decimal("1e-20")
    assert abs(b.other_bps - Decimal(expected["other_bps"])) < Decimal("1e-20")
    assert {r.line for r in b.rows} == expected["rows"].keys()
    for row in b.rows:
        assert abs(row.contribution_bps - Decimal(expected["rows"][row.line])) < Decimal("1e-20")


@pytest.mark.parametrize("vector", [v for v in VECTORS if v["kind"] == "bridge"])
def test_bridge_vector(vector):
    graph = NodeBuilder()

    def side(k, yr):
        raw = vector["inputs"][k]
        for name in ("operating_income", "cost_of_revenue"):
            key = k + name
            graph.nodes[key] = Node(
                node_id=key,
                op="divide",
                label=name,
                value=Decimal(raw[name]) / Decimal(raw["revenue"]),
                unit="fraction",
                start=date(yr, 1, 1),
                end=date(yr, 12, 31),
                inputs=["x", "y"],
            )
        return BridgeInputs("X", k + "operating_income", {"cost_of_revenue": k + "cost_of_revenue"})

    check_bridge(cost_bridge(side("current", 2022), side("prior", 2021), graph), vector["expected"])


@pytest.mark.parametrize("vector", [v for v in VECTORS if v["kind"] == "ranking"])
def test_ranking_vector(vector):
    raw = vector["inputs"]
    cells = []
    for i, value, ok in zip(raw["issuers"], raw["change_bps"], raw["qualifies"], strict=True):
        for m, v in [("operating_margin", value), ("revenue", int(ok))]:
            cells.append(
                Cell(
                    cell_id=i + m,
                    issuer_id=i,
                    metric_id=m,
                    basis="change",
                    value=Decimal(v),
                    unit="bps" if m == "operating_margin" else "fraction",
                    node_id="fixture",
                    start=date(2021, 1, 1),
                    end=date(2022, 12, 31),
                    gap=None,
                    status="available",
                )
            )
    intent = ComparisonIntent(
        status="ok",
        goal="rank_change",
        issuers=raw["issuers"],
        metrics=["operating_margin", "revenue"],
        conditions=[Condition(metric_id="revenue", direction="up")],
        reading="Rank changes",
    )
    ranking = rank(cells, "operating_margin", intent.conditions, "max")
    assert ranking.leader == vector["expected"]["leader"]
    assert conclude(intent, [ranking], cells, False).kind == vector["expected"]["kind"]


@pytest.fixture(scope="module")
def panels():
    store = FinancialStore()
    load_snapshot(store)
    when = datetime.fromisoformat(REF["companies"][0]["as_of"])
    mapping = load_concepts()
    result = {e.issuer_id: FinancialPanel.load(store, e, when, mapping) for e in store.entities()}
    store.close()
    return result


def draft_for(panels, names):
    selected = {key: panels[key] for key in names}
    first = panels[names[0]]
    intent = ComparisonIntent(
        status="ok",
        goal="explain_difference",
        issuers=names,
        metrics=["operating_margin"],
        reading="Explain the operating margin difference.",
    )
    alignment = align(selected, first.as_of, Window())
    spec = plan(intent, alignment, Coverage(first.as_of, 1, first.concepts.sha256))
    return build_draft(spec, {k: issuer_result(panel, spec) for k, panel in selected.items()})


@pytest.mark.parametrize("company", REF["companies"], ids=lambda c: c["issuer"])
def test_reference_bridges(company, panels):
    draft = draft_for(panels, [company["issuer"]])
    check_bridge(draft.bridges[0], company["bridge"])
    assert all(n.fact_id in draft.facts for n in draft.nodes.values() if n.op == "fact")
    assert all(f.url.startswith("https://www.sec.gov/Archives/") for f in draft.facts.values())


def test_retail_bridge(panels):
    draft = draft_for(panels, ["COST", "WMT"])
    bridge = next(b for b in draft.bridges if b.kind == "between_companies")
    assert bridge.subject == REF["retail"]["bridge"]["subject"]
    check_bridge(bridge, REF["retail"]["bridge"])
