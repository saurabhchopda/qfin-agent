"""Combine issuer calculations without losing their filing-level operands."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import localcontext
from itertools import combinations
from typing import cast
from urllib.parse import quote

from qfin_agent.comparison.contracts import (
    BridgeRow,
    ComparisonPlan,
    CostBridge,
    Draft,
    FactCard,
    IssuerResult,
    IssuerWindow,
)
from qfin_agent.comparison.ranking import conclude, rankings_for
from qfin_agent.comparison.ranking import rank as rank
from qfin_agent.financials.contracts import Basis, Cell, FactRow, FilingRef, Gap, Node
from qfin_agent.financials.metrics import NodeBuilder, amount, compute
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.registry import METRICS, ConceptMap

_PARTS = ("selling_marketing", "general_administrative")
_COMBINED = "selling_general_administrative"
_LINES = ("cost_of_revenue", "research_development", *_PARTS, _COMBINED, "pre_opening")


@dataclass(frozen=True)
class BridgeInputs:
    issuer_id: str
    margin: str
    costs: dict[str, str]


def _leaves(nodes: Mapping[str, Node], key: str) -> set[str]:
    item = nodes[key]
    if item.fact_id:
        return {item.fact_id}
    return {leaf for parent in item.inputs for leaf in _leaves(nodes, parent)}


def _bridge_inputs(panel: FinancialPanel, margin: Cell, graph: NodeBuilder, *, trailing: bool) -> BridgeInputs | None:
    if not margin.node_id:
        return None
    revenue = amount("revenue", panel, margin.end, graph, trailing=trailing)
    if isinstance(revenue, Gap) or graph.nodes[revenue].value <= 0:
        return None
    costs = {}
    for line in _LINES:
        expense = amount(line, panel, margin.end, graph, trailing=trailing)
        if isinstance(expense, Gap):
            continue
        if line == "pre_opening":
            income = amount("operating_income", panel, margin.end, graph, trailing=trailing)
            if isinstance(income, Gap):
                continue
            filings = {graph.rows[f].accession for f in _leaves(graph.nodes, income)}
            if any(graph.rows[f].accession not in filings for f in _leaves(graph.nodes, expense)):
                continue
        costs[line] = graph.combine(
            "divide", [expense, revenue], line.replace("_", " ") + " / revenue", "fraction", margin.start, margin.end
        )
    if all(k in costs for k in _PARTS):
        costs.pop(_COMBINED, None)
    elif _COMBINED in costs:
        for part in _PARTS:
            costs.pop(part, None)
    return BridgeInputs(panel.entity.issuer_id, margin.node_id, costs)


def cost_bridge(current: BridgeInputs, prior: BridgeInputs, graph: NodeBuilder) -> CostBridge:
    """Cost shares are subtracted in reverse order so a lower share helps the margin."""
    new, old = graph.nodes[current.margin], graph.nodes[prior.margin]
    start = min(d for d in (old.start, new.start) if d)
    end = max(new.end, old.end)
    total = graph.combine(
        "change_bps", [current.margin, prior.margin], "Operating margin difference", "bps", start, end
    )
    rows = []
    for name in _LINES:
        if name not in current.costs or name not in prior.costs:
            continue
        key = graph.combine(
            "change_bps",
            [prior.costs[name], current.costs[name]],
            name.replace("_", " ") + " contribution",
            "bps",
            start,
            end,
        )
        rows.append(BridgeRow(line=name, node_id=key, contribution_bps=graph.nodes[key].value))
    other = total
    if rows:
        mapped = graph.combine("sum", [r.node_id for r in rows], "Mapped cost contributions", "bps", start, end)
        other = graph.combine(
            "subtract", [total, mapped], "Other operating lines, not separately mapped", "bps", start, end
        )
    residual = graph.nodes[other].value
    return CostBridge(
        kind="over_time" if current.issuer_id == prior.issuer_id else "between_companies",
        subject=current.issuer_id,
        baseline="ttm_prior" if current.issuer_id == prior.issuer_id else prior.issuer_id,
        total_bps=graph.nodes[total].value,
        rows=rows,
        other_bps=residual,
        complete=abs(residual) <= 5,
        total_node_id=total,
        other_node_id=other,
    )


def _prior_end(panel: FinancialPanel, end: date) -> date | None:
    periods = panel.window("revenue", end, 4)
    if isinstance(periods, Gap):
        return None
    return min(q.start for q in periods) - timedelta(days=1)


def needs_two_points(panel: FinancialPanel, window: IssuerWindow) -> bool:
    """Compare like with like when intermediate inventory balances are absent."""
    for end in window.quarter_ends[-1::-4]:
        quarters = panel.window("revenue", end, 4)
        if not isinstance(quarters, Gap):
            points = sorted(q.end for q in quarters)
            if any(isinstance(panel.instant("inventory", d), Gap) for d in points[:-1]):
                return True
    return False


def issuer_result(panel: FinancialPanel, plan: ComparisonPlan, *, two_point: bool = False) -> IssuerResult:
    key = panel.entity.issuer_id
    graph = NodeBuilder()
    ends = plan.windows[key].quarter_ends
    last = ends[-1]
    prior = _prior_end(panel, last)
    periods: list[tuple[Basis, date]] = [("quarter", d) for d in ends]
    periods.extend(("yoy", d) for d in ends[-4:])
    if plan.intent.window.kind != "latest_quarter":
        if prior:
            periods.append(("ttm_prior", prior))
        periods.extend([("ttm", last), ("change", last)])
        if len(ends) == 8:
            periods.append(("endpoint", last))
    cells = []
    with localcontext(prec=40):
        for metric in plan.metrics:
            for basis, end in periods:
                cell = compute(METRICS[metric], panel, basis, end, graph, two_point=two_point)
                cells.append(cell)
    return IssuerResult(key, panel, cells, graph.nodes, panel.findings, None)


def filing_url(ref: FilingRef) -> str:
    root = f"https://www.sec.gov/Archives/edgar/data/{ref.cik}/{ref.accession.replace('-', '')}/"
    return root + quote(ref.primary_document or ref.accession + "-index.html", safe="")


def fact_card(key: str, row: FactRow, filing: FilingRef, concepts: ConceptMap) -> FactCard:
    concept = next(name for name, spec in concepts.concepts.items() if row.tag in spec.tags)
    return FactCard(issuer_id=key, concept=concept, url=filing_url(filing), **row.model_dump(exclude={"cik"}))


def _bridges(
    plan: ComparisonPlan, results: Sequence[IssuerResult], cells: Sequence[Cell], graph: NodeBuilder
) -> list[CostBridge]:
    if "operating_margin" not in plan.metrics:
        return []
    bridges = []
    latest = []
    trailing = plan.intent.window.kind != "latest_quarter"
    for result in results:
        panel = cast(FinancialPanel, result.panel)
        margins = [c for c in cells if c.issuer_id == result.issuer_id and c.metric_id == "operating_margin"]
        basis = "ttm" if trailing else "quarter"
        end = plan.windows[result.issuer_id].quarter_ends[-1]
        current = next((c for c in margins if c.basis == basis and c.end == end), None)
        previous = next((c for c in margins if c.basis == "ttm_prior"), None)
        if not current:
            continue
        current_inputs = _bridge_inputs(panel, current, graph, trailing=trailing)
        if not current_inputs:
            continue
        latest.append(current_inputs)
        if previous:
            prior_inputs = _bridge_inputs(panel, previous, graph, trailing=trailing)
            if prior_inputs:
                bridges.append(cost_bridge(current_inputs, prior_inputs, graph))
    if len(latest) == 2 or plan.intent.goal == "explain_difference":
        latest.sort(key=lambda b: graph.nodes[b.margin].value, reverse=True)
        bridges.extend(cost_bridge(a, b, graph) for a, b in combinations(latest, 2))
    return bridges


def build_draft(
    plan: ComparisonPlan, results: Mapping[str, IssuerResult], *, exclude: frozenset[str] = frozenset()
) -> Draft:
    """Only carry evidence actually used. A rejected cell cannot leave orphaned nodes in the record."""
    usable = [r for _, r in sorted(results.items()) if r.panel and not r.failure and r.issuer_id not in exclude]
    cells = [c for r in usable for c in r.cells if c.cell_id not in exclude]
    graph = NodeBuilder()
    for result in usable:
        graph.nodes.update(result.nodes)
    with localcontext(prec=40):
        bridges = [b for b in _bridges(plan, usable, cells, graph) if b.total_node_id not in exclude]
        rankings = rankings_for(plan.intent, cells)
        partial = len(usable) < len(plan.intent.issuers) or any(
            r.qualifies is None for table in rankings for r in table.rows
        )
        conclusion = conclude(plan.intent, rankings, cells, partial)
    roots = [c.node_id for c in cells if c.node_id]
    roots.extend(f.split(":", 1)[1] for c in cells for f in c.flags if f.startswith("per_week_growth:"))
    for bridge in bridges:
        roots.extend(r.node_id for r in bridge.rows)
        roots.extend(k for k in (bridge.total_node_id, bridge.other_node_id) if k)
    nodes: dict[str, Node] = {}
    while roots:
        key = roots.pop()
        if key not in nodes:
            nodes[key] = graph.nodes[key]
            roots.extend(nodes[key].inputs)
    leaves = {n.fact_id for n in nodes.values() if n.fact_id}
    facts = {}
    for result in usable:
        panel = cast(FinancialPanel, result.panel)
        filings = {f.accession: f for f in panel.filings}
        for row in panel.rows:
            if row.fact_id in leaves:
                facts[row.fact_id] = fact_card(result.issuer_id, row, filings[row.accession], panel.concepts)
    return Draft(cells, nodes, facts, rankings, bridges, [], conclusion)
