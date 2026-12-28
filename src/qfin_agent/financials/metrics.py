"""Decimal metrics with replayable nodes. No cross-issuer selection happens here."""

from collections.abc import Sequence
from datetime import date
from decimal import Decimal, DecimalException, localcontext

from qfin_agent.financials.contracts import Basis, Cell, FactRow, Gap, GapCode, Node, Op, Unit, node_id
from qfin_agent.financials.panel import FinancialPanel
from qfin_agent.financials.periods import DAY, Quarter
from qfin_agent.financials.registry import MetricSpec


class NodeBuilder:
    """Deduplicate by operation and evidence, independent of labels and consuming metrics."""

    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.rows: dict[str, FactRow] = {}

    def fact(self, row: FactRow) -> str:
        if row.unit != "USD":
            raise ValueError("Only USD fact leaves are supported.")
        key = node_id("fact", [], row.value, "USD", row.start, row.end, row.fact_id)
        if key not in self.nodes:
            self.rows[row.fact_id] = row
            self.nodes[key] = Node(
                node_id=key,
                op="fact",
                label=row.tag,
                value=row.value,
                unit="USD",
                start=row.start,
                end=row.end,
                inputs=[],
                fact_id=row.fact_id,
            )
        return key

    def combine(self, op: Op, inputs: Sequence[str], label: str, unit: Unit, start: date | None, end: date) -> str:
        """Binary operands are current/prior or numerator/denominator. Scale means dollars per week."""
        values = [self.nodes[i].value for i in inputs]
        if not values or op == "fact":
            raise ValueError("Expected a non-empty calculation.")
        with localcontext(prec=40):
            if op in {"sum", "average"}:
                value = sum(values, Decimal())
                if op == "average":
                    value /= len(values)
            elif op == "scale":
                if start is None or end < start or len(values) != 1:
                    raise ValueError("Per-week conversion requires one dated flow.")
                value = values[0] / max(1, ((end - start).days + 4) // 7)
            else:
                a, b = values
                if op == "subtract":
                    value = a - b
                elif op == "change_bps":
                    value = (a - b) * 10_000
                else:
                    if b <= 0:
                        raise ValueError("Denominator must be positive.")
                    value = a / b
                    if op == "growth":
                        value -= 1
        keys = list(inputs)
        key = node_id(op, keys, value, unit, start, end)
        if key not in self.nodes:
            self.nodes[key] = Node(
                node_id=key, op=op, inputs=keys, label=label, value=value, unit=unit, start=start, end=end
            )
        return key


def _quarter_node(concept: str, q: Quarter, graph: NodeBuilder) -> str:
    ids = [graph.fact(row) for row in q.facts]
    if not q.derived:
        return ids[0]
    return graph.combine("subtract", ids, concept.replace("_", " ") + " quarter", "USD", q.start, q.end)


def amount(concept: str, panel: FinancialPanel, end: date, graph: NodeBuilder, *, trailing: bool = True) -> str | Gap:
    """Resolve a concept to a USD amount. For instants use exactly the requested end date."""
    if concept == "gross_profit":
        cost = amount("cost_of_revenue", panel, end, graph, trailing=trailing)
        if isinstance(cost, Gap):
            if cost.code not in {"NOT_REPORTED", "NOT_IN_SOURCE", "BROKEN_SERIES"}:
                return cost
        else:
            sales = amount("revenue", panel, end, graph, trailing=trailing)
            if isinstance(sales, Gap):
                return sales
            start = graph.nodes[sales].start
            if start != graph.nodes[cost].start:
                return Gap(
                    code="INCOMPARABLE_PERIODS",
                    concept=concept,
                    period_end=end,
                    detail="Input flow dates do not match.",
                )
            return graph.combine("subtract", [sales, cost], "Revenue less cost of revenue", "USD", start, end)
    spec = panel.concepts.concepts.get(concept)
    if spec and spec.kind == "instant":
        item = panel.instant(concept, end)
        return item if isinstance(item, Gap) else graph.fact(item.row)
    data = panel.trailing(concept, end) if trailing else panel.quarter(concept, end)
    if isinstance(data, Gap):
        return data
    if isinstance(data, Quarter):
        return _quarter_node(concept, data, graph)
    label = concept.replace("_", " ")
    if data.quarters:
        inputs = [_quarter_node(concept, q, graph) for q in data.quarters]
        return graph.combine("sum", inputs, label + " trailing four quarters", "USD", data.start, end)
    annual, current, prior = [graph.fact(r) for r in data.facts]
    total = graph.combine("sum", [annual, current], label + " fiscal year plus YTD", "USD", data.facts[0].start, end)
    return graph.combine("subtract", [total, prior], label + " less prior YTD", "USD", data.start, end)


class _Unavailable(Exception):
    def __init__(self, gap: Gap):
        self.gap = gap


def _fail(code: GapCode, concept: str, end: date, detail: str) -> _Unavailable:
    return _Unavailable(Gap(code=code, concept=concept, period_end=end, detail=detail))


class _Calculation:
    """Stage only one cell. Failed computations do not leave disconnected partial formulas."""

    def __init__(self, spec: MetricSpec, panel: FinancialPanel, two_point: bool):
        self.spec, self.panel, self.two_point = spec, panel, two_point
        self.graph = NodeBuilder()
        self.flags: set[str] = set()

    def _amount(self, concept: str, end: date, trailing: bool) -> str:
        key = amount(concept, self.panel, end, self.graph, trailing=trailing)
        if isinstance(key, Gap):
            raise _Unavailable(key)
        node = self.graph.nodes[key]
        if trailing and node.start is not None:
            if (end - node.start).days + 1 == 371:
                self.flags.add("EXTRA_WEEK")
            if node.op == "subtract":
                self.flags.add("single_route")
        return key

    def _average_inventory(self, end: date, revenue: str) -> str:
        window = self.panel.window("revenue", end, 4)
        if isinstance(window, Gap):
            raise _Unavailable(window)
        opening = window[0].start - DAY
        points = [opening, end] if self.two_point else [opening, *[q.end for q in window]]
        ids = [self._amount("inventory", point, False) for point in points]
        sales = self.graph.nodes[revenue].value
        if sales <= 0 or self.graph.nodes[ids[-1]].value * 100 < sales:
            raise _fail(
                "NOT_MEANINGFUL",
                "inventory",
                end,
                "Closing inventory must be at least 1% of positive trailing revenue.",
            )
        self.flags.add("two_point" if len(points) == 2 else "five_point")
        return self.graph.combine("average", ids, "Average inventory", "USD", opening, end)

    def level(self, end: date, trailing: bool) -> str:
        key = self.spec.metric_id
        # Balance-sheet efficiency ratios use annual flows even when sampled at a quarter end.
        if key in {"inventory_turnover", "operating_working_capital"}:
            trailing = True
        graph = self.graph
        inputs = {}
        for concept in self.spec.inputs:
            if key == "inventory_turnover" and concept == "inventory":
                continue
            try:
                inputs[concept] = self._amount(concept, end, trailing)
            except _Unavailable as exc:
                if (
                    key != "gross_margin"
                    or concept != "cost_of_revenue"
                    or exc.gap.code not in ("NOT_REPORTED", "NOT_IN_SOURCE", "BROKEN_SERIES")
                ):
                    raise
                reported = amount("gross_profit", self.panel, end, graph, trailing=trailing)
                if isinstance(reported, Gap):
                    raise exc from None
                inputs["gross_profit"] = reported
                self.flags.add("reported_gross_profit")
        starts = {graph.nodes[i].start for i in inputs.values() if graph.nodes[i].start is not None}
        if len(starts) > 1:
            raise _fail("INCOMPARABLE_PERIODS", key, end, "Input flow dates do not match.")
        start = next(iter(starts), None)

        def usd(op: Op, ids: list[str], label: str) -> str:
            return graph.combine(op, ids, label, "USD", start, end)

        if key == "gross_margin":
            top = inputs.get("gross_profit") or usd(
                "subtract", [inputs["revenue"], inputs["cost_of_revenue"]], "Revenue less cost of revenue"
            )
        elif key in {"free_cash_flow", "free_cash_flow_margin"}:
            top = usd(
                "subtract",
                [inputs["operating_cash_flow"], inputs["capital_expenditure"]],
                "Operating cash flow less capital expenditure",
            )
        elif key == "operating_working_capital":
            balances = graph.combine(
                "sum", [inputs["receivables"], inputs["inventory"]], "Receivables plus inventory", "USD", None, end
            )
            top = graph.combine(
                "subtract", [balances, inputs["payables"]], "Operating working capital", "USD", None, end
            )
        else:
            top = inputs[self.spec.inputs[0]]
        if self.spec.unit == "USD":
            return top
        if key == "inventory_turnover":
            bottom = self._average_inventory(end, inputs["revenue"])
        else:
            bottom = inputs["revenue"] if key == "gross_margin" else inputs[self.spec.inputs[-1]]
        if graph.nodes[bottom].value <= 0:
            raise _fail("NOT_MEANINGFUL", key, end, "Denominator must be positive.")
        return graph.combine("divide", [top, bottom], self.spec.label, self.spec.unit, start, end)

    def calculate(self, basis: Basis, end: date) -> str:
        spec = self.spec
        if self.panel.entity.template not in spec.templates:
            raise _fail("NOT_APPLICABLE", spec.metric_id, end, "Unsupported industry template.")
        trailing = basis in {"ttm", "ttm_prior", "change"}
        current = self.level(end, trailing)
        if basis not in {"change", "yoy", "endpoint"}:
            return current
        graph = self.graph
        now = graph.nodes[current]
        if basis == "change" and now.start:
            prior_end = now.start - DAY
        else:
            # For YoY, step back four complete quarters. For endpoints compare Q8 against Q1.
            n = 7 if basis == "endpoint" else 4
            window = self.panel.window("revenue", end, n)
            if isinstance(window, Gap):
                raise _Unavailable(window)
            prior_end = window[0].start - DAY
        prior = self.level(prior_end, trailing)
        then = graph.nodes[prior]
        start = then.start or prior_end
        if spec.unit != "USD":
            return graph.combine("change_bps", [current, prior], spec.label + " change", "bps", start, end)
        if then.value <= 0:
            raise _fail("NOT_MEANINGFUL", spec.metric_id, prior_end, "Growth requires a positive prior amount.")
        if "EXTRA_WEEK" in self.flags:
            weekly = [
                graph.combine("scale", [node.node_id], spec.label + " per week", "USD", node.start, node.end)
                for node in (now, then)
            ]
            sensitivity = graph.combine("growth", weekly, spec.label + " per-week growth", "fraction", start, end)
            self.flags.add("per_week_growth:" + sensitivity)
        return graph.combine("growth", [current, prior], spec.label + " growth", "fraction", start, end)

    def vintage_flags(self) -> None:
        rows = self.graph.rows
        for key in self.panel.restated_ids.intersection(rows):
            self.flags.add("restated")
            row = rows[key]
            if self.spec.unit != "USD" and any(
                other.end == row.end and other.accession != row.accession for other in rows.values()
            ):
                self.flags.add("mixed_vintage")


def compute(
    spec: MetricSpec, panel: FinancialPanel, basis: Basis, end: date, graph: NodeBuilder, *, two_point: bool = False
) -> Cell:
    """Use the actual end supplied, including for ttm_prior. Changes compare adjacent windows."""
    calculation = _Calculation(spec, panel, two_point)
    issuer = panel.entity.issuer_id
    gap = None
    unit = spec.unit
    if basis in {"change", "yoy", "endpoint"}:
        unit = "fraction" if unit == "USD" else "bps"
    node = None
    try:
        with localcontext(prec=40):
            key = calculation.calculate(basis, end)
        calculation.vintage_flags()
        node = calculation.graph.nodes[key]
        graph.rows.update(calculation.graph.rows)
        for key, item in calculation.graph.nodes.items():
            graph.nodes.setdefault(key, item)
    except _Unavailable as exc:
        gap = exc.gap
    except DecimalException:
        gap = Gap(code="NOT_MEANINGFUL", concept=spec.metric_id, period_end=end, detail="Undefined decimal operation.")
    return Cell(
        cell_id=f"{issuer}.{spec.metric_id}.{basis}.{end}",
        issuer_id=issuer,
        metric_id=spec.metric_id,
        basis=basis,
        start=node.start if node else None,
        end=end,
        status="available" if node else "gap",
        value=node.value if node else None,
        unit=unit,
        node_id=node.node_id if node else None,
        gap=gap,
        flags=sorted(calculation.flags) if node else [],
    )
