"""Exact margin arithmetic. No rounding before the final display and no model involvement."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, localcontext
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from qfin_agent.evidence.models import Concept, Fact
from qfin_agent.evidence.store import EvidenceView

Metric = Literal["operating_margin", "gross_margin"]
NUMERATOR: dict[Metric, Concept] = {"operating_margin": "operating_income", "gross_margin": "gross_margin"}
BPS = Decimal(10_000)
# A 52/53-week fiscal calendar moves the comparable quarter-end by up to about a week.
COMPARABLE_DAYS = (timedelta(days=350), timedelta(days=380))


class MarginError(ValueError):
    """A comparison cannot be computed. `reason` is safe to show to the analyst."""

    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


class _Frozen(BaseModel):
    model_config = ConfigDict(frozen=True)


class Operand(_Frozen):
    """One input cell and where it came from."""

    role: Literal["current_numerator", "current_net_sales", "prior_numerator", "prior_net_sales"]
    concept: Concept
    value: Decimal
    currency: str
    scale: int
    months: int
    period_end: date
    scope: str
    fact_id: str
    doc_id: str
    locator: str


class MarginComparison(_Frozen):
    metric: Metric
    months: int
    period_end: date
    prior_period_end: date
    scope: str
    current_ratio: Decimal
    prior_ratio: Decimal
    change_bps: Decimal
    direction: Literal["improved", "declined", "unchanged"]
    numerator_change_pct: Decimal | None
    net_sales_change_pct: Decimal | None
    operands: list[Operand]
    formula: str


class BridgeStep(_Frozen):
    label: str
    current_ratio: Decimal
    prior_ratio: Decimal
    contribution_bps: Decimal


class Bridge(_Frozen):
    """Arithmetic attribution. It says which lines moved, not why management believes they moved."""

    steps: list[BridgeStep]
    total_bps: Decimal
    residual_bps: Decimal = Field(description="Change in operating margin minus the sum of the steps.")
    fact_ids: list[str]


def _ratio(numerator: Fact, denominator: Fact) -> Decimal:
    if numerator.currency != denominator.currency:
        raise MarginError("inconsistent_units", "The two inputs are in different currencies.")
    if denominator.amount <= 0:
        raise MarginError("bad_denominator", "Net sales are zero or negative, so a margin is undefined.")
    with localcontext(prec=40):
        return numerator.amount / denominator.amount


def _change_pct(current: Fact, prior: Fact) -> Decimal | None:
    return (current.amount / prior.amount - 1) * 100 if prior.amount > 0 else None


def _prior_end(view: EvidenceView, concept: Concept, months: int, period_end: date) -> date:
    shortest, longest = COMPARABLE_DAYS
    matches = [end for end, m in view.periods(concept) if m == months and shortest <= period_end - end <= longest]
    if not matches:
        raise MarginError("no_comparable", f"No comparable {months}-month period from the prior year is available.")
    return matches[0]


def _pick(view: EvidenceView, concept: Concept, months: int, end: date, prefer_doc: str | None = None) -> Fact:
    """Prefer the comparative column of the current filing, then the latest filing that reports the cell."""
    options = view.fact(concept, months, end)
    if not options:
        label = concept.replace("_", " ")
        raise MarginError("missing_input", f"{label.capitalize()} for {months} months ended {end} is not available.")
    if prefer_doc:
        family = view.document(prefer_doc).family_id
        options.sort(key=lambda f: view.document(f.doc_id).family_id != family)
    return options[0]


def _fraction(top: Fact, sales: Fact) -> str:
    if top.scale == sales.scale:
        return f"{top.value:,} / {sales.value:,}"
    return f"{top.amount:,} / {sales.amount:,}"


def compare_margin(view: EvidenceView, metric: Metric, months: int, period_end: date) -> MarginComparison:
    """Compare one period with the same-length period a year earlier."""
    concept = NUMERATOR[metric]
    numerator = _pick(view, concept, months, period_end)
    sales = _pick(view, "net_sales", months, period_end)
    prior_end = _prior_end(view, concept, months, period_end)
    prior_numerator = _pick(view, concept, months, prior_end, numerator.doc_id)
    prior_sales = _pick(view, "net_sales", months, prior_end, sales.doc_id)
    if sales.currency != prior_sales.currency:
        raise MarginError("inconsistent_units", "The two periods are reported in different currencies.")

    current, prior = _ratio(numerator, sales), _ratio(prior_numerator, prior_sales)
    change = (current - prior) * BPS
    roles = (
        ("current_numerator", numerator),
        ("current_net_sales", sales),
        ("prior_numerator", prior_numerator),
        ("prior_net_sales", prior_sales),
    )
    return MarginComparison(
        metric=metric,
        months=months,
        period_end=period_end,
        prior_period_end=prior_end,
        scope=numerator.scope,
        current_ratio=current,
        prior_ratio=prior,
        change_bps=change,
        direction="unchanged" if change == 0 else "improved" if change > 0 else "declined",
        numerator_change_pct=_change_pct(numerator, prior_numerator),
        net_sales_change_pct=_change_pct(sales, prior_sales),
        operands=[Operand(role=role, **fact.model_dump(exclude={"issuer"})) for role, fact in roles],
        formula=f"10,000 x ({_fraction(numerator, sales)} - {_fraction(prior_numerator, prior_sales)})",
    )


def operating_bridge(view: EvidenceView, comparison: MarginComparison) -> Bridge | None:
    """Split an operating-margin change into gross margin and operating expenses, if both are reported."""
    months, ends = comparison.months, (comparison.period_end, comparison.prior_period_end)
    try:
        gross, costs, sales = (
            [_pick(view, concept, months, end) for end in ends]
            for concept in ("gross_margin", "operating_expenses", "net_sales")
        )
    except MarginError:
        return None
    gross_now, gross_then = _ratio(gross[0], sales[0]), _ratio(gross[1], sales[1])
    cost_now, cost_then = _ratio(costs[0], sales[0]), _ratio(costs[1], sales[1])
    steps = [
        BridgeStep(
            label="Gross margin as a share of sales",
            current_ratio=gross_now,
            prior_ratio=gross_then,
            contribution_bps=(gross_now - gross_then) * BPS,
        ),
        BridgeStep(
            label="Operating expenses as a share of sales",
            current_ratio=cost_now,
            prior_ratio=cost_then,
            contribution_bps=-(cost_now - cost_then) * BPS,
        ),
    ]
    explained = sum((s.contribution_bps for s in steps), Decimal(0))
    return Bridge(
        steps=steps,
        total_bps=comparison.change_bps,
        residual_bps=comparison.change_bps - explained,
        fact_ids=[f.fact_id for f in (*gross, *costs, *sales)],
    )
