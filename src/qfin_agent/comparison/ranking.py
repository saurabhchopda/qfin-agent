"""Rank only comparable observations. A missing test is distinct from a failed test."""

from collections.abc import Sequence
from decimal import ROUND_HALF_UP, Decimal, localcontext
from typing import Literal

from qfin_agent.comparison.contracts import ComparisonIntent, Conclusion, Condition, Ranking, RankRow
from qfin_agent.comparison.entities import display_name
from qfin_agent.financials.contracts import Basis, Cell, Unit
from qfin_agent.financials.registry import METRICS

type Order = Literal["min", "max"]


def display(value: Decimal, unit: Unit, *, signed: bool = False) -> str:
    with localcontext(prec=40, rounding=ROUND_HALF_UP):
        sign = "+" if signed else ""
        if unit == "bps":
            return f"{value:{sign},.1f} bps"
        if unit == "fraction":
            return f"{value * 100:{sign},.2f}%"
        if unit == "times":
            return f"{value:{sign},.2f}x"
        return f"${value / 1_000_000_000:{sign},.1f}bn"


def _threshold(cell: Cell) -> Decimal:
    if cell.unit == "bps":
        return Decimal(1)
    if cell.unit == "fraction":
        return Decimal("0.001") if cell.basis in {"change", "endpoint", "yoy"} else Decimal("0.0001")
    return Decimal(0)


def _eligible(
    cells: dict[tuple[str, Basis], Cell], conditions: Sequence[Condition], change: Basis
) -> tuple[bool | None, str]:
    for condition in conditions:
        label = METRICS[condition.metric_id].label
        item = cells.get((condition.metric_id, change))
        if item is None or item.value is None:
            return None, f"{label} change unavailable."
        if (condition.direction == "up" and item.value <= 0) or (condition.direction == "down" and item.value >= 0):
            return False, label + (" did not rise." if condition.direction == "up" else " did not fall.")
    return True, "Meets conditions." if conditions else "Comparable."


def define(objective: str, order: Order, basis: Basis, conditions: Sequence[Condition]) -> str:
    text = ("Highest" if order == "max" else "Lowest") + " " + METRICS[objective].label.lower()
    text += (
        " "
        + {
            "change": "change, latest four quarters against the prior four",
            "endpoint": "change, first to last quarter",
            "yoy": "change, latest quarter year over year",
            "quarter": "in the latest quarter",
            "ttm": "over the latest four quarters",
            "instant": "at quarter end",
            "ttm_prior": "over the prior four quarters",
        }[basis]
    )
    if conditions:
        text += " among companies where " + " and ".join(
            METRICS[c.metric_id].label.lower() + (" rose" if c.direction == "up" else " fell") for c in conditions
        )
    return text + "."


def rank(
    cells: Sequence[Cell],
    objective: str,
    conditions: Sequence[Condition],
    order: Order,
    *,
    basis: Basis = "change",
    primary: bool = True,
    issuers: Sequence[str] | None = None,
) -> Ranking:
    by_issuer: dict[str, dict[tuple[str, Basis], Cell]] = {key: {} for key in sorted(issuers or [])}
    for entry in sorted(cells, key=lambda c: c.end):
        by_issuer.setdefault(entry.issuer_id, {})[entry.metric_id, entry.basis] = entry
    change: Basis = "yoy" if basis in {"quarter", "yoy"} else "endpoint" if basis == "endpoint" else "change"
    rows = []
    ranked: list[tuple[Decimal, str, Cell, str]] = []
    for key, items in sorted(by_issuer.items()):
        cell = items.get((objective, basis))
        qualifies, reason = _eligible(items, conditions, change)
        if not cell or cell.value is None:
            qualifies = None
            reason = cell.gap.detail if cell and cell.gap else "No comparable observation."
        elif qualifies:
            ranked.append((cell.value, key, cell, reason))
            continue
        rows.append(
            RankRow(
                issuer_id=key, position=None, cell_id=cell.cell_id if cell else None, qualifies=qualifies, reason=reason
            )
        )
    ranked.sort(key=lambda pair: pair[0], reverse=order == "max")
    ordered = []
    position = 0
    top = Decimal(0)
    for i, (value, key, cell, reason) in enumerate(ranked, 1):
        if not position or (value != top and abs(value - top) >= _threshold(cell)):
            position, top = i, value
        ordered.append(RankRow(issuer_id=key, position=position, cell_id=cell.cell_id, qualifies=True, reason=reason))
    winners = [r.issuer_id for r in ordered if r.position == 1]
    comparable = len(ordered) + sum(r.qualifies is False for r in rows)
    leader = winners[0] if len(winners) == 1 and comparable >= 2 else None
    return Ranking(
        definition=define(objective, order, basis, conditions),
        metric_id=objective,
        order=order,
        rows=ordered + rows,
        leader=leader,
        primary=primary,
    )


def rankings_for(intent: ComparisonIntent, cells: list[Cell]) -> list[Ranking]:
    quarterly = intent.window.kind == "latest_quarter"
    change: Basis = "yoy" if quarterly else "change"
    level: Basis = "quarter" if quarterly else "ttm"
    if intent.theme == "operating_efficiency":
        return [
            rank(
                cells,
                m,
                [],
                intent.order,
                basis=change if m == "revenue" else level,
                primary=False,
                issuers=intent.issuers,
            )
            for m in ("operating_margin", "free_cash_flow_margin", "revenue")
        ]
    if not intent.objective:
        return []
    basis = change if intent.goal == "rank_change" else level
    return [rank(cells, intent.objective, intent.conditions, intent.order, basis=basis, issuers=intent.issuers)]


def conclude(intent: ComparisonIntent, rankings: list[Ranking], cells: list[Cell], partial: bool) -> Conclusion:
    strength: Literal["stable", "partial"] = "partial" if partial else "stable"
    scope = " among comparable companies only" if partial else ""
    if not rankings:
        # A single quarter does not complete a comparison of trailing years.
        main = "quarter" if intent.window.kind == "latest_quarter" else "ttm"
        figures = {
            (c.metric_id, c.issuer_id)
            for c in cells
            if c.value is not None and c.basis == main and c.metric_id in intent.metrics
        }
        usable = {issuer for _, issuer in figures}
        shared = [m for m in intent.metrics if sum(k == m for k, _ in figures) >= 2]
        if not shared:
            return Conclusion(
                kind="insufficient",
                strength="partial",
                headline="No requested measure has figures for two companies."
                if usable
                else "No requested measure is available for comparison.",
                detail="See the gaps for each company and period.",
            )
        partial = partial or bool(set(intent.issuers) - usable) or len(shared) < len(intent.metrics)
        return Conclusion(
            kind="descriptive",
            strength="partial" if partial else None,
            headline="Reported measures by company",
            detail=intent.reading,
        )
    if intent.theme == "operating_efficiency":
        leaders = {r.leader for r in rankings}
        detail = (
            "Efficiency is interpreted through operating margin, free cash flow margin and revenue growth. "
            "R&D intensity provides context. No composite score is used."
        )
        if None in leaders:
            return Conclusion(
                kind="insufficient", strength="partial", headline="No unique leader on every measure.", detail=detail
            )
        if len(leaders) > 1:
            return Conclusion(
                kind="split",
                strength=strength,
                headline="Different companies lead on different measures.",
                detail=detail,
            )
        rankings[0] = rankings[0].model_copy(update={"primary": True})
        return Conclusion(
            kind="leader",
            strength=strength,
            leader=rankings[0].leader,
            headline=f"{rankings[0].leader} leads on every ranked measure{scope}.",
            detail=detail,
        )
    ranking = rankings[0]
    eligible = [r for r in ranking.rows if r.qualifies is not None]
    winners = [r for r in ranking.rows if r.position == 1]
    if len(eligible) < 2:
        return Conclusion(
            kind="insufficient",
            strength="partial",
            headline="Fewer than two comparable companies.",
            detail=ranking.definition,
        )
    if not winners:
        return Conclusion(
            kind="none_qualifies",
            strength=strength,
            headline="No company meets every condition.",
            detail=ranking.definition,
        )
    if len(winners) > 1:
        return Conclusion(
            kind="tie", strength=strength, headline="Tied under this definition.", detail=ranking.definition
        )
    by_id = {c.cell_id: c for c in cells}
    values: list[str] = []
    for row in ranking.rows:
        if row.position and row.cell_id and len(values) < 2:
            cell = by_id[row.cell_id]
            if cell.value is not None:
                values.append(
                    row.issuer_id + " " + display(cell.value, cell.unit, signed=cell.basis in {"change", "yoy"})
                )
    best = by_id[winners[0].cell_id or ""]
    name = display_name(winners[0].issuer_id)
    headline = f"{name} leads{scope}."
    decline = any(c.metric_id == intent.objective and c.direction == "down" for c in intent.conditions)
    if (
        not decline
        and best.basis in {"change", "yoy"}
        and ranking.order == "max"
        and best.value is not None
        and best.value <= 0
    ):
        headline = f"No qualifying company gained in the available data. {name} has the highest signed change{scope}."
    return Conclusion(
        kind="leader",
        strength=strength,
        leader=ranking.leader,
        headline=headline + " " + " versus ".join(values) + ". " + ranking.definition,
        detail="",
    )
